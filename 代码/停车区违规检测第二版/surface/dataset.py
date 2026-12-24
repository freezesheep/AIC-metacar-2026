"""根据人工选区、真实赛道记录和训练素材构建地面像素数据。"""

from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "代码" / "停车区违规检测" / "runs"
ASSETS = ROOT / "视觉训练素材"
DATA = HERE / "dataset"
# 固定训练快照。后续新增轮次不会改变原始分区。
SPLITS = {
    "20261220_190801_973128": "train",
    "20261222_122247_344909": "train",
    "20261222_133513_562852": "train",
    "20261222_140413_482719": "train",
    "20261222_141749_997322": "train",
    "20261222_144816_716331": "val",
    "20261223_194411_439493": "test",
    "20261223_202145_411948": "test",
}
IGNORE = 255


def read_img(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法解码图像 {path}")
    return image


def save_img(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"保存失败 {path}")
    png.tofile(path)


def manual_mask(bgr, regions, split):
    """人工多边形和中心线直接打标。仅在训练区里用颜色分开涂料与底面。"""
    mask = np.full(bgr.shape[:2], IGNORE, dtype=np.uint8)
    blue, green, red = cv2.split(bgr.astype(np.int16))
    for label, *p in regions:
        region = np.zeros_like(mask)
        if label == 6:
            # 稀疏白线中心，不因线宽、斜率扩大标注范围。
            cv2.line(region, tuple(p[:2]), tuple(p[2:]), 1)
            label = 3
        elif len(p) == 4:
            cv2.rectangle(region, tuple(p[:2]), tuple(p[2:]), 1, cv2.FILLED)
        else:
            cv2.fillPoly(region, [np.asarray(p, np.int32).reshape(-1, 2)], 1)
        pixels = region > 0
        if label in (0, 1, 2, 3):
            mask[pixels] = label
        elif split == "train" and label == 4:
            mask[pixels & (green - blue < 14)] = 1
            mask[pixels & (green - blue > 42) & (green >= 155)] = 2
        elif split == "train" and label == 5:
            mask[pixels & (red < 185)] = 1
            mask[pixels & (blue > 194) & (green > 204)] = 3
        else:
            raise ValueError("未知标注，或验证/测试集中出现自动标注")
    return mask


def check_sha(regions):
    """核查八个采集轮次全部原始图像的登记哈希，以测试、验证优先分配。"""
    owner = {}
    for run, split in SPLITS.items():
        samples = sorted((RUNS / run / "samples").glob("*.json"))
        if not samples:
            raise FileNotFoundError(f"缺少采集轮次 {run}")
        for sample in samples:
            for im in json.loads(sample.read_text(encoding="utf-8"))["images"]:
                owner[im["sha256"]] = split
    seen = set()
    for name, item in regions.items():
        sha = sha256((RUNS / name).read_bytes()).hexdigest()
        if item["sha256"] != sha or sha in seen or owner[sha] != SPLITS[name.split("/")[0]]:
            raise ValueError(f"图像已改变、重复或跨分区 {name}")
        seen.add(sha)


def synthetic(road):
    """使用训练实拍路面作底图，投影标线遮罩；加入透明物体，透明边缘不监督。"""
    textures = ASSETS / "07_场景贴图" / "04_标线与遮罩"
    sprites = ASSETS / "08_多角度透明图"
    for name, cls in (("禁停黄网格", 2), ("车位边框", 3)):
        path = textures / f"{name}.png"
        tex = read_img(path).astype(np.int16)
        alpha = (tex[:, :, 1] - tex[:, :, 0] > 65) if cls == 2 else (tex[:, :, 0] > 128)
        alpha = cv2.resize(alpha.astype(np.float32), (472, 188), interpolation=cv2.INTER_AREA)
        # 形变采用训练底图内可见的四边形区域；无法确定的边缘像素不参与拟合。
        dst = np.float32([[142, 3], [339, 3], [470, 186], [4, 186]])
        src = np.float32([[0, 0], [471, 0], [471, 187], [0, 187]])
        alpha = cv2.warpPerspective(alpha, cv2.getPerspectiveTransform(src, dst), (472, 188))
        base = road.copy()
        if cls == 2:
            cv2.fillConvexPoly(base, dst.astype(np.int32), (87, 78, 80))
        ink = np.float32([138, 226, 239] if cls == 2 else [231, 236, 240])
        pic = (base * (1 - alpha[:, :, None]) + ink * alpha[:, :, None]).astype(np.uint8)
        mask = np.where(alpha > .8, cls, np.where(alpha < .2, 1, IGNORE)).astype(np.uint8)
        yield path, pic, mask

    for folder, glob in (("01_车辆与行人", "0[45]_*_az0[04]*.png"),
                         ("02_路障与隔离设施", "0[1238]_*_az000.png")):
        for path in sorted((sprites / folder).glob(glob)):
            rgba = read_img(path)
            y, x = np.nonzero(rgba[:, :, 3] > 15)
            crop = rgba[y.min():y.max()+1, x.min():x.max()+1]
            scale = min(220 / crop.shape[1], 132 / crop.shape[0])
            cut = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = cut.shape[:2]
            alpha = cut[:, :, 3:4].astype(np.float32) / 255
            pic = road[:h, :w].copy()
            pic = (pic * (1-alpha) + cut[:, :, :3] * alpha).astype(np.uint8)
            # 负样本仅监督确定属于物体的内部像素。
            mask = np.where(alpha[:, :, 0] > .9, 0, IGNORE).astype(np.uint8)
            yield path, pic, mask


def build():
    regions = json.loads((HERE / "regions.json").read_text(encoding="utf-8"))
    check_sha(regions)
    examples = []
    background = "20261220_190801_973128/frames/00464_01.png"
    for name, item in regions.items():
        run = name.split("/")[0]
        split = SPLITS[run]
        # 复制入选图像，避免之后清理运行日志影响复训。绝不向原记录目录写入。
        local = DATA / "photos" / name
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes((RUNS / name).read_bytes())
        image = read_img(local)
        mask = manual_mask(image, item["regions"], split)
        mask_path = f"{split}/{run}_{Path(name).name}"
        save_img(DATA / mask_path, mask)
        examples.append({"split": split, "image": name, "mask": mask_path, "synthetic": False})
        if name == background:
            if split != "train" or not np.all(mask[278:466, 65:537] == 1):
                raise ValueError("合成底图需要来自已标注的训练区地面")
            road = image[278:466, 65:537].copy()

    for i, (path, image, mask) in enumerate(synthetic(road)):
        img_path, mask_path = f"synthetic/{i:02}.png", f"train/asset_{i:02}.png"
        save_img(DATA / img_path, image)
        save_img(DATA / mask_path, mask)
        examples.append({"split": "train", "image": img_path, "mask": mask_path, "synthetic": True,
                         "asset": path.relative_to(ASSETS).as_posix(),
                         "asset_sha256": sha256(path.read_bytes()).hexdigest(), "background": background})
    for sample in examples:
        photo, mask = paths(sample)
        sample["image_sha256"] = sha256(photo.read_bytes()).hexdigest()
        sample["mask_sha256"] = sha256(mask.read_bytes()).hexdigest()
    (DATA / "manifest.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    return examples


def paths(sample):
    base = DATA if sample["synthetic"] else DATA / "photos"
    return base / sample["image"], DATA / sample["mask"]


def load_dataset():
    samples = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for sample in samples:
        photo, mask = paths(sample)
        sha = sha256(photo.read_bytes()).hexdigest()
        if sha in seen or sha != sample["image_sha256"] or sha256(mask.read_bytes()).hexdigest() != sample["mask_sha256"]:
            raise ValueError(f"重复或损坏的地面样本 {photo}")
        seen.add(sha)
        source = sample["background"] if sample["synthetic"] else sample["image"]
        if SPLITS[source.split('/')[0]] != sample["split"] or (sample["synthetic"] and sample["split"] != "train"):
            raise ValueError(f"地面数据分区不匹配 {photo}")
    return samples


def load_example(sample):
    photo, mask = paths(sample)
    return read_img(photo), read_img(mask)
