"""冻结旧采集清单。按整轮分组，重复图片优先让给测试集。"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "停车区违规检测" / "runs"
SPRITES = ROOT.parents[1] / "视觉训练素材" / "08_多角度透明图"
ART = ROOT / "artifacts"
WEIGHTS = ROOT / "weights"
DATA = ROOT / "dataset"
SPLITS = {
    "test": ["20261223_202145_411948", "20261223_194411_439493"],
    "val": ["20261222_144816_716331"],
    "train": ["20261220_190801_973128", "20261222_122247_344909", "20261222_133513_562852",
              "20261222_140413_482719", "20261222_141749_997322"],
}
NAMES = ("vehicle", "cone", "barrier")
SEED = 4341


def image(path, flags=cv2.IMREAD_COLOR):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if im is None:
        raise ValueError(f"图片损坏 {path}")
    return im


def save_img(path, img):
    path.parent.mkdir(exist_ok=True, parents=True)
    cv2.imencode(path.suffix, img)[1].tofile(path)


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def configure():
    os.chdir(ROOT)
    os.environ.update(YOLO_CONFIG_DIR=str(ROOT / ".config"), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", WANDB_MODE="disabled", COMET_MODE="DISABLED",
                      MPLCONFIGDIR=str(ROOT / ".config" / "mpl"))
    cv2.setNumThreads(1)


def collect(check=True):
    seen, items = set(), []
    total = 0
    for split, runs in SPLITS.items():
        for run in runs:
            files = sorted((RUNS / run / "samples").glob("*.json"))
            if not files:
                raise FileNotFoundError(run)
            for f in files:
                for info in read(f)["images"]:
                    rel = run + "/" + info["file"].replace("\\", "/")
                    sha = info["sha256"].lower()
                    total += 1
                    if check and hashlib.sha256((RUNS / rel).read_bytes()).hexdigest() != sha:
                        raise ValueError(f"文件校验失败 {rel}")
                    if sha not in seen:
                        seen.add(sha)
                        items.append(dict(image=rel, split=split, sha256=sha, camera=info["id"]))
    # 在各轮各相机内均匀抽帧。整张测试图不会进入训练或合成。
    rng = random.Random(SEED)
    for split, count in (("train", 660), ("val", 112)):
        groups = {}
        for row in items:
            if row["split"] == split:
                groups.setdefault((row["image"].split("/")[0], row["camera"]), []).append(row)
        for group in groups.values():
            k = min(len(group), count // len(groups))
            for part in range(k):
                row = group[rng.randrange(part * len(group)//k, (part+1) * len(group)//k)]
                row["selected"] = True
    summary = dict(raw=total, unique=len(seen), split=Counter(r["split"] for r in items),
                   selected=Counter(r["split"] for r in items if r.get("selected")), verified_hashes=check,
                   runs=SPLITS, seed=SEED)
    dump(DATA / "inventory.json", items)
    dump(DATA / "split.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="跳过逐张 PNG 哈希复核")
    collect(not parser.parse_args().fast)
