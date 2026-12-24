"""按世界坐标中的视线把文字归车，保留可追溯的原图、读数和独立票。"""
import math

import numpy as np

from perception.door import find_doors
from perception.door_ocr import readable_box, reco_door, stack_doors
from perception.roof import find_roofs, reco_roof
from perception.small_text import left_edge_tail, reread
from .assignment import reconcile
from .refine import refine
from .votes import check_duplicates, resolve


def candidates(image, camera, file, time):
    for kind, find in (("door", find_doors), ("roof", find_roofs)):
        for hit in find(image, camera):
            x, y, w, h = hit["box"]
            if not readable_box(hit["box"]):
                continue
            ray = camera.orientation @ np.array(
                [1., (camera.cx-x-(w-1)/2)/camera.fx, (camera.cy-y-(h-1)/2)/camera.fy])
            item = dict(file=file, time_s=time, camera=camera.id, source=kind,
                        box=hit["box"], quality=round(float(hit["quality"]), 4),
                        origin=camera.origin.tolist(), ray=ray.tolist())
            if kind == "door":
                # 截掉首字母时仍能核对尾号，截掉末位时只能参考前缀。
                if y <= 0 or y+h >= image.shape[0] or (x <= 0 and x+w >= image.shape[1]):
                    item["clipped"] = "both"
                elif x <= 0:
                    item["clipped"] = "left"
                elif x+w >= image.shape[1]:
                    item["clipped"] = "right"
            yield item


def associate(hit, vehicles):
    """投影点是车门/车顶，射线应经过合理高度及车身范围，不把贴纸反投影到地面。"""
    roof = hit["source"] == "roof"
    x, y, z = hit["origin"]
    a, b, c = hit["ray"]
    scale = math.hypot(a, b)
    if scale < 1e-6:
        return None
    options = []
    for i, vehicle in enumerate(vehicles):
        u, v = vehicle["center"]
        dx, dy = u-x, v-y
        depth = ((dx*a+dy*b)/scale**2)
        if depth <= 0:
            continue
        lateral = abs(dx*b-dy*a)/scale
        height = z+depth*c
        if roof:
            if lateral > 1.8 or not 1.2 < height < 2.25:
                continue
            cost = lateral/1.2 + abs(height-1.65)/.35
        else:
            if lateral > 2.1 or not .18 < height < 1.34:
                continue
            cost = lateral/1.6 + abs(height-.73)/.40
        options.append((cost, i))
    options.sort()
    if not options or (len(options)>1 and options[1][0]-options[0][0] < .18):
        return None
    return options[0][1]


def _select(items, kind, quick):
    group = sorted((v for v in items if v["source"] == kind), key=lambda v: -v["quality"])
    # 残缺行再亮也不能占满清晰原图的名额。只为终读留少量局部证据。
    clear = [v for v in group if not v.get("clipped")]
    if quick:
        return clear[:4]
    partial = [v for v in group[:12] if v.get("clipped") in ("left", "right")][:2]
    return clear[:12-len(partial)] + partial


def _small_text(car, load, reader):
    doors = [v for v in car["observations"] if v["source"] == "door" and not v.get("clipped")]
    for v in doors[:6]:
        extra = reread(load(v["file"]), v["box"], reader)
        v.setdefault("review_reads", []).extend(dict(r, score=round(r["score"], 4)) for r in extra)


def recognize(hits, vehicles, load, reader, *, quick=False):
    """每辆车分别选择清晰文字。黄牌和白字各自保留读数，避免整车框遮住画面边缘。"""
    by_car = [[] for _ in vehicles]
    for hit in hits:
        i = associate(hit, vehicles)
        if i is not None:
            by_car[i].append(hit)
    for number, (car, items) in enumerate(zip(vehicles, by_car), 1):
        records = []
        for kind in ("door", "roof"):
            for view in _select(items, kind, quick):
                image = load(view["file"])
                if kind == "door":
                    # 沿途快读只决定是否补拍，不让增强读数提前取消另一机位的观察。
                    readings = reco_door(image, view["box"], reader,
                                         retry=not quick and not view.get("clipped"))
                else:
                    readings = reco_roof(image, view["box"], reader)
                record = {k: v for k, v in view.items() if k not in ("origin", "ray")}
                record["reads"] = [dict(r, score=round(r["score"], 4)) for r in readings]
                records.append(record)
        fusion = [] if quick else stack_doors(records, load, reader)
        car.pop("review_fusion", None)
        car.pop("assignment", None)
        car.update(mark=f"T{number:02d}", coarse=False, observations=records, fusion=fusion,
                   **resolve(records, fusion))
    check_duplicates(vehicles)
    refine(vehicles)
    if quick:
        return
    # 与普通票分开。只有未通过的目标才做额外推理，不能让复读破坏清晰读数。
    for car in vehicles:
        if car["report_id"]:
            continue
        if car["votes"]:
            # 仅对少量相互冲突的票追加复读，单独保留证据，不混入初选票和常规叠加。
            if max(car["votes"].values()) <= 2 and max(car["stack_scores"].values(), default=0.) >= .95:
                car["review_fusion"] = stack_doors(car["observations"], load, reader, review=True)
        else:
            _small_text(car, load, reader)
    refine(vehicles)
    for car in vehicles:
        if car["report_id"]:
            continue
        if car["votes"]:
            _small_text(car, load, reader)
            for v in car["observations"]:
                if v.get("clipped") == "left" and v["source"] == "door":
                    v["review_reads"] = left_edge_tail(load(v["file"]), v["box"], reader)
        elif max(car["stack_scores"].values(), default=0.) >= .95:
            # 单张原图全部读不清时，保留两个独立三帧组和六帧合读供最后核对。
            car["review_fusion"] = stack_doors(car["observations"], load, reader, review=True)
    reconcile(vehicles)

