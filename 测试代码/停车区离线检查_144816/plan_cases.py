r"""离线开场规划审计。按本轮的静态地图、车身和相机参数，把 6 辆车和锥桶作为已知占用。

项目根目录运行 .venv\Scripts\python.exe -B 测试代码\停车区离线检查_144816\plan_cases.py
无需连接平台。这里只验证路线几何和视线条件，不能据此判定图像识别率或闭环跟踪结果。
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import math
import sys

import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "代码" / "停车区违规检测"
RUN = TASK / "runs" / "20261222_144816_716331"
sys.path.insert(0, str(TASK))

from navigation import coverage, settings as cfg
from navigation.site import Size, path_gap, region_shape
from navigation.viewpoints import select_views
from perception.camera import Camera

CONES = [(23., -6.), (21., 16.5), (26., 39.1)]
CONE_R = .35
MOVED = [(17., 0.), (20., 12.), (24., 28.), (34., 0.), (33., 18.), (35., 36.)]
CLUSTER = [(17., 0.), (23., 23.), (23., 29.), (34., 0.), (29., 23.), (29., 29.)]
SEED = 20261222


def read(name):
    return json.loads((RUN / name).read_text(encoding="utf8"))


def layouts(baseline):
    yield "实测坐标", baseline, []
    yield "六车移位", MOVED, []
    yield "实测坐标加一锥", baseline, CONES[:1]
    yield "实测坐标加三锥", baseline, CONES
    yield "六车移位加三锥", MOVED, CONES
    yield "中心密集加三锥", CLUSTER, CONES
    # 固定种子、两辆在停车排、四辆在黄网格，车辆间距至少 6 m，远离锥桶。
    rng = np.random.default_rng(SEED)
    for n in range(12):
        cars = [(round(rng.uniform(13., 21.), 2), 0.), (round(rng.uniform(30., 39.), 2), 0.)]
        while len(cars) < 6:
            p = tuple(map(float, rng.uniform(9., 43., 2).round(2)))
            if min(math.dist(p, q) for q in cars) >= 6. and min(math.dist(p, q) for q in CONES) >= 3.5:
                cars.append(p)
        yield f"随机移位加三锥{n+1:02}", cars, CONES


def alternate_lanes(span):
    """反例检查只替换横向采样，沿用原蛇形生成、改线次数、车身净空、耗时与代价函数。"""
    first, last = -3., 3.
    pitch = (span-first-last)/2
    if 2*cfg.TURN_RADIUS_M <= pitch <= 2*cfg.COVERAGE_RANGE_M+2:
        yield 3, first, pitch


def audit(path, fixed, cars, cones, sample, yellow):
    size = Size.of(sample["main_vehicle"])
    bodies = shapely.polygons(size.corners(path))
    ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    rot = np.abs(np.diff(np.unwrap(path[:, 2])))
    arc = np.r_[0., np.cumsum(ds)]
    assert path_gap(path, size, fixed, planning=True) == len(path)
    assert path_gap(path[-1:], size, yellow, planning=True) == 1
    assert np.all(ds > 0.) and ds.max() <= cfg.PATH_STEP_M + 1e-6
    assert (rot/ds).max() <= 1.001/cfg.TURN_RADIUS_M
    cameras = {int(c["orientation"]["ori_z"]) % 360: c for c in sample["sensor"]["ego_rgb_cams"]}
    c = cameras[0]
    camera = Camera(c, sample["pose_gnss"], (c["image_height"], c["image_width"]))
    shots = select_views(path, arc, rot > .03*ds, cars, c["position"]["x"],
                         cameras[180]["position"]["x"], obstacles=shapely.union_all(cones),
                         lateral=abs(cameras[270]["position"]["y"]),
                         edge_ratio=camera.fx/min(camera.cx, camera.w-camera.cx))
    near = set()
    for shot in shots:
        x, y, angle = path[shot.index]
        p = cameras[dict(front=0, right=90, left=270, rear=180)[shot.camera]]["position"]
        a, b = math.cos(angle), math.sin(angle)
        origin = (x+a*p["x"]-b*p["y"], y+b*p["x"]+a*p["y"])
        if math.dist(origin, shot.target) <= cfg.COVERAGE_RANGE_M:
            near.add(shot.target)
    return dict(min_sampled_body_gap_m=round(float(shapely.distance(bodies, fixed).min()), 3),
                finish_grid_gap_m=round(bodies[-1].distance(yellow), 3),
                views_any=len({v.target for v in shots}), views_near=len(near),
                no_near_view=[p for p in cars if p not in near])


def evaluate(regions, sample, cars, cones, *, alternative=False):
    barriers = [shapely.Point(p).buffer(CONE_R) for p in cones]
    shapes = [shapely.Point(p).buffer(cfg.PARKED_RADIUS_M) for p in cars] + barriers
    polys = [list(p.exterior.coords) for p in shapes]
    fixed = shapely.union_all(shapes)
    yellow = shapely.union_all([region_shape(r) for r in regions if r["type"] == 1])
    # 只读取实际进入最终比较的候选，排除 _repair 排序中尚未通过碰撞检查的初稿。
    score = coverage._metrics
    recorded = []

    def collect(*args):
        row = score(*args)
        recorded.append(row)
        return row

    context = patch.object(coverage, "_lanes", alternate_lanes) if alternative else nullcontext()
    with context, patch.object(coverage, "_metrics", collect):
        t0 = perf_counter()
        try:
            points, info = coverage.plan_inspection(regions, sample, polys, targets=cars)
        except ValueError as exc:
            return dict(error=str(exc), elapsed_ms=round(1000*(perf_counter()-t0), 1))
        elapsed_ms = round(1000*(perf_counter()-t0), 1)
    accepted = [r for r in recorded if "kind" in r]
    assert len(accepted) == info["feasible"]
    assert min(r["cost"] for r in accepted) == info["cost"]
    metrics = audit(np.asarray(points), fixed, cars, barriers, sample, yellow)
    return dict(**info, **metrics, elapsed_ms=elapsed_ms, candidates=[
        {k: r[k] for k in ("kind", "cost", "length_m", "targets_in_range")} for r in accepted])


def main():
    ext = read("static.json")["vla_extension"]
    assert not ext["buildings"], "若场地中有建筑，需一并传入规划及视线检查"
    sample = read("samples/00000.json")
    baseline = [tuple(c["center"]) for c in read("detect.json")["markers"]]
    assert len(baseline) == 6
    results = []
    for name, cars, cones in layouts(baseline):
        original = evaluate(ext["regions"], sample, cars, cones)
        case = dict(name=name, cars=cars, cones=cones, original=original)
        if name == "实测坐标加三锥":
            case["alternative"] = evaluate(ext["regions"], sample, cars, cones, alternative=True)
        results.append(case)
        for version in ("original", "alternative"):
            if version in case:
                r = case[version]
                print(name, version, *(r.get(k) for k in ("kind", "length_m", "targets_in_range",
                      "views_near", "min_sampled_body_gap_m", "cost", "elapsed_ms", "error")), flush=True)
    report = dict(run=RUN.name, seed=SEED, assumed_known=True, parked_radius_m=cfg.PARKED_RADIUS_M,
                  cone_radius_m=CONE_R, range_m=cfg.COVERAGE_RANGE_M, cases=results)
    (HERE/"plan_results.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                      indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
