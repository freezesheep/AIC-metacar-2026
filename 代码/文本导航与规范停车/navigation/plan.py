"""从已确认的同批次指令生成候选路线、坐标表和回放图层，全程离线。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import config
from capture import write_json
from navigation.campus import Campus
from navigation.planner import Planner
from navigation.target import fit_front, front_images, ground_hint, locate
from replay import build_report, load_recognition, plan_digest, read_json, read_samples


def _viewpoint(campus, points, door):
    """沿路线第一次能够斜看目标门口的参考点。仍须现场检测门牌。"""
    for x, y, yaw, s, _ in points:
        dx, dy = door[0] - x, door[1] - y
        if dy <= 0 or abs(dx) > 2 * dy or math.hypot(dx, dy) > 14:
            continue
        if not campus.occluders((x, y), door):
            return {
                "s_m": float(s),
                "xy": campus.frame.world(x, y),
                "ori_z_deg": float(-math.degrees(yaw + campus.frame.angle) % 360),
            }
    return None


def _world_rows(campus, path):
    for x, y, heading, s, curvature in path.points:
        wx, wy = campus.frame.world(x, y)
        yaw = -math.degrees(heading + campus.frame.angle)
        yield (
            round(float(s), 5),
            round(float(wx), 5),
            round(float(wy), 5),
            round(float(yaw), 5) % 360,
            round(float(curvature), 7),
        )


def compute(campus, task, fit, hint):
    candidates = [locate(campus, fit, task, order) for order in ("left_first", "right_first")]
    solver = Planner(campus, hypothesis=True)
    routes, failures, sheets = [], {}, {}
    for candidate in candidates:
        order = candidate["order"]
        try:
            path = solver.route(candidate["stop_local"])
        except ValueError as exc:
            failures[order] = str(exc)
            continue
        table = list(_world_rows(campus, path))
        sheets[order] = table
        selected = table[:-1:6] + [table[-1]]
        turns = [p for p in table if abs(p[4]) > 0]
        route = dict(
            **candidate,
            length_m=table[-1][0],
            endpoint=table[-1][1:3],
            end_ori_z_deg=table[-1][3],
            endpoint_error_m=math.dist(table[-1][1:3], candidate["stop"]),
            known_clearance_lower_bound_m=path.clearance,
            expanded_states=path.expanded,
            min_radius_m=config.TURN_RADIUS_M if turns else None,
            first_turn_xy=turns[0][1:3] if turns else None,
            last_straight_m=table[-1][0] - turns[-1][0] if turns else table[-1][0],
            sign_review=_viewpoint(campus, path.points, candidate["door_local"]),
            polyline=[list(p[1:3]) for p in selected],
        )
        routes.append(route)
    if not routes:
        raise ValueError("两种编号的入口都不可达。" + str(failures))
    report = {
        "status": "hypothesis_only",
        "executable": False,
        "verified_route": None,
        "reason": "默认面向楼体左一右二，直接规划至任务入口。反向编号用于对照，门牌、通行净空及评分区仍需现场核实。",
        "location": task["location_phrase"],
        "building_id": task["building_id"],
        "unit": task["unit"],
        "start_xy": campus.frame.world(0, 0),
        "start_ori_z_deg": campus.yaw,
        "car_length_m": campus.length,
        "car_width_m": campus.width,
        "gap_width_m": campus.gap[1] - campus.gap[0],
        "aisle_width_m": campus.aisle[1] - campus.aisle[0],
        "grid_m": config.GRID_M,
        "body_margin_m": config.BODY_MARGIN_M,
        "standoff_m": config.DOOR_STANDOFF_M,
        "target_size_m": config.TARGET_SIZE_M,
        "marker_fit": fit,
        "ground_hint": hint,
        "routes": routes,
        "failed_hypotheses": failures,
    }
    if hint:
        report["ground_review_xy"] = campus.frame.world(0, hint["check_at_m"])
    return report, sheets


def analyze_plan(folder: Path):
    folder = folder.resolve()
    meta = read_json(folder / "static.json")
    samples = list(read_samples(folder))
    if meta.get("format") != 1 or not samples:
        raise ValueError("未找到格式兼容的采样")
    recognition = load_recognition(folder, meta, samples, [])
    if (
        not recognition
        or recognition.get("decision") != "confirmed"
        or not recognition.get("instruction")
    ):
        raise ValueError("请先运行 ocr 确认本批次任务，不能使用过期或冲突的识别结果")
    task = recognition["instruction"]
    if task.get("target_type") != "entrance" or not task.get("building_id"):
        raise ValueError("当前仅支持已匹配住宅楼栋的门口任务")
    campus = Campus(meta["vla_extension"], samples, task["building_id"])
    cam, images = front_images(folder, samples)
    fit = fit_front(campus, cam, images)
    hint = ground_hint(campus, cam, images, fit)
    report, sheets = compute(campus, task, fit, hint)
    report["input_sha256"] = plan_digest(meta, samples, recognition)
    return campus, report, sheets


def save_plan(folder, campus, report, sheets):
    from navigation.route_map import draw_map

    draw_map(campus, [report], folder / "route.png")
    tmp = folder / "route.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["hypothesis_only", "s_m", "x_m", "y_m", "ori_z_deg", "curvature_left_per_m"]
        )
        for key, rows in sheets.items():
            writer.writerows((key, *row) for row in rows)
    tmp.replace(folder / "route.csv")
    write_json(folder / "plan.json", report)
    build_report(folder)


def run_plan(folders):
    if not folders:
        raise ValueError("找不到可供规划的采样")
    ok = True
    completed = []
    for folder in folders:
        try:
            campus, report, sheets = analyze_plan(folder)
            save_plan(folder, campus, report, sheets)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"{folder.name}  暂无路线  {exc}")
            ok = False
            continue
        print(f"{folder.name}  {report['location']}  仅供离线复核")
        for route in report["routes"]:
            order = "默认·左一右二" if route["order"] == "left_first" else "对照·左二右一"
            x, y = route["endpoint"]
            print(
                f"  {order}  停车候选 ({x:.2f}, {y:.2f}) m  "
                f"路长 {route['length_m']:.2f} m  已知物体净空下界 {route['known_clearance_lower_bound_m']:.2f} m"
            )
        for key, reason in report["failed_hypotheses"].items():
            print(f"  {key} 暂无路线  {reason}")
        print(folder.resolve() / "index.html")
        completed.append((campus, report))
    if len(completed) == 2 and len(folders) == 2:
        from navigation.route_map import draw_map

        (first, a), (second, b) = completed
        if (
            first.frame == second.frame
            and first.blocked.equals(second.blocked)
            and a["building_id"] != b["building_id"]
            and all(r["routes"][0]["order"] == "left_first" for r in [a, b])
        ):
            path = folders[0].parent / "园区路线对照.png"
            draw_map(first, [a, b], path)
            print(path.resolve())
    return 0 if ok else 1
