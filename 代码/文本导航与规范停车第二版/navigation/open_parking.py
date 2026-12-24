"""园区停车。先按本轮楼体和车位几何确定目标，再判断占用和可达性。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import config
from control.safety import bay_occupied, obstacles
from control.steering import local_pose
from navigation.map_builder import SLOT
from navigation.open_campus import OpenCampus, opening_lead
from navigation.parking import (
    Bay, ParkingCourse, _approaches, _bay, _fits, _markers, _parking_bend, _valid_marker,
)
from navigation.planner import Path, Planner, check_body, free_domain, sample_segments
from navigation.passage import passage_path


@dataclass
class Place:
    bay: Bay
    region: dict | None = None
    slot: dict | None = None

    def fits(self, car):
        return all(_fits(m, car) for m in (self.region, self.slot) if m is not None)


def _places(site, markers):
    """静态区域优先做几何基准，避免实时测量抖动将库心逐次移走。"""
    places = []
    for item in sorted(markers, key=lambda m: m["type"] == SLOT):
        bay = _bay(site, item)
        matches = [
            p for p in places
            if math.hypot(bay.x - p.bay.x, bay.y - p.bay.y) <= config.SLOT_MATCH_M
            and bay.shape.hausdorff_distance(p.bay.shape) <= config.SLOT_MATCH_M
        ]
        if len(matches) > 1:
            raise ValueError("同一车位标记匹配多个轮廓，无法唯一合并")
        if matches:
            place = matches[0]
        else:
            place = Place(bay)
            places.append(place)
        if item["type"] == SLOT:
            place.slot = item
        else:
            place.region = item
    return places


def _building_distances(place, site):
    return sorted(
        ((place.bay.shape.distance(b.shape), b.info) for b in site.blocks),
        key=lambda row: row[0],
    )


def _choices(site, places, task, previous, car, diagnostics):
    assigned = task is not None and task.target_type == "assigned_slot"
    building_id = task.building_id if task else None
    number = task.slot_number if task else None
    if assigned and (not building_id or not number):
        raise ValueError("指定车位缺少可唯一匹配的建筑或完整车位号")
    if task is not None and building_id:
        matches = [b.info for b in site.blocks if str(b.info["id"]) == building_id]
        if len(matches) != 1 or matches[0]["name"] != task.building_name:
            raise ValueError("停车任务的建筑与本轮楼栋表不一致")

    choices = []
    for place in places:
        distances = _building_distances(place, site)
        gap, owner = distances[0]
        nearby = [
            b for distance, b in distances
            if distance <= min(gap + config.SLOT_MATCH_M, config.OPEN_BUILDING_DISTANCE_M)
        ]
        info = {
            "center_m": site.frame.world(place.bay.x, place.bay.y),
            "region_id": str(place.region["id"]) if place.region else None,
            "sdk_slot_id": str(place.slot["id"]) if place.slot else None,
            "has_live_slot": place.slot is not None,
            "building": owner["name"] if len(nearby) == 1 else None,
            "building_id": str(owner["id"]) if len(nearby) == 1 else None,
            "building_gap_m": round(gap, 3),
            "slot_number": number,
        }
        diagnostics.append(dict(event="车位几何", **info))
        if building_id:
            if not any(str(b["id"]) == building_id for b in nearby):
                continue
            if len(nearby) != 1:
                if assigned:
                    raise ValueError("指定车位与多栋建筑距离接近，归属不明确")
                continue
        choices.append((place, info))

    # 不能靠尺寸、占用或路线好坏，从多个无编号候选中猜出指定车位。
    if assigned:
        if len(choices) != 1:
            raise ValueError(f"目标建筑旁有 {len(choices)} 个候选，无法唯一确定指定车位")
        place, info = choices[0]
        if place.region is None or place.slot is None:
            raise ValueError("指定车位需要同一位置的停车区域和实时车位标记")
        if previous is not None and (
            not previous.selection
            or previous.bay.shape.hausdorff_distance(place.bay.shape) > config.SLOT_MATCH_M
            or previous.selection["slot_number"] != number
            or previous.selection["building_id"] != building_id
        ):
            raise ValueError("重规划时指定车位发生变化，禁止切换目标")
        info["basis"] = "目标建筑旁唯一车位，停车区与实时车位轮廓一致，未直接读取显示编号"
    else:
        for _, info in choices:
            info["basis"] = "按尺寸、占用、通行净空及路线代价选择空位"
    if not choices and building_id:
        raise ValueError("目标建筑附近未找到归属明确的车位")
    choices = [(p, info) for p, info in choices if p.fits(car)]
    if not choices:
        raise ValueError("目标范围内没有尺寸合适的单个车位")
    return choices


def _arc_route(site, pose, target, objects, free, reserved):
    lead = opening_lead(pose)
    guided = passage_path(site, pose, (target.x, target.y, target.heading), objects, free,
                          lead=lead, tail=config.PARK_REVIEW_M, reserved=reserved)
    if guided is not None:
        return guided
    for parts in _approaches(site, pose, target, objects):
        if len(parts) > 1 and parts[-1][0] < config.PARK_REVIEW_M:
            continue
        straight = 0.0
        for length, k in parts:
            if length > 1e-9 and k:
                break
            straight += length
        if straight + 1e-6 < lead:
            continue
        points = sample_segments(pose, parts)
        if math.dist(points[-1, :2], (target.x, target.y)) > 0.01:
            continue
        try:
            clearance = check_body(points, site, free, measure_domain=True, reserved=reserved)
        except ValueError:
            continue
        return Path(points, clearance, 0)
    raise ValueError("相切圆弧无法安全接入")


def plan_open_parking(ext, start, msg, task, previous, world_obstacles, diagnostics, *, prior=None):
    markers = [m for m in _markers(ext, msg) if _valid_marker(m)]
    if not markers:
        raise ValueError("园区缺少单个车位的位置和尺寸")
    site = OpenCampus(ext, start, markers)
    pose = local_pose(site, msg)
    places = _places(site, markers)
    choices = _choices(site, places, task, previous, msg.main_vehicle, diagnostics)
    objects = obstacles(site, msg, include_slots=False)
    objects.extend(site.frame.to_local_shape(o) for o in world_obstacles)
    free = free_domain(site.geometry, objects)
    feasible = []
    assigned = task is not None and task.target_type == "assigned_slot"
    for place, info in choices:
        bay = place.bay
        reason = None
        if bay_occupied(site, msg, bay, objects):
            reason = "车位被占用"
        elif not free.covers(bay.shape):
            reason = "车位与建筑、限制区域或路障重叠"
        if reason:
            diagnostics.append(dict(event="排除车位", reason=reason, **info))
            if assigned:
                raise ValueError(f"指定{reason}，禁止改停其他车位")
            continue
        # 其他车位限制整车跨线，单独校验以免共享车位线也被扩展为实体墙。
        reserved = [p.bay.shape for p in places if p is not place]
        for heading in (bay.heading, math.remainder(bay.heading + math.pi, math.tau)):
            target = replace(bay, heading=heading)
            # 先检验最后一段直线，及时排除需要从楼里驶出的反向方案。
            tail = config.PARK_REVIEW_M
            begin = bay.x - tail * math.cos(heading), bay.y - tail * math.sin(heading), heading
            try:
                check_body(
                    sample_segments(begin, [(tail, 0)]), site, free,
                    measure_domain=True, reserved=reserved,
                )
            except ValueError as exc:
                diagnostics.append(dict(event="对正段受阻", slot=target.record(site), reason=str(exc)))
                continue
            feasible.append((target, reserved, info))
    if not feasible:
        raise ValueError("园区无可用停车路线，车位被占用、受限或库前对正距离不足")

    # 所有候选都无法用圆弧连接时才建立搜索栅格；同轮复用静态几何。
    best = None
    for method in ("arc", "astar"):
        planner = Planner(site, hypothesis=True, obstacles=objects, clearance_weight=config.PLANNER_CLEARANCE_WEIGHT) if method == "astar" else None
        # 搜索远车位前先比较直线距离下界，避免已有近处可行解时仍逐一全图搜索。
        for target, reserved, info in sorted(
            feasible, key=lambda item: math.hypot(item[0].x - pose[0], item[0].y - pose[1])
        ):
            if best is not None and math.hypot(target.x - pose[0], target.y - pose[1]) - 2.3 > best[0]:
                break
            entry = dict(event="候选路线", method=method, slot=target.record(site))
            diagnostics.append(entry)
            try:
                if planner is None:
                    path = _parking_bend(site, pose, target, objects, free, reserved,
                                         previous, prior, opening_lead(pose))
                    if path is None:
                        path = _arc_route(site, pose, target, objects, free, reserved)
                    else:
                        entry["method"] = "bend"
                else:
                    path = planner.route_to_pose(
                        (target.x, target.y, target.heading), pose=pose,
                        lead=opening_lead(pose),
                        tail=config.PARK_REVIEW_M, reserved=reserved,
                    )
            except ValueError as exc:
                entry["reason"] = str(exc)
                continue
            rows = path.points
            sweep = float((abs(rows[1:, 4]) * (rows[1:, 3] - rows[:-1, 3])).sum())
            length = float(rows[-1, 3])
            cost = length + sweep - min(path.clearance, 1.5) - min(target.width - site.width, 0.8)
            entry.update(length_m=length, cost=cost, clearance_m=path.clearance, expanded=path.expanded)
            if best is None or cost < best[0]:
                course = ParkingCourse(
                    site, target, site.geometry, 0.0, reserved, ext["regions"],
                    layout="open", selection=dict(info, method=entry["method"]),
                )
                best = cost, course, path
        if best is not None:
            return best[1], best[2]
    raise ValueError("园区圆弧和带航向搜索均未找到满足整车净空的入库路线")
