"""异形（斜列式）车位识别、朝向解算、占用判断与目标选择。

与垂直/平行车位不同，斜列车位的长轴与车道成 30°~75° 的夹角。平台通过
``ObstacleType.PARKING_SLOT``（值 30）下发车位中心、尺寸和朝向，本模块：

1. 取车位长边方向为长轴（平台可能把长边写在 ``length`` 或 ``width``）；
2. 用「车位中心指向车道」的方向确定长轴正负号，使 ``axis`` 指向车位深处；
3. 用 ``axis`` 与 ``cross``（左法向）构造 OBB 判断是否被停放车辆占用；
4. 记录车道切向到 ``axis`` 的带符号夹角 ``angle_rad``，左转为正。

斜列车位中心到车道中心线的距离通常为 3~7 m，因此横向距离上限比平行
车位放宽；角度接近 0°（平行）或 90°（垂直）的车位仍可识别，但控制器的
几何规划会按实际角度处理。
"""

import logging
import math
from dataclasses import dataclass

from .geometry import PolylinePath, obb_overlap_axes, point_in_obb, point_xy

logger = logging.getLogger(__name__)

#: 停放车辆类障碍物。小尺寸静态障碍物（锥桶等）不按车辆占用处理。
VEHICLE_KINDS = frozenset({"vehicle", "static"})

#: 车位自身朝向与车道夹角小于该值时，怀疑平台没有下发斜列朝向，
#: 改用车位附近停放车辆的朝向作为车位长轴。
SLOT_ANGLE_SUSPECT_RAD = math.radians(10.0)


@dataclass(frozen=True)
class ObservedObject:
    """与 SDK 无关的障碍物快照。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float
    kind: str = "vehicle"       # slot / vehicle / static / pedestrian / bicycle


def protected_road_edges(static_data, slot) -> tuple[ObservedObject, ...]:
    """保留车位对侧道路外边沿，避免摆车越界，同时给斜列车位口留出通道。"""
    cx, cy = slot.lane_point
    lane_yaw = slot.lane_heading_rad
    ux, uy = math.cos(lane_yaw), math.sin(lane_yaw)
    nx, ny = -uy, ux
    if (slot.slot.x - cx) * nx + (slot.slot.y - cy) * ny < 0.0:
        nx, ny = -nx, -ny
    edges = set()
    for road in getattr(static_data, "roads", ()) or ():
        for lane in getattr(road, "lanes", ()) or ():
            for border in (getattr(lane, "left_border", None), getattr(lane, "right_border", None)):
                kind = getattr(border, "type", None)
                if getattr(kind, "name", kind) not in ("SIDE_LINE", 2):
                    continue
                points = tuple(point_xy(p) for p in (getattr(border, "path_points", ()) or ()))
                for a, b in zip(points, points[1:]):
                    length = math.dist(a, b)
                    if length <= 0.1 or abs((b[0] - a[0]) * ux + (b[1] - a[1]) * uy) < 0.75 * length:
                        continue
                    along = [(x - cx) * ux + (y - cy) * uy for x, y in (a, b)]
                    across = [(x - cx) * nx + (y - cy) * ny for x, y in (a, b)]
                    if max(along) >= -24.0 and min(along) <= 24.0 and max(across) <= 0.20 and min(across) >= -14.0:
                        edges.add(tuple(sorted((a, b))))
    return tuple(ObservedObject(-1000 - i, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2,
                                math.atan2(b[1] - a[1], b[0] - a[0]), 0.0, 0.0,
                                math.dist(a, b), 0.08, "static")
                 for i, (a, b) in enumerate(sorted(edges)))


@dataclass(frozen=True)
class ParkingSlot:
    """平台下发的车位矩形。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class OrientedSlot:
    """解算后的斜列式车位。

    ``axis`` 是车位长轴且指向车位深处（远离车道），``cross`` 是其左法向；
    ``long_m`` 沿 ``axis``，``short_m`` 沿 ``cross``。``angle_rad`` 是车道
    切向到 ``axis`` 的带符号夹角，左转为正（斜列车位通常为 30°~75°）。
    """

    slot: ParkingSlot
    axis: tuple[float, float]
    cross: tuple[float, float]
    long_m: float
    short_m: float
    lane_point: tuple[float, float]
    lane_station_m: float
    lane_heading_rad: float
    lateral_m: float            # 车位中心到车道中心线的距离 h（非负）
    angle_rad: float            # 车道切向 → 车位长轴，左转为正
    occupied: bool
    on_path: bool = False
    angle_source: str = "slot"  # slot：平台车位朝向；vehicles：相邻车辆朝向

    @property
    def axis_heading_rad(self) -> float:
        return math.atan2(self.axis[1], self.axis[0])

    @property
    def cross_heading_rad(self) -> float:
        return math.atan2(self.cross[1], self.cross[0])

    @property
    def angle_deg(self) -> float:
        return math.degrees(self.angle_rad)

    @property
    def entry_point(self) -> tuple[float, float]:
        """车位中心线（沿 axis）与车道中心线的交点。"""
        sin_angle = abs(math.sin(self.angle_rad))
        if sin_angle < 1e-6:
            return self.lane_point
        distance = self.lateral_m / sin_angle
        return (self.slot.x - self.axis[0] * distance,
                self.slot.y - self.axis[1] * distance)


def slot_objects(objects) -> list[ParkingSlot]:
    """从障碍物列表提取有效车位。"""
    slots: list[ParkingSlot] = []
    for obj in objects or ():
        if obj.kind != "slot":
            continue
        if not all(math.isfinite(v) for v in (
            obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m,
        )):
            continue
        if min(obj.length_m, obj.width_m) <= 0.0:
            continue
        slots.append(ParkingSlot(
            id=obj.id, x=obj.x, y=obj.y, yaw_rad=obj.yaw_rad,
            length_m=obj.length_m, width_m=obj.width_m,
        ))
    return slots


def _slot_occupied(cx: float, cy: float, axis, half, objects,
                   margin_m: float = 0.05) -> bool:
    for obj in objects or ():
        if obj.kind not in VEHICLE_KINDS:
            continue
        if min(obj.length_m, obj.width_m) <= 0.0:
            continue
        if obj.kind == "static" and min(obj.length_m, obj.width_m) < 1.0:
            continue
        if obb_overlap_axes(cx, cy, axis, half, obj.x, obj.y, obj.yaw_rad,
                            obj.length_m, obj.width_m, margin_m):
            return True
    return False


def _long_axis_heading(slot: ParkingSlot, lane_point: tuple[float, float],
                       lane_heading_rad: float,
                       objects) -> tuple[float, str]:
    """确定车位长轴的指向（弧度），并返回来源说明。

    平台一般把长边沿车位朝向写在 ``length``；若 ``width`` 更大，说明长边
    实际垂直于 ``yaw``，补 90°。随后用「车位中心相对车道点」的方向决定
    正负号，保证长轴指向车位深处。斜列车位若平台只给了车道朝向，则用
    车位附近停放车辆的朝向纠正。
    """
    length_m = max(slot.length_m, slot.width_m)
    width_m = min(slot.length_m, slot.width_m)
    base_heading = slot.yaw_rad if slot.length_m >= slot.width_m \
        else slot.yaw_rad + 0.5 * math.pi

    toward_x = slot.x - lane_point[0]
    toward_y = slot.y - lane_point[1]
    toward_length = math.hypot(toward_x, toward_y)
    source = "slot"

    # 车位朝向与车道接近平行时，平台可能没有下发斜列朝向；用相邻车辆
    # （通常与车位同向停放）的朝向纠正。只采纳离车位中心不远、尺寸像
    # 车辆的障碍物，避免被远处车辆干扰。
    if abs(math.remainder(base_heading - lane_heading_rad, math.tau)) \
            < SLOT_ANGLE_SUSPECT_RAD:
        vehicle_yaws = []
        for obj in objects or ():
            if obj.kind not in ("vehicle", "static"):
                continue
            if min(obj.length_m, obj.width_m) <= 0.0:
                continue
            if obj.kind == "static" and min(obj.length_m, obj.width_m) < 1.0:
                continue
            distance = math.hypot(obj.x - slot.x, obj.y - slot.y)
            if distance <= 0.5 * max(length_m, width_m) + 1.5:
                vehicle_yaws.append(obj.yaw_rad)
        if vehicle_yaws:
            # 取与车道夹角最大的车辆朝向（斜列特征最明显），比平均更能
            # 避免相邻车辆轻微不齐造成的偏差。
            base_heading = max(
                vehicle_yaws,
                key=lambda yaw: abs(math.remainder(yaw - lane_heading_rad,
                                                   math.tau)),
            )
            source = "vehicles"

    if toward_length > 1e-6:
        dot = math.cos(base_heading) * toward_x \
            + math.sin(base_heading) * toward_y
        if dot < 0.0:
            base_heading += math.pi
    return math.remainder(base_heading, math.tau), source


def orient_slots(slots, objects, lane_path: PolylinePath,
                 default_long_m: float = 5.5,
                 default_short_m: float = 2.5,
                 max_lateral_m: float = 12.0,
                 min_lateral_m: float = 1.0) -> list[OrientedSlot]:
    """解算斜列车位朝向并判断占用。"""
    result: list[OrientedSlot] = []
    for slot in slots or ():
        projection = lane_path.project(slot.x, slot.y)
        lx, ly, heading = lane_path.point_at(projection.station_m)
        dx, dy = slot.x - lx, slot.y - ly
        distance = math.hypot(dx, dy)
        if not min_lateral_m <= distance <= max_lateral_m:
            continue

        long_m = max(slot.length_m, slot.width_m)
        short_m = min(slot.length_m, slot.width_m)
        if long_m <= 0.0 or short_m <= 0.0:
            long_m, short_m = default_long_m, default_short_m
        if long_m < short_m:
            long_m, short_m = short_m, long_m

        axis_heading, source = _long_axis_heading(
            slot, (lx, ly), heading, objects
        )
        axis = (math.cos(axis_heading), math.sin(axis_heading))
        cross = (-axis[1], axis[0])
        angle = math.remainder(axis_heading - heading, math.tau)
        half = (0.5 * long_m, 0.5 * short_m)
        occupied = _slot_occupied(slot.x, slot.y, (axis, cross), half, objects)
        result.append(OrientedSlot(
            slot=slot, axis=axis, cross=cross,
            long_m=long_m, short_m=short_m,
            lane_point=(lx, ly), lane_station_m=projection.station_m,
            lane_heading_rad=heading, lateral_m=distance, angle_rad=angle,
            occupied=occupied, on_path=distance < 0.5, angle_source=source,
        ))
    return result


def select_target_slot(slots, end_point: tuple[float, float] | None,
                       ego_xy: tuple[float, float],
                       ego_station_m: float | None = None
                       ) -> OrientedSlot | None:
    """优先选终点所在空车位，其次前方/最近空车位。"""
    empty = [slot for slot in slots or () if not slot.occupied]
    if not empty:
        all_slots = list(slots or ())
        if len(all_slots) == 1:
            logger.warning(
                "唯一的车位 #%s 被判为已占用，仍作为目标尝试泊入；"
                "请核对车位尺寸与停放车辆位置。",
                all_slots[0].slot.id,
            )
            return all_slots[0]
        return None

    if end_point is not None:
        containing = [
            slot for slot in empty
            if point_in_obb(end_point[0], end_point[1], slot.slot.x,
                            slot.slot.y, (slot.axis, slot.cross),
                            (0.5 * slot.long_m, 0.5 * slot.short_m), 0.6)
        ]
        if containing:
            return min(containing, key=lambda slot: math.hypot(
                slot.slot.x - end_point[0], slot.slot.y - end_point[1]
            ))
        nearest = min(empty, key=lambda slot: math.hypot(
            slot.slot.x - end_point[0], slot.slot.y - end_point[1]
        ))
        if math.hypot(nearest.slot.x - end_point[0],
                      nearest.slot.y - end_point[1]) <= 2.5:
            return nearest

    if ego_station_m is not None:
        ahead = [
            slot for slot in empty
            if slot.lane_station_m + 4.0 > ego_station_m
        ]
        if ahead:
            return min(ahead, key=lambda slot: math.hypot(
                slot.slot.x - ego_xy[0], slot.slot.y - ego_xy[1]
            ))
    return min(empty, key=lambda slot: math.hypot(
        slot.slot.x - ego_xy[0], slot.slot.y - ego_xy[1]
    ))


def synthetic_slot(end_point: tuple[float, float],
                   lane_path: PolylinePath,
                   default_long_m: float = 5.5,
                   default_short_m: float = 2.5,
                   axis_heading_rad: float | None = None
                   ) -> OrientedSlot | None:
    """没有车位障碍物时，用平台终点构造一个车位。

    ``axis_heading_rad`` 给出时按其作为车位长轴（通常取平台路线末段切向），
    否则按车道法向构造垂直车位。调用方应把日志标为兜底。
    """
    projection = lane_path.project(end_point[0], end_point[1])
    lx, ly, heading = lane_path.point_at(projection.station_m)
    dx, dy = end_point[0] - lx, end_point[1] - ly
    distance = math.hypot(dx, dy)
    if not 1.0 <= distance <= 12.0:
        return None
    if axis_heading_rad is None:
        side = 1.0 if (-math.sin(heading) * dx
                       + math.cos(heading) * dy) >= 0.0 else -1.0
        axis_heading_rad = heading + side * 0.5 * math.pi
    toward = (dx / distance, dy / distance)
    axis = (math.cos(axis_heading_rad), math.sin(axis_heading_rad))
    if axis[0] * toward[0] + axis[1] * toward[1] < 0.0:
        axis_heading_rad += math.pi
        axis = (math.cos(axis_heading_rad), math.sin(axis_heading_rad))
    cross = (-axis[1], axis[0])
    angle = math.remainder(axis_heading_rad - heading, math.tau)
    slot = ParkingSlot(
        id=-1, x=end_point[0], y=end_point[1], yaw_rad=axis_heading_rad,
        length_m=default_long_m, width_m=default_short_m,
    )
    return OrientedSlot(
        slot=slot, axis=axis, cross=cross,
        long_m=default_long_m, short_m=default_short_m,
        lane_point=(lx, ly), lane_station_m=projection.station_m,
        lane_heading_rad=heading, lateral_m=distance, angle_rad=angle,
        occupied=False, angle_source="synthetic",
    )
