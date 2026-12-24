"""平行车位识别、占用判断与空车位选择。

平行车位与车道平行：车位长边沿车道方向 ``along``、短边沿车道法向
``inward``。平台通过 ``ObstacleType.PARKING_SLOT``（值 30）下发车位矩形，
``CAR/TRUCK/...`` 下发停放车辆；占用判断用摆正后的车位矩形与车辆 OBB
做分离轴重叠，相邻车位不会互相干扰。
"""

import logging
import math
from dataclasses import dataclass

from .geometry import PolylinePath, obb_overlap_axes, point_in_obb

logger = logging.getLogger(__name__)

VEHICLE_KINDS = frozenset({"vehicle", "static"})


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
    """按车道摆正后的平行车位矩形。

    ``along`` 是车道方向（车位长边），``inward`` 是车道法向（车位短边、
    指向车位深处）；``long_m`` 沿 ``along``，``short_m`` 沿 ``inward``。
    """

    slot: ParkingSlot
    inward: tuple[float, float]
    along: tuple[float, float]
    long_m: float
    short_m: float
    lane_point: tuple[float, float]
    lane_station_m: float
    lateral_m: float            # 车位中心到车道中心线的距离 h
    occupied: bool

    @property
    def along_heading_rad(self) -> float:
        return math.atan2(self.along[1], self.along[0])

    @property
    def inward_heading_rad(self) -> float:
        return math.atan2(self.inward[1], self.inward[0])


def slot_objects(objects) -> list[ParkingSlot]:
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


def orient_slots(slots, objects, lane_path: PolylinePath,
                 default_long_m: float = 6.5,
                 default_short_m: float = 2.6,
                 max_lateral_m: float = 8.0,
                 min_lateral_m: float = 1.0) -> list[OrientedSlot]:
    """把平行车位按车道摆正（长边沿车道）并判断占用。"""
    result: list[OrientedSlot] = []
    for slot in slots or ():
        projection = lane_path.project(slot.x, slot.y)
        lx, ly, heading = lane_path.point_at(projection.station_m)
        dx, dy = slot.x - lx, slot.y - ly
        distance = math.hypot(dx, dy)
        if not min_lateral_m <= distance <= max_lateral_m:
            continue
        inward = (dx / distance, dy / distance)
        along = (math.cos(heading), math.sin(heading))
        long_m = max(slot.length_m, slot.width_m)
        short_m = min(slot.length_m, slot.width_m)
        if long_m <= 0.0 or short_m <= 0.0:
            long_m, short_m = default_long_m, default_short_m
        half = (0.5 * long_m, 0.5 * short_m)
        occupied = _slot_occupied(
            slot.x, slot.y, (along, inward), half, objects
        )
        result.append(OrientedSlot(
            slot=slot, inward=inward, along=along,
            long_m=long_m, short_m=short_m,
            lane_point=(lx, ly), lane_station_m=projection.station_m,
            lateral_m=distance, occupied=occupied,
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
                            slot.slot.y, (slot.along, slot.inward),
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
                   default_long_m: float = 6.5,
                   default_short_m: float = 2.6) -> OrientedSlot | None:
    projection = lane_path.project(end_point[0], end_point[1])
    lx, ly, heading = lane_path.point_at(projection.station_m)
    dx, dy = end_point[0] - lx, end_point[1] - ly
    distance = math.hypot(dx, dy)
    if not 1.0 <= distance <= 8.0:
        return None
    inward = (dx / distance, dy / distance)
    along = (math.cos(heading), math.sin(heading))
    slot = ParkingSlot(
        id=-1, x=end_point[0], y=end_point[1], yaw_rad=heading,
        length_m=default_long_m, width_m=default_short_m,
    )
    return OrientedSlot(
        slot=slot, inward=inward, along=along,
        long_m=default_long_m, short_m=default_short_m,
        lane_point=(lx, ly), lane_station_m=projection.station_m,
        lateral_m=distance, occupied=False,
    )
