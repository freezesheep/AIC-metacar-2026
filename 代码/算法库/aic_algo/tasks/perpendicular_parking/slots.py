"""车位识别、可用车位选择与车位占用判断。

平台通过 ``ObstacleType.PARKING_SLOT``（值 30）下发车位矩形，随帧的
``ObstacleType.CAR/TRUCK/...`` 下发停放车辆。本模块把障碍物转换成与 SDK
无关的数据对象，再按车道方向把车位矩形摆正：车位深度沿车道法向、宽度沿
车道切向，这样占用判断不依赖车位字段的长宽顺序。
"""

import logging
import math
from dataclasses import dataclass

from .geometry import PolylinePath, obb_overlap_axes, point_in_obb

logger = logging.getLogger(__name__)

#: 停放车辆类障碍物。静态障碍物也参与占用判断，避免把石墩等误当成空位。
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
    """平台下发的车位矩形，长短边含义由字段长度决定。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class OrientedSlot:
    """沿车道摆正后的车位：``inward`` 指向车位深处，``along`` 是车道方向。

    ``on_path=True`` 表示车位中心几乎落在路线上（平台路线可能已经驶入
    车位），此时 ``inward`` 取路线进入车位的切向、``along`` 取其法向，
    ``lateral_m`` 不再代表可用的入库半径，只能沿路线直接入库。
    """

    slot: ParkingSlot
    inward: tuple[float, float]
    along: tuple[float, float]
    depth_m: float              # 沿 inward 的深度
    cross_m: float              # 沿 along 的宽度
    lane_point: tuple[float, float]
    lane_station_m: float
    lateral_m: float            # 车位中心到车道中心线的距离
    occupied: bool
    on_path: bool = False

    @property
    def inward_heading_rad(self) -> float:
        return math.atan2(self.inward[1], self.inward[0])

    @property
    def along_heading_rad(self) -> float:
        return math.atan2(self.along[1], self.along[0])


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
        # 静态障碍物里可能有锥桶等小件，不按车辆占用处理。
        if obj.kind == "static" and min(obj.length_m, obj.width_m) < 1.0:
            continue
        if obb_overlap_axes(cx, cy, axis, half, obj.x, obj.y, obj.yaw_rad,
                            obj.length_m, obj.width_m, margin_m):
            return True
    return False


#: 车位中心离车道中心线小于该值时，视为路线正好穿过车位，改用车位处的路线切向。
ON_PATH_DISTANCE_M = 0.5


def orient_slots(slots, objects, lane_path: PolylinePath,
                 default_depth_m: float = 5.3,
                 default_cross_m: float = 2.7,
                 max_lateral_m: float = 20.0) -> list[OrientedSlot]:
    """把车位按车道摆正并判断是否被占用。

    深度取车位长宽中的较大值、宽度取较小值：垂直车位无论平台把长边
    记在 ``length`` 还是 ``width`` 上，都能得到正确的矩形。车位中心
    离车道中心线超过 ``max_lateral_m`` 的条目会被忽略；小于
    ``ON_PATH_DISTANCE_M`` 时改用路线切向摆正，供「路线已
    包含入库段」的直接入库分支使用。
    """
    result: list[OrientedSlot] = []
    for slot in slots or ():
        projection = lane_path.project(slot.x, slot.y)
        lx, ly, heading = lane_path.point_at(projection.station_m)
        dx, dy = slot.x - lx, slot.y - ly
        distance = math.hypot(dx, dy)
        if distance > max_lateral_m:
            continue

        on_path = distance < ON_PATH_DISTANCE_M
        if on_path:
            # 路线穿过车位中心时，路线切向就是车辆驶入车位的方向，也是
            # 车位深度方向；比依赖平台车位 ori_z 的正负/含义更稳妥。
            inward = (math.cos(heading), math.sin(heading))
            along = (-math.sin(heading), math.cos(heading))
            depth = max(slot.length_m, slot.width_m)
            cross = min(slot.length_m, slot.width_m)
        else:
            inward = (dx / distance, dy / distance)
            along = (math.cos(heading), math.sin(heading))
            depth = max(slot.length_m, slot.width_m)
            cross = min(slot.length_m, slot.width_m)
            # 进场线可能斜切车位。以车道确定行驶方向和左右侧，以可信的
            # 车位长轴确定最终车身朝向，避免把窄车位旋转到车道法向。
            depth_angle = slot.yaw_rad + (math.pi / 2 if slot.width_m > slot.length_m else 0.0)
            if abs(math.cos(depth_angle - heading)) <= math.sin(math.radians(12.0)):
                nx, ny = math.cos(depth_angle), math.sin(depth_angle)
                if dx * nx + dy * ny < 0.0:
                    nx, ny = -nx, -ny
                inward = (nx, ny)
                along = (ny, -nx) if ny * along[0] - nx * along[1] > 0.0 else (-ny, nx)
        if depth <= 0.0 or cross <= 0.0:
            depth, cross = default_depth_m, default_cross_m

        half = (0.5 * depth, 0.5 * cross)
        occupied = _slot_occupied(
            slot.x, slot.y, (inward, along), half, objects
        )
        result.append(OrientedSlot(
            slot=slot, inward=inward, along=along,
            depth_m=depth, cross_m=cross,
            lane_point=(lx, ly), lane_station_m=projection.station_m,
            lateral_m=distance, occupied=occupied, on_path=on_path,
        ))
    return result


def select_target_slot(slots, end_point: tuple[float, float] | None,
                       ego_xy: tuple[float, float],
                       ego_station_m: float | None = None
                       ) -> OrientedSlot | None:
    """从空车位中选一个目标。

    选择顺序：
    1. 终点（平台检查点）落在其中的空车位；
    2. 距终点最近的空车位（终点在停车场范围内时）；
    3. 优先选车道弧长在自车前方、距自车最近的空车位；都不在前方时
       退回距自车最近的空车位。
    """
    empty = [slot for slot in slots or () if not slot.occupied]
    if not empty:
        # 平台只下发一个车位时，多半下发的就是目标可用车位；占用判断若
        # 因车位尺寸/朝向与平台不一致而误判，仍尝试使用它。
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
                            slot.slot.y, (slot.inward, slot.along),
                            (0.5 * slot.depth_m, 0.5 * slot.cross_m), 0.6)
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
            if slot.lane_station_m + slot.lateral_m > ego_station_m + 0.5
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
                   default_depth_m: float = 5.3,
                   default_cross_m: float = 2.7) -> OrientedSlot | None:
    """没有车位障碍物时，用平台终点和车道方向构造一个车位。

    仅在终点确实偏离车道（>1 m）时使用；调用方应把日志标为兜底。
    """
    projection = lane_path.project(end_point[0], end_point[1])
    lx, ly, heading = lane_path.point_at(projection.station_m)
    dx, dy = end_point[0] - lx, end_point[1] - ly
    distance = math.hypot(dx, dy)
    if distance < 1.0 or distance > 20.0:
        return None
    inward = (dx / distance, dy / distance)
    along = (math.cos(heading), math.sin(heading))
    slot = ParkingSlot(
        id=-1, x=end_point[0], y=end_point[1], yaw_rad=0.0,
        length_m=default_depth_m, width_m=default_cross_m,
    )
    return OrientedSlot(
        slot=slot, inward=inward, along=along,
        depth_m=default_depth_m, cross_m=default_cross_m,
        lane_point=(lx, ly), lane_station_m=projection.station_m,
        lateral_m=distance, occupied=False,
    )
