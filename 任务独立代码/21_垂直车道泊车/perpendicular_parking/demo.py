"""用二维简化车辆模型演示垂直车道泊车，不连接平台。

场景是一条东西向车道，车道北侧一排三个垂直车位，左右两个车位各停
一辆车，中间车位为空。主车从西侧驶来，越过空车位后停在倒车起点，
沿四分之一圆弧倒车进入空车位，车头朝车道，随后驻车保持 5 s。演示
检查最终车位中心误差、航向误差、碰撞、峰值加速度和完成时间。
"""

import logging
import math

from .controller import ParkingController, ParkingSettings, VehicleState
from .geometry import PolylinePath, obb_overlap, point_in_obb
from .slots import (
    ObservedObject,
    orient_slots,
    select_target_slot,
    slot_objects,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
LOG_INTERVAL_S = 2.0
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
PARK_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01
SPEED_CAP_MPS = 17.2 / 3.6

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
LANE_WIDTH_M = 3.5
LANE_START_X_M = -30.0
LANE_END_X_M = 25.0
SLOT_DEPTH_M = 5.3
SLOT_WIDTH_M = 2.7
SLOT_CENTER_Y_M = 0.5 * LANE_WIDTH_M + 0.5 * SLOT_DEPTH_M   # 4.4 m
SLOT_CENTERS_X_M = (-3.0, 0.0, 3.0)
OCCUPIED_SLOT_X_M = (-3.0, 3.0)


def _scene(side: float = 1.0):
    """返回 (车道, 目标车位, 停放车辆)。

    ``side=+1`` 时车位在行驶方向左侧（北侧），``side=-1`` 时在右侧（南侧）。
    """
    if side not in (1.0, -1.0):
        raise ValueError("side 应为 +1（左侧）或 -1（右侧）。")
    slot_y = side * SLOT_CENTER_Y_M
    yaw = side * math.pi / 2.0
    lane = PolylinePath(
        [(LANE_START_X_M, 0.0), (LANE_END_X_M, 0.0)], "演示车道"
    )
    slots = [
        ObservedObject(
            id=index + 1, x=x, y=slot_y, yaw_rad=yaw,
            vx_mps=0.0, vy_mps=0.0,
            length_m=SLOT_DEPTH_M, width_m=SLOT_WIDTH_M, kind="slot",
        )
        for index, x in enumerate(SLOT_CENTERS_X_M)
    ]
    parked = [
        ObservedObject(
            id=100 + index, x=x, y=slot_y, yaw_rad=yaw,
            vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        for index, x in enumerate(OCCUPIED_SLOT_X_M)
    ]
    objects = parked + slots
    oriented = orient_slots(slot_objects(objects), objects, lane)
    ego_xy = (LANE_START_X_M, 0.0)
    ego_station = lane.project(*ego_xy).station_m
    target = select_target_slot(
        oriented, end_point=(0.0, slot_y), ego_xy=ego_xy,
        ego_station_m=ego_station,
    )
    if target is None:
        raise ValueError("演示场景没有可用空车位。")
    return lane, target, parked


def _empty_slot_contains(target, x: float, y: float, yaw: float) -> bool:
    """车体中心附近的四个角是否都在车位矩形内。"""
    half_l, half_w = 0.5 * EGO_LENGTH_M, 0.5 * EGO_WIDTH_M
    cosine, sine = math.cos(yaw), math.sin(yaw)
    for dx, dy in ((half_l, half_w), (half_l, -half_w),
                   (-half_l, half_w), (-half_l, -half_w)):
        px = x + cosine * dx - sine * dy
        py = y + sine * dx + cosine * dy
        if not point_in_obb(
            px, py, target.slot.x, target.slot.y,
            (target.inward, target.along),
            (0.5 * target.depth_m, 0.5 * target.cross_m),
            0.05,
        ):
            return False
    return True


def _integrate(v: float, command, step_s: float) -> float:
    """简化纵向模型：油门沿挡位方向加速，刹车与阻力反向。"""
    if command.gear == "parking":
        if abs(v) <= 1e-6:
            return 0.0
        return v - math.copysign(min(abs(v), PARK_DECEL_MPS2 * step_s), v)

    direction = -1.0 if command.gear == "reverse" else 1.0
    engine = THROTTLE_ACCEL_MPS2 * command.throttle * direction
    drag = 0.0
    brake = 0.0
    if abs(v) > 0.02:
        sign = math.copysign(1.0, v)
        drag = (ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * abs(v)) * sign
        brake = BRAKE_DECEL_MPS2 * command.brake * sign
    new_v = v + (engine - drag - brake) * step_s
    if brake != 0.0 and v != 0.0 and new_v * v < 0.0 and engine * v <= 0.0:
        new_v = 0.0
    return max(-SPEED_CAP_MPS, min(SPEED_CAP_MPS, new_v))


def _simulate(settings: ParkingSettings, start: tuple[float, float] | None = None,
              yaw: float = 0.0, side: float = 1.0) -> dict | None:
    """闭环演示；``start`` 为 None 时使用场景默认起点。"""
    lane, target, parked = _scene(side)
    controller = ParkingController(lane, target, settings)
    logger.info("离线演示：车道 %.1f m，空车位中心 (%.2f, %.2f)",
                lane.length_m, target.slot.x, target.slot.y)
    logger.info("泊车计划：%s", controller.plan_summary())

    if start is None:
        x, y = LANE_START_X_M, 0.0
    else:
        x, y = start
    v = 0.0
    peak_accel = 0.0
    collision = False
    phases: set[str] = set()
    stages: set[str] = set()
    finish_s: float | None = None
    timeout = False
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)
    next_log = 0.0

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        command = controller.update(
            VehicleState(x, y, yaw, v, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, STEP_S,
        )
        phases.add(command.phase)
        stages.add(command.stage)

        for car in parked:
            if obb_overlap(
                x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                car.x, car.y, car.yaw_rad, car.length_m, car.width_m,
            ):
                collision = True

        if command.done:
            finish_s = elapsed
            break
        if command.timeout:
            timeout = True
            break

        new_v = _integrate(v, command, STEP_S)
        peak_accel = max(peak_accel, abs(new_v - v) / STEP_S)
        front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
        yaw += new_v * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_v * math.cos(yaw) * STEP_S
        y += new_v * math.sin(yaw) * STEP_S
        v = new_v

        if elapsed >= next_log:
            logger.info(
                "t=%5.1f s | %-8s | %-8s | %5.1f km/h | 挡位 %s | "
                "剩余 %5.2f m | 车位距 %5.2f m | 航向差 %+6.1f° | "
                "目标 %4.1f km/h | 转向 %+.2f | 油门 %.3f | 刹车 %.3f",
                elapsed, command.stage, command.phase, v * 3.6,
                {"drive": "D", "reverse": "R", "parking": "P"}[command.gear],
                command.remaining_m, command.slot_distance_m,
                command.slot_heading_error_deg,
                command.target_speed_mps * 3.6, command.steering,
                command.throttle, command.brake,
            )
            next_log = elapsed + LOG_INTERVAL_S

    final_distance = math.hypot(x - target.slot.x, y - target.slot.y)
    final_heading_error = math.degrees(
        math.remainder(controller.final_nose_rad - yaw, math.tau)
    )
    return {
        "finish_s": finish_s,
        "timeout": timeout,
        "final_distance_m": final_distance,
        "final_heading_error_deg": final_heading_error,
        "inside_slot": _empty_slot_contains(target, x, y, yaw),
        "collision": collision,
        "peak_accel_mps2": peak_accel,
        "stages": stages,
        "phases": phases,
        "target": target,
        "controller": controller,
    }


def run_demo(settings: ParkingSettings) -> int:
    result = _simulate(settings)
    if result is None:
        return 1
    passed = (
        result["finish_s"] is not None
        and result["final_distance_m"] <= 0.5
        and abs(result["final_heading_error_deg"]) <= 15.0
        and result["inside_slot"]
        and not result["collision"]
        and result["peak_accel_mps2"] <= 5.0
    )
    logger.info(
        "垂直泊车演示：%s，最终车位中心距离 %.2f m，航向误差 %+.1f°，"
        "车体在车位内 %s，碰撞 %s，峰值 |a| %.2f m/s²，阶段 %s",
        "通过" if passed else "未通过",
        result["final_distance_m"], result["final_heading_error_deg"],
        "是" if result["inside_slot"] else "否",
        "是" if result["collision"] else "否",
        result["peak_accel_mps2"],
        ",".join(sorted(result["stages"])),
    )
    return 0 if passed else 1
