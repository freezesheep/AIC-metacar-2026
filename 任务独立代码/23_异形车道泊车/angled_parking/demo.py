"""用二维简化车辆模型演示异形车道泊车，不连接平台。

场景是图 2.23 的斜列式车位：东西向车道北侧（或南侧）一排三个与车道
成 60° 的车位，左右两格各停一辆车，中间空位为目标。主车从西侧驶来，
在车位前的转弯起点减速到 2.5 km/h，沿半径 4.5 m 的圆弧一次转入车位，
车头朝车位深处，随后驻车保持 5 s。演示还带一阶方向盘滞后 0.5 s，用来
检查平台转向响应较慢时路径是否仍然收敛。
"""

import logging
import math
from dataclasses import replace

from .controller import (
    AngledParkingController,
    AngledParkingSettings,
    VehicleState,
)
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
STEERING_LAG_S = 0.5

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
LANE_START_X_M = -30.0
LANE_END_X_M = 30.0
LANE_EDGE_Y_M = 1.75          # 车道边线到车道中心线的距离
SLOT_LONG_M = 5.5
SLOT_SHORT_M = 2.5


def _scene(beta_deg: float = 60.0, side: float = 1.0):
    """返回 (车道, 目标车位, 停放车辆, 车位中心列表)。

    ``side=+1`` 车位在行驶方向左侧（北侧），``side=-1`` 在右侧（南侧）；
    ``beta_deg`` 是车位长轴与车道的夹角（车头朝车位深处的方向）。
    """
    if side not in (1.0, -1.0):
        raise ValueError("side 应为 +1（左侧）或 -1（右侧）。")
    beta = math.radians(beta_deg)
    d = (math.cos(beta), side * math.sin(beta))
    spacing = SLOT_SHORT_M / abs(math.sin(beta))
    entries = (-spacing, 0.0, spacing)
    centers = [(x + 0.5 * SLOT_LONG_M * d[0],
                side * LANE_EDGE_Y_M + 0.5 * SLOT_LONG_M * d[1])
               for x in entries]
    lane = PolylinePath(
        [(LANE_START_X_M, 0.0), (LANE_END_X_M, 0.0)], "演示车道"
    )
    slot_yaw = side * beta
    slots = [
        ObservedObject(
            id=index + 1, x=center[0], y=center[1], yaw_rad=slot_yaw,
            vx_mps=0.0, vy_mps=0.0,
            length_m=SLOT_LONG_M, width_m=SLOT_SHORT_M, kind="slot",
        )
        for index, center in enumerate(centers)
    ]
    parked = [
        ObservedObject(
            id=100 + index, x=centers[index][0], y=centers[index][1],
            yaw_rad=slot_yaw, vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        for index in (0, 2)
    ]
    objects = parked + slots
    oriented = orient_slots(
        slot_objects(objects), objects, lane,
        default_long_m=SLOT_LONG_M, default_short_m=SLOT_SHORT_M,
    )
    ego_xy = (LANE_START_X_M, 0.0)
    ego_station = lane.project(*ego_xy).station_m
    target = select_target_slot(
        oriented, centers[1], ego_xy, ego_station_m=ego_station,
    )
    if target is None:
        raise ValueError("演示场景没有可用空车位。")
    return lane, target, parked, centers


def _slot_contains(target, x: float, y: float, yaw: float,
                   length_m: float = EGO_LENGTH_M,
                   width_m: float = EGO_WIDTH_M) -> bool:
    half_l, half_w = 0.5 * length_m, 0.5 * width_m
    cosine, sine = math.cos(yaw), math.sin(yaw)
    for dx, dy in ((half_l, half_w), (half_l, -half_w),
                   (-half_l, -half_w), (-half_l, half_w)):
        px = x + cosine * dx - sine * dy
        py = y + sine * dx + cosine * dy
        if not point_in_obb(
            px, py, target.slot.x, target.slot.y,
            (target.axis, target.cross),
            (0.5 * target.long_m, 0.5 * target.short_m), 0.05,
        ):
            return False
    return True


def _integrate(v: float, command, step_s: float) -> float:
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


def _simulate(settings: AngledParkingSettings, beta_deg: float = 60.0,
              side: float = 1.0, steering_lag_s: float = STEERING_LAG_S,
              ego_length_m: float = EGO_LENGTH_M,
              ego_width_m: float = EGO_WIDTH_M,
              start_xy: tuple[float, float] | None = None,
              start_yaw: float = 0.0) -> dict:
    lane, target, parked, _ = _scene(beta_deg, side)
    scene_settings = replace(
        settings,
        ego_length_m=ego_length_m,
        ego_width_m=ego_width_m,
    )
    controller = AngledParkingController(
        lane, target, scene_settings, objects=tuple(parked)
    )
    logger.info(
        "离线演示：车道 %.1f m，空车位中心 (%.2f, %.2f)，夹角 %+.1f°",
        lane.length_m, target.slot.x, target.slot.y, target.angle_deg,
    )
    logger.info("泊车计划：%s", controller.plan_summary())

    if start_xy is None:
        x, y = LANE_START_X_M, 0.0
    else:
        x, y = start_xy
    yaw = start_yaw
    v = 0.0
    steer_actual = 0.0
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
            VehicleState(x, y, yaw, v, ego_length_m, ego_width_m),
            elapsed, STEP_S, steering_echo=steer_actual,
        )
        phases.add(command.phase)
        stages.add(command.stage)

        for car in parked:
            if obb_overlap(
                x, y, yaw, ego_length_m, ego_width_m,
                car.x, car.y, car.yaw_rad,
                car.length_m, car.width_m,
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
        lag = max(steering_lag_s, 1e-3)
        steer_actual += (command.steering - steer_actual) \
            * min(1.0, STEP_S / lag)
        front_angle = -MAX_WHEEL_ANGLE_RAD * steer_actual
        yaw += new_v * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_v * math.cos(yaw) * STEP_S
        y += new_v * math.sin(yaw) * STEP_S
        v = new_v

        if elapsed >= next_log:
            logger.info(
                "t=%5.1f s | %-9s | %-10s | %5.1f km/h | 挡位 %s | "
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
    final_heading = math.degrees(
        math.remainder(controller.final_nose_rad - yaw, math.tau)
    )
    inside = _slot_contains(target, x, y, yaw, ego_length_m, ego_width_m)
    return {
        "finish_s": finish_s,
        "timeout": timeout,
        "final_distance_m": final_distance,
        "final_heading_error_deg": final_heading,
        "inside_slot": inside,
        "collision": collision,
        "peak_accel_mps2": peak_accel,
        "stages": stages,
        "phases": phases,
        "target": target,
        "controller": controller,
        "final_xy": (x, y),
    }


def _report(name: str, result: dict) -> bool:
    passed = (
        result["finish_s"] is not None
        and result["final_distance_m"] <= 0.25
        and abs(result["final_heading_error_deg"]) <= 5.0
        and result["inside_slot"]
        and not result["collision"]
        and result["peak_accel_mps2"] <= 5.0
    )
    logger.info(
        "%s：%s，最终车位中心距离 %.2f m，航向误差 %+.1f°，"
        "车体在车位内 %s，碰撞 %s，峰值 |a| %.2f m/s²，"
        "完成时间 %s，阶段 %s",
        name, "通过" if passed else "未通过",
        result["final_distance_m"], result["final_heading_error_deg"],
        "是" if result["inside_slot"] else "否",
        "是" if result["collision"] else "否",
        result["peak_accel_mps2"],
        "超时" if result["finish_s"] is None
        else f"{result['finish_s']:.1f} s",
        ",".join(sorted(result["stages"])),
    )
    return passed


def run_demo(settings: AngledParkingSettings) -> int:
    forward = _simulate(settings, beta_deg=60.0, side=1.0)
    mirror = _simulate(settings, beta_deg=60.0, side=-1.0)
    # 后倾 120° 的斜列车位正向转弯角过大，auto 会改选倒车；用它演示
    # 「在哪里开始倒车」以及倒车状态机。
    backward = _simulate(settings, beta_deg=120.0, side=1.0)
    ok_forward = _report("异形泊车演示（左侧斜列 60°）", forward)
    ok_mirror = _report("异形泊车演示（右侧斜列 60°）", mirror)
    ok_backward = _report("异形泊车演示（后倾斜列 120°，自动倒车）", backward)
    return 0 if ok_forward and ok_mirror and ok_backward else 1
