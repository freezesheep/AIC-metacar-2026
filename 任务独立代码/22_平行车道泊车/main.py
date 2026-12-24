"""平行车道泊车（附件一 2.22）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from parallel_parking.controller import ParallelParkingSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 15.0           # 车道巡航速度
PARK_SPEED_KMH = 2.5              # 倒车入库最高车速
ARC_RADIUS_M = 4.5                # 基准圆弧半径（仅用于参考路径日志）
STRAIGHT_TAIL_M = 0.30            # 圆弧后的直线对正段（参考路径）
STAGE_DISTANCE_M = 7.50           # 停位点距车位中心的车道距离
MANEUVER_LEAD_M = 1.50            # 倒车先沿车道直退的距离
MANEUVER_END_BACK_M = 0.45        # S 形终点在车位中心后方的距离
STAGING_OVERSHOOT_M = 0.40        # 停位点沿车道多停的距离（保留参数）
HOLD_TIME_S = 5.0                 # 评分要求的驻车保持时间
HOLD_BRAKE = 1.0                  # 驻车保持制动力（挂驻车挡）
SLOT_LONG_M = 6.5                 # 车位长度默认值（沿车道）
SLOT_SHORT_M = 2.6                # 车位宽度默认值（垂直车道）
BLINKER_DISTANCE_M = 30.0         # 距入库点该距离内打开对应转向灯
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.22 的时限
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒
TRAINING_SPEED_CAP_KMH = 17.2     # 训练端持续限速实测值


def main() -> int:
    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "目标 %.1f km/h 高于训练端实测持续限速 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = ParallelParkingSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        park_speed_kmh=PARK_SPEED_KMH,
        arc_radius_m=ARC_RADIUS_M,
        straight_tail_m=STRAIGHT_TAIL_M,
        stage_distance_m=STAGE_DISTANCE_M,
        maneuver_lead_m=MANEUVER_LEAD_M,
        maneuver_end_back_m=MANEUVER_END_BACK_M,
        staging_overshoot_m=STAGING_OVERSHOOT_M,
        hold_time_s=HOLD_TIME_S,
        hold_brake=HOLD_BRAKE,
        slot_long_m=SLOT_LONG_M,
        slot_short_m=SLOT_SHORT_M,
        blind_distance_m=BLINKER_DISTANCE_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from parallel_parking.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from parallel_parking.metacar_runner import run_metacar

        return run_metacar(settings, LOG_INTERVAL_S)

    raise ValueError(f"MODE 应为 demo 或 metacar，当前为 {MODE!r}。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        sys.exit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
