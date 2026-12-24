"""垂直车道泊车（附件一 2.21）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from perpendicular_parking.controller import ParkingSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 17.0           # 接近停车场时的巡航速度
PARK_SPEED_KMH = 2.5              # 倒车入库时的最高车速
ENTRY_MODE = "reverse"            # reverse：倒车入库；forward：车头朝内
STAGE_OVERSHOOT_M = 0.5           # 倒车起点前多停的距离，抵消制动误差
HOLD_TIME_S = 5.0                 # 评分要求的驻车保持时间
HOLD_BRAKE = 1.0                  # 驻车保持制动力（挂驻车挡）
SLOT_DEPTH_M = 5.3                # 车位障碍物缺少尺寸时的默认深度
SLOT_WIDTH_M = 2.7                # 车位障碍物缺少尺寸时的默认宽度
BLINKER_DISTANCE_M = 30.0         # 距入库点该距离内打开对应转向灯
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.21 的时限
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒
TRAINING_SPEED_CAP_KMH = 17.2     # 训练端持续限速实测值


def main() -> int:
    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "目标 %.1f km/h 高于训练端实测持续限速 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = ParkingSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        park_speed_kmh=PARK_SPEED_KMH,
        entry_mode=ENTRY_MODE,
        stage_overshoot_m=STAGE_OVERSHOOT_M,
        hold_time_s=HOLD_TIME_S,
        hold_brake=HOLD_BRAKE,
        slot_depth_m=SLOT_DEPTH_M,
        slot_width_m=SLOT_WIDTH_M,
        blinker_distance_m=BLINKER_DISTANCE_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from perpendicular_parking.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from perpendicular_parking.metacar_runner import run_metacar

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
