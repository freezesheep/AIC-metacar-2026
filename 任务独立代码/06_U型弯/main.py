"""U 型弯（附件一 2.6）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from u_turn.controller import UTurnSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 17.0           # 直线段巡航速度，远低于 60 km/h 限速，兼顾较短场景时限
FINISH_DECEL_MPS2 = 0.7           # 终点降速区的规划减速度
FINISH_ZONE_M = 0.0               # 0：按巡航速度自动取最小安全降速区；手动指定时必须足够长
STOP_MARGIN_M = 0.10              # 与控制器默认余量一致
TRAINING_SPEED_CAP_KMH = 17.2     # 训练端主车实测车速上限
MIN_FINISH_ZONE_M = 24.0          # 巡航速度下的安全降速区

TURN_RADIUS_M = 50.0              # 赛题 U 型弯半径，仅用于路线缺失时的兜底
SCENE_TIME_LIMIT_S = 100.0        # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒


def finish_zone_m() -> float:
    """按巡航速度计算最小安全降速区，避免进入降速区时目标车速跳变。"""
    if FINISH_ZONE_M > 0.0:
        return FINISH_ZONE_M
    required = ((CRUISE_SPEED_KMH / 3.6) ** 2 / (2.0 * FINISH_DECEL_MPS2)
                + STOP_MARGIN_M)
    return max(MIN_FINISH_ZONE_M, required + 0.5)


def main() -> int:
    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "训练端主车实测车速上限约 %.1f km/h；目标 %.1f km/h 会使油门长期饱和，"
            "建议不超过 17.0 km/h。",
            TRAINING_SPEED_CAP_KMH, CRUISE_SPEED_KMH,
        )

    settings = UTurnSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        finish_decel_mps2=FINISH_DECEL_MPS2,
        finish_zone_m=finish_zone_m(),
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from u_turn.demo import run_demo

        return run_demo(settings, TURN_RADIUS_M)

    if MODE == "metacar":
        from u_turn.metacar_runner import run_metacar

        run_metacar(settings, TURN_RADIUS_M, LOG_INTERVAL_S)
        return 0

    raise ValueError(f"MODE 应为 demo 或 metacar，当前为 {MODE!r}。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        sys.exit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
