"""任务 25 绿灯禁行。直接运行连接平台，传入 demo 运行离线闭环。"""

import argparse
import logging
import sys

from controller import Settings

MODE = "metacar"                 # metacar / demo
CRUISE_SPEED_KMH = 18
INTERSECTION_SPEED_KMH = 12.0
GREEN_CROSSING_KMH = 17.2         # 平台实测直行速度上限，用于控制及时间估算
SIGNAL_GUARD_DISTANCE_M = 35.0    # 从入口停止线量起的信号判定范围，含观测裕量
STOP_FRONT_M = 1.4               # 停稳后车头距停止线的目标距离
FINAL_STOP_BRAKE = 0.05          # 临停末段到放行前固定使用的归一化刹车指令
EXIT_BUFFER_M = 2.0              # 整车驶出后，在出口保留的额外距离
EXIT_CONFIRM_S = 0.6             # 放行条件连续满足的时间
FALLBACK_INTERSECTION_M = 22.0   # 地图没有出口车道时使用
SCENE_TIME_LIMIT_S = 200.0
LOG_INTERVAL_S = 0.5


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="任务 25 绿灯禁行")
    parser.add_argument("mode", nargs="?", choices=("metacar", "demo"), default=MODE)
    args = parser.parse_args(argv)
    settings = Settings(
        cruise_kmh=CRUISE_SPEED_KMH,
        intersection_kmh=INTERSECTION_SPEED_KMH,
        crossing_kmh=GREEN_CROSSING_KMH,
        signal_guard_distance_m=SIGNAL_GUARD_DISTANCE_M,
        stop_front_m=STOP_FRONT_M,
        final_stop_brake=FINAL_STOP_BRAKE,
        exit_buffer_m=EXIT_BUFFER_M,
        clear_time_s=EXIT_CONFIRM_S,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )
    if args.mode == "demo":
        from demo import run_demo

        return run_demo(settings)
    from metacar_runner import run_metacar

    return run_metacar(settings, FALLBACK_INTERSECTION_M, LOG_INTERVAL_S)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
