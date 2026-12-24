"""任务 26 车辆汇入。默认连接本机训练端，demo 运行离线闭环。"""

import argparse
import logging
import sys

from controller import Settings

CRUISE_SPEED_KMH = 14.0
CURVE_LATERAL_ACCEL_MPS2 = 0.85
FINISH_SPEED_MPS = 1.0
FINISH_BRAKE = 0.05
SCENE_TIME_LIMIT_S = 200.0
LOG_INTERVAL_S = 0.5


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="任务 26 车辆汇入")
    parser.add_argument("mode", nargs="?", choices=("metacar", "demo"), default="metacar")
    args = parser.parse_args(argv)
    settings = Settings(cruise_kmh=CRUISE_SPEED_KMH,
                        lateral_accel_mps2=CURVE_LATERAL_ACCEL_MPS2,
                        finish_speed_mps=FINISH_SPEED_MPS,
                        finish_brake=FINISH_BRAKE, time_limit_s=SCENE_TIME_LIMIT_S)
    if args.mode == "demo":
        from demo import run_demo

        return run_demo(settings)
    from metacar_runner import run_metacar

    return run_metacar(settings, LOG_INTERVAL_S)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
