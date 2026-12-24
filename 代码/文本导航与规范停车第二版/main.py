"""VLA 文本导航与规范停车 · 自主导航、采集、离线识别、路径试算和回放入口。"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import config

log = logging.getLogger(__name__)


def positive_seconds(value: str):
    t = float(value)
    if not math.isfinite(t) or t <= 0:
        raise argparse.ArgumentTypeError("请输入大于零的有限秒数。")
    return t


def cli(argv):
    parser = argparse.ArgumentParser(description="VLA 场景采样、任务牌识别、离线路径试算与回放")
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="读取任务牌，执行住宅单元或园区入口导航、空位或指定车位泊车")
    run.add_argument("--output", type=Path, default=config.RUNS, help="导航日志和识别证据总目录")
    cap = modes.add_parser("capture", help="连接训练端，静止采集开场画面")
    cap.add_argument(
        "--duration",
        type=positive_seconds,
        default=config.DURATION_S,
        help="采样窗口，默认 5 仿真秒",
    )
    cap.add_argument(
        "--interval",
        type=positive_seconds,
        default=config.INTERVAL_S,
        help="采样间隔，默认 0.5 仿真秒",
    )
    cap.add_argument("--output", type=Path, default=config.CAPTURES, help="采样总目录")
    cap.add_argument(
        "--exit-after-capture",
        action="store_true",
        help="窗口结束后主动断开训练连接，默认持续驻车至训练端停止",
    )
    survey = modes.add_parser("survey", help="训练端低速直行至两排楼之间，采集后驻车")
    survey.add_argument(
        "--speed",
        type=positive_seconds,
        default=config.SURVEY_SPEED_MPS,
        help=f"目标速度 {config.SURVEY_MIN_SPEED_MPS} 至 {config.SURVEY_MAX_SPEED_MPS} m/s，"
        f"默认 {config.SURVEY_SPEED_MPS} m/s",
    )
    survey.add_argument(
        "--interval",
        type=positive_seconds,
        help=f"采样间隔 {config.SURVEY_MIN_INTERVAL_S} 至 1.0 仿真秒，"
        f"默认根据目标速度按约 {config.SURVEY_SPACING_M} 米一组自动换算",
    )
    survey.add_argument("--output", type=Path, default=config.SURVEYS)
    inspect = modes.add_parser("survey-report", help="离线核对动态测绘的左右画面、门牌及障碍")
    inspect.add_argument("--input", type=Path, help="动态采样目录，默认最新一轮")
    rep = modes.add_parser("replay", help="离线检查、生成并打开回放页")
    rep.add_argument("--input", type=Path, help="一次采样目录，默认选最新记录")
    rep.add_argument("--no-open", action="store_true", help="生成报告后不打开浏览器")
    ocr = modes.add_parser("ocr", help="离线识别任务牌、解析指令并更新回放页")
    plan = modes.add_parser("plan", help="离线定位入口并试算候选路线，不下发控制")
    for mode in (ocr, plan):
        source = mode.add_mutually_exclusive_group()
        source.add_argument("--input", type=Path, help="一次采样目录，默认选最新记录")
        source.add_argument("--all", action="store_true", help="处理 captures 下所有采样批次")
    args = parser.parse_args(argv)
    if args.mode == "survey":
        try:
            args.interval = config.survey_interval(args.speed, args.interval)
        except ValueError as exc:
            parser.error(str(exc))
    return args



def main(argv=None):
    # ================= 驾驶参数设置 =================
    MAX_SPEED_KMH = 30.0  # 最大车速，单位 km/h
    MAX_ACCEL_MPS2 = 5  # 最大纵向加速度绝对值，单位 m/s²
    # ================================================

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = cli(argv)
    try:
        if args.mode == "survey-report":
            from replay import latest_recording
            from survey_report import analyze

            analyze(args.input or latest_recording(config.SURVEYS))
            return 0
        if args.mode in ("ocr", "plan"):
            from replay import latest_recording

            folders = (
                [p.parent for p in sorted(config.CAPTURES.glob("*/static.json"))]
                if args.all
                else [args.input or latest_recording(config.CAPTURES)]
            )
            if args.mode == "plan":
                from navigation.plan import run_plan

                return run_plan(folders)
            from perception.batch import run_ocr

            return run_ocr(folders)

        if args.mode == "replay":
            from replay import build_report, latest_recording

            folder = (args.input or latest_recording(config.CAPTURES)).resolve()
            result = build_report(folder)
            page = folder / "index.html"
            print(f"离线回放  {result['scene']}　{result['samples']} 组，{result['images']} 张原图")
            print(
                f"楼栋 {result['buildings']}　区域 {result['regions']}　车位 {result['slots']}　车辆 {result['vehicles']}"
            )
            if result["warnings"]:
                print(f"共 {len(result['warnings'])} 条提示，请查看 summary.json")
            print(page)
            if not args.no_open:
                webbrowser.open(page.as_uri())
            return 0

        from metacar import SceneAPI

        from capture import record
        from control.speed import DriveLimits

        limits = DriveLimits(MAX_SPEED_KMH, MAX_ACCEL_MPS2)

        config.LOGS.mkdir(exist_ok=True, parents=True)
        path = config.LOGS / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            handlers=[
                logging.FileHandler(path, encoding="utf-8"),
                logging.StreamHandler(sys.stdout),
            ],
        )
        args.output.mkdir(parents=True, exist_ok=True)
        api = SceneAPI()
        if args.mode == "run":
            from controller import navigate
            from perception.ocr import SignReader

            log.info(
                "加载本地中文 OCR。车速上限 %.1f km/h，加速度上限 %.2f m/s²。",
                limits.speed_kmh,
                limits.accel_mps2,
            )
            reader = SignReader()
            if config.PERCEPTION_BACKEND == "multiview":
                from perception.multiview import MultiViewDetector

                detector = MultiViewDetector()
                detector.warmup()
                log.info("已加载多视角视觉后端（YOLO11n-seg + 专项路障 + 极小锥桶%s），CPU 线程 %d",
                         " + 前视摩托车/行人补充" if getattr(detector, "yolox", None) is not None else "",
                         config.MULTIVIEW_THREADS)
            else:
                from perception.yolo import VehicleDetector

                detector = VehicleDetector()
                detector.warmup()
                log.info("已加载本地 YOLOX-Tiny，CPU 线程 %d，车辆置信度 %.2f",
                         config.YOLO_THREADS, config.YOLO_CONFIDENCE)
            log.info("等待训练端连接，连接后按平台下发的地图和传感器数据检查运行条件。")
            api.connect()
            navigate(api, args.output.resolve(), limits, reader, detector=detector)
            return 0
        log.info("等待训练端连接。")
        if args.mode == "survey":
            from survey import run_survey

            args.speed = min(args.speed, limits.speed * 0.92)
            config.check_survey_speed(args.speed)
            log.info(
                "低速动态采集，目标 %.2f m/s，采样间隔 %.3f 秒，直行至楼间后停车。",
                args.speed,
                args.interval,
            )
            api.connect()
            run_survey(api, args.output.resolve(), args.speed, args.interval, limits=limits)
            return 0
        log.info(
            "采集 %.2f 仿真秒，间隔 %.2f 秒。输出目录 %s",
            args.duration,
            args.interval,
            args.output.resolve(),
        )
        if not args.exit_after_capture:
            log.info("写出回放后将继续驻车，可在训练端停止本轮。")
        api.connect()
        record(
            api,
            output=args.output.resolve(),
            duration=args.duration,
            interval=args.interval,
            exit_after=args.exit_after_capture,
        )
        return 0
    except KeyboardInterrupt:
        print("已停止。已落盘的采样可用 replay 查看。")
        return 130
    except ImportError as exc:
        print(f"依赖导入失败，请按 requirements.txt 安装。{exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        if getattr(exc, "winerror", None) == 10048:
            log.error("训练端口被占用，请先停止其他 MetaCar 采集或控制程序。")
        log.error("操作失败  %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
