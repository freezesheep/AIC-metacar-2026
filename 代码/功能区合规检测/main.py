"""功能区合规检测。仅 submit 命令可向本轮仿真发送答案。"""
import argparse
import logging
import math
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from zone_data import APPROACHES, CAPTURES, PATROLS, ROOT
from zone_replay import build_report, latest_recording


def seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("请输入有限正数，单位为仿真秒。")
    return number


def cli(argv=None):
    parser = argparse.ArgumentParser(description="功能区合规检测 · 采集、读牌、巡检、判定和上报")
    modes = parser.add_subparsers(dest="mode", required=True)
    cap = modes.add_parser("capture", help="连接训练端并静止采样，不提交结果")
    cap.add_argument("--duration", type=seconds, default=5.0, help="采集时长，默认 5 仿真秒")
    cap.add_argument("--interval", type=seconds, default=0.5, help="采样间隔，默认 0.5 仿真秒")
    cap.add_argument("--exit-after-capture", action="store_true", help="采完主动断开，默认继续驻车")
    modes.add_parser("approach", help="训练端低速靠近入口牌，停车后多帧 OCR 和规则解析")
    modes.add_parser("patrol", help="从起点读牌，巡检目标功能区并识别车辆，不提交")
    modes.add_parser("submit", help="从头读牌并巡检，终点驻车后发送本轮完整答案一次")
    judge = modes.add_parser("judge", help="离线核对已保存的巡检并生成违规分组，不连接平台")
    judge.add_argument("--input", type=Path, help="完整巡检目录，默认 patrols 中最近一轮")
    judge.add_argument("--no-open", action="store_true", help="不打开浏览器")
    inspect = modes.add_parser("inspect", help="离线复核本任务的巡检或入口采样，报告另存 inspections")
    inspect.add_argument("--input", type=Path, help="单轮目录，默认最近一次巡检")
    inspect.add_argument("--no-open", action="store_true", help="不打开浏览器")
    obstacles = modes.add_parser("obstacles", help="仅离线复核 SDK 记录及四路障碍物图像")
    obstacles.add_argument("--input", type=Path, help="单轮目录，默认最近一次判定上报记录")
    obstacles.add_argument("--no-open", action="store_true", help="不打开浏览器")
    ocr = modes.add_parser("ocr", help="离线试读已有采样，结果另存 reviews")
    ocr.add_argument("--input", type=Path, help="单次记录目录，默认优先选最近的靠近读牌记录")
    ocr.add_argument("--no-open", action="store_true", help="不打开浏览器")
    view = modes.add_parser("replay", help="校验原图，重建本任务的地图与回放页")
    view.add_argument("--approach", action="store_true", help="回放最近一次低速读牌")
    view.add_argument("--input", type=Path, help="指定单次采集目录，默认最近一轮")
    view.add_argument("--no-open", action="store_true", help="仅更新文件，不打开浏览器")
    return parser.parse_args(argv)


def connect(args):
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(path, encoding="utf-8")])
    from metacar import SceneAPI
    if args.mode in ("approach", "patrol", "submit"):
        from zone_board import BoardReader
        from zone_run import run_approach

        folder = {"patrol": PATROLS, "approach": APPROACHES, "submit": ROOT/"submissions"}[args.mode]
        folder.mkdir(exist_ok=True)
        logging.info("功能区合规检测 · 加载本地读牌模型")
        reader = BoardReader()
        if args.mode in ("patrol", "submit"):
            import cv2
            from zone_patrol import run_patrol

            # 同一时刻已有四路相机、识别和写盘并行，避免每个小图像算子再开一组线程。
            cv2.setNumThreads(1)
            api = SceneAPI()
            submit = args.mode == "submit"
            if submit:
                logging.info("判定上报模式。仅完成本轮巡检并确认 P 挡后发送一次，请等候判定报告。")
            else:
                logging.info("巡检识别模式，不提交答案。看到巡检报告后可在训练端结束。")
            logging.info("输出目录 %s", folder)
            api.connect()
            run_patrol(api, reader, folder, submit=submit)
            return
        api = SceneAPI()
        logging.info("等待功能区训练场景。将低速直行、驻车读牌，不提交答案。")
        logging.info("输出目录 %s，看到读牌报告路径后可在训练端结束。", APPROACHES)
        api.connect()
        run_approach(api, reader)
        return
    from zone_capture import record

    CAPTURES.mkdir(exist_ok=True)
    api = SceneAPI()
    logging.info("功能区合规检测 · 等待元动力训练端连接。仅静止采集，不提交答案。")
    logging.info("采集 %g 仿真秒，每 %g 秒一组，保存至 %s", args.duration, args.interval, CAPTURES)
    if not args.exit_after_capture:
        logging.info("采完后保持驻车，出现回放路径后可在训练端结束本轮。")
    api.connect()
    record(api, output=CAPTURES, duration=args.duration, interval=args.interval,
           exit_after=args.exit_after_capture)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = cli(argv)
    try:
        if args.mode in ("capture", "approach", "patrol", "submit"):
            connect(args)
        elif args.mode == "judge":
            from zone_verdict import judge_recording

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            source = args.input or latest_recording(PATROLS)
            output = ROOT / "decisions" / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
            result = judge_recording(source, output)
            if not args.no_open:
                webbrowser.open((output / "verdict.html").as_uri())
            if not result["ready"]:
                return 2
        elif args.mode == "obstacles":
            from zone_obstacle_report import diagnose

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            source = args.input or latest_recording(ROOT/"submissions")
            output = ROOT / "inspections" / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
            diagnose(source, output)
            if not args.no_open:
                webbrowser.open((output/"obstacles.html").as_uri())
        elif args.mode == "inspect":
            from zone_board import BoardReader
            from zone_patrol import inspect_recording

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            source = args.input or latest_recording(PATROLS)
            output = ROOT / "inspections" / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
            inspect_recording(source, output, BoardReader())
            if not args.no_open:
                webbrowser.open((output / "patrol.html").as_uri())
        elif args.mode == "ocr":
            from zone_board import BoardReader
            from zone_reading import recognize

            source = args.input
            if source is None:
                try:
                    source = latest_recording(APPROACHES)
                except ValueError:
                    source = latest_recording()
            logging.basicConfig(level=logging.INFO, format="%(message)s")
            output = ROOT / "reviews" / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
            recognize(source, output, BoardReader())
            if not args.no_open:
                webbrowser.open((output / "rules.html").as_uri())
        else:
            folder = (args.input or latest_recording(APPROACHES if args.approach else CAPTURES)).resolve()
            summary = build_report(folder)
            print(f'功能区 {len(summary["zone_ids"])} 个，采样 {summary["samples"]} 组，'
                  f'核验 {summary["images"]} 张原图，提示 {len(summary["warnings"])} 条。')
            page = folder / "index.html"
            print(page)
            if not args.no_open:
                webbrowser.open(page.as_uri())
        return 0
    except KeyboardInterrupt:
        print("已停止，已落盘的样本可用 replay 检查。")
        return 130
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, ImportError) as exc:
        if getattr(exc, "winerror", None) == 10048:
            logging.error("MetaCar 端口被占用，请确认没有其他任务正在监听 5061 或 5063。")
        logging.error("功能区任务未完成，%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
