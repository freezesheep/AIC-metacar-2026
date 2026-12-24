"""停车区违规检测。仅 run 执行巡检并提交本轮识别结果。"""
from __future__ import annotations

import argparse
from datetime import datetime
import logging
import math
from pathlib import Path
import sys
import webbrowser

import config

log = logging.getLogger("parking")


def seconds(value: str) -> float:
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("时间必须是有限正数，单位为仿真秒")
    return n


def cli(argv=None):
    parser = argparse.ArgumentParser(description="停车区违规检测 · 采样、自主巡检与离线建图")
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="正式运行，巡检后自动提交本轮违规编号一次")
    run.add_argument("--output", type=Path, default=config.RUNS, help="正式运行记录根目录")
    probe = modes.add_parser("probe", help="静止探测 MetaCar 公开输入，统计障碍物、车位、相机等字段")
    probe.add_argument("--duration", type=seconds, default=config.DURATION_S, help="探测时长，默认 5 仿真秒")
    probe.add_argument("--output", type=Path, default=config.PROBES, help="探测记录根目录")
    probe.add_argument("--exit-after-probe", action="store_true", help="完成探测后断开，默认继续驻车")
    cap = modes.add_parser("capture", help="连接元动力并保持静止，只记录公开输入")
    cap.add_argument("--duration", type=seconds, default=config.DURATION_S, help="采集时长，默认 5 秒")
    cap.add_argument("--interval", type=seconds, default=config.INTERVAL_S, help="采样间隔，默认 0.5 秒")
    cap.add_argument("--output", type=Path, default=config.CAPTURES, help="采集根目录")
    cap.add_argument("--exit-after-capture", action="store_true", help="采完后主动断开，默认继续驻车")
    survey = modes.add_parser("survey", help="训练端低速直行 3.5 m，动态采集后驻车")
    survey.add_argument("--output", type=Path, default=config.SURVEYS, help="动态采集根目录")
    patrol = modes.add_parser("patrol", help="训练端按场地和障碍自动选路巡检并驻车，不提交")
    patrol.add_argument("--output", type=Path, default=config.RUNS, help="巡检记录根目录")
    plan = modes.add_parser("plan", help="用已有采样试算巡检路线并生成车辆小地图，不连接平台")
    plan.add_argument("--input", type=Path, help="指定记录目录，默认最近一次动态采样")
    plan.add_argument("--no-open", action="store_true", help="不打开浏览器")
    detect = modes.add_parser("detect", help="离线从巡检原图定位车辆、识别编号和区域")
    detect.add_argument("--input", type=Path, help="指定采样目录，默认最近一轮巡检")
    detect.add_argument("--no-open", action="store_true", help="只生成结果页面和数据文件")
    replay = modes.add_parser("replay", help="离线校验原图，重建回放页和俯视图")
    source = replay.add_mutually_exclusive_group()
    source.add_argument("--survey", action="store_true", help="默认回放最近一轮动态采集")
    source.add_argument("--patrol", action="store_true", help="默认回放最近一轮自主巡检")
    replay.add_argument("--input", type=Path, help="单次采样目录，默认最新一轮")
    replay.add_argument("--no-open", action="store_true", help="只生成文件，不打开浏览器")
    return parser.parse_args(argv)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = cli(argv)
    try:
        if args.mode == "detect":
            from detect import detect
            from replay import latest_recording

            folder = (args.input or latest_recording(config.RUNS)).resolve()
            print(f"离线识别 · {folder}", flush=True)
            result = detect(folder)
            stats = result["stats"]
            print(f"校验 {stats['images']} 张，去重后 {stats['unique_images']} 张，"
              f"定位 {len(result['markers'])} 辆，复核通过 {sum(bool(m['report_id']) for m in result['markers'])} 个编号")
            for m in result["markers"]:
                raw = m["sticker"] or m["candidate"]
                label = m["report_id"] or (raw+"?" if raw else "未知")
                print(m["mark"], m["center"], m["zone"], label, m["id_reason"],
                      "、".join(m["reasons"]) or "正常")
            print("视觉车位", len(result["slots"]), "离线拟报", result["answer"], "（不会发送）")
            for warning in result["map_warnings"]:
                print(warning)
            page = folder / "detect.html"
            print(page)
            if not args.no_open:
                webbrowser.open(page.as_uri())
            return 0
        if args.mode == "plan":
            from patrol import offline_plan
            from replay import latest_recording

            folder = (args.input or latest_recording(config.SURVEYS)).resolve()
            result = offline_plan(folder)
            print(f"巡检路线共 {result['route_m']} m，使用 {result['distinct_frames']} 组不同画面")
            for m in result["markers"]:
                kind = "远景提示" if m["coarse"] else "近景目标"
                print(m["mark"], kind, m["center"], m["zone"], m["sticker"] or "编号待确认")
            for notice in result["map_warnings"]:
                print(notice)
            print(folder / "index.html")
            if not args.no_open:
                webbrowser.open((folder / "index.html").as_uri())
            return 0
        if args.mode == "replay":
            from replay import build_report, latest_recording

            root = config.RUNS if args.patrol else config.SURVEYS if args.survey else config.CAPTURES
            folder = (args.input or latest_recording(root)).resolve()
            result = build_report(folder)
            page = folder / "index.html"
            print(f"已核验 {result['samples']} 组，{result['images']} 张原图，{result['regions']} 个区域")
            print(f"提示 {len(result['warnings'])} 条，详见 summary.json")
            print(page)
            if not args.no_open:
                webbrowser.open(page.as_uri())
            return 0

        from metacar import SceneAPI
        from capture import record

        config.LOGS.mkdir(exist_ok=True, parents=True)
        path = config.LOGS / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s  %(message)s",
            handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        )
        output = args.output.resolve()
        output.mkdir(exist_ok=True, parents=True)
        if args.mode == "run":
            from controller import RunReader, run_task

            reader = RunReader()
            reader.warmup()
            api = SceneAPI()
            log.info("正式模式 · 等待停车区违规检测任务。自主巡检，自动提交一次。")
            api.connect()
            run_task(api, output, reader)
            return 0
        if args.mode == "probe":
            from probe import run_probe

            api = SceneAPI()
            log.info("等待元动力训练端连接。静止探测 %.2f 仿真秒，零油门，不提交答案。", args.duration)
            log.info("探测目录 %s", output)
            api.connect()
            run_probe(api, output=output, duration=args.duration, exit_after=args.exit_after_probe)
            return 0
        if args.mode in ("survey", "patrol"):
            from survey import run_survey

            api = SceneAPI()
            loop = args.mode == "patrol"
            if loop:
                log.info("停车区违规检测 · 等待训练端连接，自主巡检后驻车，不提交答案。")
            else:
                log.info("停车区违规检测 · 等待训练端连接，动态采集，不提交答案。")
                log.info("单次直行 %.2f m，目标 %.2f m/s，每 %.2f m 采样，结束后维持驻车。",
                         config.SURVEY_DISTANCE_M, config.SURVEY_SPEED_MPS, config.SURVEY_SPACING_M)
            api.connect()
            run_survey(api, output, loop=loop)
            return 0
        api = SceneAPI()
        log.info("停车区违规检测 · 等待元动力训练端连接。仅静止采集，不提交答案。")
        log.info("采集 %.2f 仿真秒，每 %.2f 秒一组，目录 %s", args.duration, args.interval, output)
        if not args.exit_after_capture:
            log.info("采完后继续驻车，见到回放路径后可在元动力结束本轮。")
        api.connect()
        record(api, output=output, duration=args.duration, interval=args.interval,
               exit_after=args.exit_after_capture)
        return 0
    except KeyboardInterrupt:
        print("已停止。探测记录请查看输出目录。" if args.mode == "probe" else "已停止。已保存的采样可用 replay 检查。")
        return 130
    except ImportError as exc:
        print(f"请检查 AiC 解释器和 requirements.txt。{exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        if getattr(exc, "winerror", None) == 10048:
            log.error("训练端口被占用。请确认没有第二个 MetaCar 程序同时运行。")
        log.error("操作失败  %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

