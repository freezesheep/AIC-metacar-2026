"""以原 8 + 12 组静态占用布局验证新巡航参数，仅将结果写入当前复测目录。
默认直接运行项目现有代码。--isolate 旧版源码目录 可在内存中仅代入新巡航速度做分项对照。
"""
import argparse
import json
from pathlib import Path
import runpy
import statistics
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "停车区离线复测_144816"
sys.path.insert(0, str(PREV))
sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--isolate", type=Path)
args = parser.parse_args() if __name__=="__main__" else parser.parse_args([])
if args.isolate:
    sys.path[:0]=[str(args.isolate), str(args.isolate/"tests")]
    import patrol
    import test_survey_drive
    from navigation import settings as previous_settings
    values=runpy.run_path(str(HERE.parents[1]/"代码"/"停车区违规检测"/"navigation"/"settings.py"))
    for key in ("CLEAR_MPS","SHIFT_MPS","BEND_MPS","NEAR_MPS","READ_MPS"):
        setattr(previous_settings,key,values[key])
import closed_loop as sim
if args.isolate:
    # closed_loop 导入时将工作区路径放到最前面，恢复旧版路径以供延迟加载的控制器使用。
    sys.path[:0]=[str(args.isolate), str(args.isolate/"tests")]
from navigation import settings as cfg


def old(name):
    return json.loads((PREV/(name+"_results.json")).read_text(encoding="utf8"))


def cases():
    yield from sim.CASES
    for case in old("plan")["cases"]:
        if case["name"].startswith("随机"):
            yield case["name"], list(map(tuple,case["cars"])), list(map(tuple,case["cones"]))


def run(case):
    start = sim.begin_loop
    drive = None

    def remember(*a, **kw):
        nonlocal drive
        drive, patrol = start(*a, **kw)
        return drive, patrol

    with patch.object(sim,"begin_loop",remember):
        result = sim.run(*case)
    result.update(traffic=drive.feedback.traffic.events, max_mps=round(float(drive.peak_speed),3),
                  peak_cross_m=round(float(drive.peak_cross),3))
    return result


def summarize(rows):
    return dict(tests=len(rows), completed=sum(r["completed"] for r in rows),
                parked_clear=sum(r["park_clear"] for r in rows),
                safe_gap=sum(r["margin_ok"] for r in rows), min_gap_m=min(r["min_gap"] for r in rows),
                six_seen=sum(r["sighted_cars"]==6 for r in rows), peak_accel=max(r["max_abs_accel"] for r in rows),
                mean_s=round(statistics.mean(r["at_s"] for r in rows),3),
                mean_length_m=round(statistics.mean(r["travel_m"] for r in rows),3),
                confirmed_cones=sum(r["confirmed_cones"] for r in rows),
                total_cones=sum(len(r["cones"]) for r in rows),
                frames=sum(r["frames"] for r in rows), slow_frames=sum(r["frames_over_budget"] for r in rows),
                detours=sum(r["detours"] for r in rows), peak_ms=max(r["peak_ms"] for r in rows))


def main():
    original = old("closed")+old("random")
    outputs = []
    for before,case in zip(original,cases(),strict=True):
        row = run(case)
        for key in ("case","vehicle_xy","cones","radius_m","cone_sensor"):
            assert before[key] == json.loads(json.dumps(row[key])), (row["case"],key)
        row["previous"] = {k:before[k] for k in ["at_s","min_gap","max_abs_accel","completed","travel_m"]}
        outputs.append(row)
        print(row["case"], row["completed"], row["sighted_cars"], row["confirmed_cones"],
              row["min_gap"], row["max_mps"], row["max_abs_accel"], row["at_s"], flush=True)
    summary = summarize(outputs)
    summary.update(peak_mps=max(r["max_mps"] for r in outputs),
                   peak_cross_m=max(r["peak_cross_m"] for r in outputs))
    report = dict(reference=PREV.name, hz=sim.HZ, delay_frames=2, assumptions="停车车辆按视距和遮挡提供坐标，锥桶为坐标或合成相机。沿用闭环脚本的执行器与转向模型。无动态银车或 OCR。",
                  settings={k:getattr(cfg,k) for k in ("CLEAR_MPS","SHIFT_MPS","BEND_MPS","NEAR_MPS","READ_MPS")},
                  before=summarize(original), after=summary, cases=outputs)
    report["isolated_source"]=str(args.isolate) if args.isolate else None
    output=HERE/("speed_only.json" if args.isolate else "static_results.json")
    output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
    print(report["settings"], report["before"], report["after"])


if __name__=="__main__":
    main()
