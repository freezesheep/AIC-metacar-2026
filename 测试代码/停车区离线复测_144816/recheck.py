"""从保存的原图、相机参数和定位重新定位及读号。禁止调用报告写入与上报入口。"""
import sys, json
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "代码" / "停车区违规检测"
sys.path.insert(0, str(TASK))
from detect import Scan, analyze
from replay import read_samples, require_project, digest
from perception.sticker import Reader

def replay(name):
    folder = TASK/"runs"/name
    meta = require_project(folder)
    s = Scan(meta["vla_extension"]["regions"])
    start = perf_counter()
    samples = list(read_samples(folder, on_image=s.observe))
    result = analyze(folder, s.regions, s.snapshot(samples), Reader())
    # 计算完毕再读取旧答案，仅用于事后对照。
    previous = json.loads((folder/"submission.json").read_text(encoding="utf8"))
    fields = ("mark","center","report_id","id_reason","status","reasons")
    return dict(run=name, scene=meta["scene"], raw_sha256=digest(meta, samples),
                replay_s=round(perf_counter()-start,2), photos=s.images, saved_sent=previous.get("ids"),
                answer=result["answer"], exclusion=result.get("exclusion"), fallback=result.get("fallback"),
                located=len(result["markers"]), confirmed=result["stats"]["confirmed"],
                violations=result["stats"]["violation_count"],
                cars=[{k:c.get(k) for k in fields} for c in result["markers"]])

if __name__ == "__main__":
    reports = []
    for name in ["20261222_144816_716331", "20261220_190801_973128"]:
        record = replay(name)
        reports.append(record)
        print(record,flush=True)
    (HERE/"recheck_results.json").write_text(json.dumps(reports, ensure_ascii=False,indent=2),encoding="utf8")

