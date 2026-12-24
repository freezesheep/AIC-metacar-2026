"""只读回放 19:44:11 停车区照片。保留原时间间隔，停车图使用上一轮采样时的状态。"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / '代码' / '停车区违规检测'
sys.path.insert(0, str(TASK))
from patrol import decode
from perception.hazards import HazardTracker
from navigation import settings as cfg
from detection.tracking import Tracker
from navigation.feedback import Feedback


def replay():
    folder = TASK / "runs" / "20261223_194411_439493"
    regions = json.loads((folder/"static.json").read_text(encoding="utf8"))["vla_extension"]["regions"]
    tracker = Tracker(regions)
    nav = Feedback(regions, [])
    hazards = HazardTracker()
    rows = []
    last = -math.inf
    for file in sorted((folder / "samples").glob("*.json")):
        sample = json.loads(file.read_text(encoding="utf8"))
        t = sample["scene_status"]["used_time"]
        images = {im["id"]: decode(folder, im["file"]) for im in sample["images"] if im["file"]}
        saved = nav.stationary
        tracker.observe(sample, images, positions=nav.positions)
        nav.publish(sample)
        if t-last < cfg.HAZARD_INTERVAL_S:
            continue
        last = t
        hits = hazards.observe(sample, images, saved)
        rows.append(dict(index=int(file.stem), t=t, stationary=saved, items=[asdict(h) for h in hits]))
    return rows


if __name__ == "__main__":
    suffix = "before" if "--before" in sys.argv else "after"
    target = HERE / f"tracks_{suffix}.json"
    if suffix == "before" and target.exists():
        raise FileExistsError("不能覆盖改动前的基准")
    result = replay()
    target.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    print(target, len(result))

