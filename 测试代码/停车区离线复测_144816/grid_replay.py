"""全轮四相机按原采样时刻检查橙锥与黄网格共存。单帧候选与跨帧确认分开统计。"""
from plan_cases import HERE, RUN, read
from patrol import decode
from perception.hazards import HazardTracker
from navigation import settings as cfg
import json,math

def check():
    tracker = HazardTracker()
    events = []
    last = -math.inf
    for file in sorted((RUN/"samples").glob("*.json")):
        sample = json.loads(file.read_text(encoding="utf8"))
        t = sample['scene_status']['used_time']
        if t-last < cfg.HAZARD_INTERVAL_S:
            continue
        last = t
        images={im["id"]:decode(RUN,im["file"]) for im in sample["images"] if im["file"]}
        for h in tracker.observe(sample,images):
            if h.kind=='barrier' and h.seen_s==t:
                event=(int(file.stem),round(t,2),h.track_id,h.confirmed,round(h.x,2),round(h.y,2))
                events.append(event)
                print(event,flush=True)
    (HERE/'grid_results.json').write_text(json.dumps(events,ensure_ascii=False,indent=1),encoding="utf8")
if __name__=="__main__":
    check()
