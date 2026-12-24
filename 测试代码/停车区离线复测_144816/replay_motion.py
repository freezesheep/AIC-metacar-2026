"""按采样顺序生成已确认的停车位置，再检查动态感知。检测结果只用于事后对照。"""
import json
import math
from collections import defaultdict
from plan_cases import HERE, RUN, read, cfg
from patrol import decode
from detection.tracking import Tracker
from navigation.feedback import Feedback
from perception.hazards import HazardTracker


def replay():
    map_name = HERE / "map_history.json"
    saved = json.loads(map_name.read_text(encoding="utf8")) if map_name.exists() else {}
    tracker = Tracker(read("static.json")["vla_extension"]["regions"])
    nav = Feedback(read("static.json")["vla_extension"]["regions"], [])
    hazards = HazardTracker()
    active, observations = [], []
    last = -math.inf
    for file in sorted((RUN/"samples").glob("*.json")):
        row = json.loads(file.read_text(encoding="utf8"))
        t = row["scene_status"]["used_time"]
        images = {im["id"]:decode(RUN, im["file"]) for im in row["images"] if im["file"]}
        if file.name not in saved:
            saved[file.name] = nav.stationary
            tracker.observe(row,images,positions=nav.positions)
            nav.publish(row)
        if t-last < cfg.HAZARD_INTERVAL_S:
            continue
        last = t
        hits = hazards.observe(row,images,saved[file.name])
        observations.append((file.stem,t,hits))
    map_name.write_text(json.dumps(saved,ensure_ascii=False),encoding="utf8")
    cars = [m["center"] for m in read("detect.json")["markers"]]
    grouped = defaultdict(list)
    for i,t,hits in observations:
        for h in hits:
            if (not h.moving and h.kind!="barrier") or h.seen_s!=t:
                continue
            d,j = min((math.dist((h.x,h.y),c),j) for j,c in enumerate(cars))
            active.append(dict(i=i,t=t,kind=h.kind,track=h.track_id,moving=h.moving,
                       speed=round(math.hypot(h.vx,h.vy),2),confirmed=h.confirmed,
                       distance=round(d,2),nearest=j+1,x=round(h.x,2),y=round(h.y,2)))
            grouped[(h.kind,h.track_id)].append(active[-1])
    brief=[]
    for (kind,track),items in sorted(grouped.items()):
        near = [item for item in items if item['distance']<2. and item['speed']>.2]
        brief.append(dict(kind=kind,track=track,first=items[0]['t'],last=items[-1]['t'],fresh=len(items),
                          moving_near=len(near),nearest=sorted({q['nearest'] for q in near})))
        print(brief[-1],flush=True)
    (HERE/"motion_results.json").write_text(json.dumps(dict(groups=len(saved),checks=len(observations),
                       brief=brief,active=active),ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":
    replay()
