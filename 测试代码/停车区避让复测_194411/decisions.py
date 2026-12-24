"""冻结原运行位姿与最终路线，复核每段首次改线时刻。改线以后的真实姿态无法由旧图推断。"""
from dynamic_cases import HERE, RUN, SITES, ROUTE, REGIONS, LoopDrive, Feedback, Hazard
from dynamic_cases import json, np, synthetic_scene, sample, pose, GearMode

def replay(site, hits):
    begin, contact, _ = SITES[site]
    _, msg, frames = synthetic_scene()
    drive = LoopDrive(msg, ROUTE.copy())
    nav = Feedback(REGIONS, [])
    drive.enable_feedback(nav, msg)
    tr = nav.traffic
    tr.tracker.observe = lambda *args: tr.tracker.snapshot
    details = []
    last = None
    for frame in hits:
        t = frame["t"]
        if not begin-.5 <= t < contact:
            continue
        row = sample(t)
        msg.scene_status.used_time = t
        x,y,yaw = pose(row)
        msg.pose_gnss.pos_x, msg.pose_gnss.pos_y, msg.pose_gnss.ori_z = x,y,float(row["yaw_deg"])
        msg.main_vehicle.gear = GearMode.DRIVE
        msg.main_vehicle.speed = float(row["speed_mps"])
        tr.tracker.snapshot = tuple(Hazard(**h) for h in frame["items"])
        tr.observe(msg, {}, None, frame["stationary"])
        st = float(row["progress_m"])
        last = t
        initial = nav.points
        target = nav.speed(st, 120.-t)
        command = tr.protect(nav, st, 120.-t, target)
        details.append([round(t,3), round(st,2), round(command,2),
                        [h.track_id for h in tr.items if h.moving]])
        if nav.points is not initial:
            break
    return dict(site=site,first_change_s=round(last,3) if nav.points is not initial else None,
                events=tr.events, details=details)

if __name__=='__main__':
    hits = json.loads((HERE/'tracks_after.json').read_text(encoding='utf8'))
    report = [replay(site, hits) for site in SITES]
    for r in report:
        print(r["site"], r["first_change_s"], r["events"][:5])
    (HERE/'decisions.json').write_text(json.dumps(report, indent=1, ensure_ascii=False,
        default=lambda value: value.item()), encoding='utf8')
