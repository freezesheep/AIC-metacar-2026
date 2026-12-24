"""三场景避障回归。从任务目录执行 python -B -m tests.test_zone_traffic_field。

离线复核原实跑视角，需要 SOURCES 中指定的历史采集。
"""
from __future__ import annotations

import csv
import math
import unittest
from statistics import median
from types import SimpleNamespace

from metacar import GearMode, VehicleControl

from .test_zone_field import Sim, replay
from zone_approach import local_xy
from zone_data import ROOT, read_json, write_json
from zone_detour import DetourUnavailable, RADIUS, detour
from zone_drive import PatrolDrive, position
from zone_fixed import _distant_copy
from zone_inventory import Inventory
from zone_projection import View
from zone_route import RouteTracker
from zone_sensing import PatrolVision
from zone_traffic import Traffic

IMPACT = "20261219_133053_162217"
WATER = "20261219_140301_117955"
ENTRY = "20261219_145906_961669"
GHOST = "20261219_152924_856184"
BLOCKED = ROOT/"submissions"/"20261224_124634_888555"
COMPLETE = ("20261219_141639_499731", "20261219_144725_162847", "20261219_155650_365467")
SOURCES = ["20261219_122528_733710", "20261219_123926_679156",
           "20261219_124122_317358", "20261219_125614_211455", "20261219_131321_820656",
           IMPACT, WATER, *COMPLETE, ENTRY, GHOST]


def lane_gaps(pose, lanes, car):
    """仅事后评估。两条纵向通道按任意时刻均有同宽银车通过，计入主车转弯外伸。"""
    x, _, yaw = pose
    a = math.radians(yaw)
    reach = (car.length*abs(math.cos(a)) + car.width*abs(math.sin(a)) + car.width)/2
    return x-lanes[0]-reach, lanes[1]-x-reach


class Field:
    """沿原位姿评估决策时间，同时用当时已可见的信息重新规划。"""

    def __init__(self, source):
        plan = read_json(source/"route.json")
        self.original = RouteTracker(plan["points"])
        self.source = source
        self.blocker = plan["blocker"] if source.name in (WATER, GHOST) else None
        self.recheck = None
        extension = read_json(source/"survey/static.json")["vla_extension"]
        region_id = read_json(source/"rules.json")["region_id"]
        self.region, = [a for a in extension["regions"] if a["id"] == region_id]
        self.buildings = extension["buildings"]
        self.planning = None
        self.traffic = Traffic()
        self.rows = []
        self.groups = 0
        self.failure_time = None
        self.lanes = None
        self.original_gaps = None
        if source.name == IMPACT:
            # 本次追尾的独立检验基准。取两段直行时的横坐标中位数，不传入控制器。
            tracks = {o["id"]: o["points"] for o in read_json(source/"tracks.json")["tracks"]}
            self.lanes = [median(p["xy"][0] for p in points)
                          for points in (tracks["S14"][-7:], tracks["S05"][:16])]

    def __call__(self, msg, views, targets, detail, *, retake_points=None):
        self.groups += 1
        t = msg.scene_status.used_time
        if detail["failed"] or self.failure_time is not None:
            if self.failure_time is None:
                self.failure_time = t
                if self.blocker:
                    self.recheck = self.check_stop(msg, views, targets, detail, retake_points)
            return
        if self.planning is None:
            self.planning = PatrolDrive(self.region, self.buildings, msg)
            self.planning.traffic = self.traffic
        if self.lanes:
            self.original_gaps = lane_gaps(position(msg), self.lanes, msg.main_vehicle)
        drive = self.planning
        drive.pose, drive.last = position(msg), t
        drive.vision.update(t, views, msg.pose_gnss.model_dump(mode="json"))
        drive._plan(msg, views, targets)
        drive._avoid_fixed(msg.main_vehicle, targets)
        drive.track = drive.planner.track(drive.pose, msg.main_vehicle.speed, 0.)
        # 原录像的主车继续按旧控制行驶，不能用原位姿评价改线后的横偏或停车距离。
        guard = PatrolDrive(self.region, self.buildings, msg)
        guard.planner = self.original
        guard.planner.progress_m = detail["progress_m"]
        guard.track.update(detail)
        guard.traffic, guard.vision = self.traffic, drive.vision
        guard._speed(msg, views, targets, retake_points)
        if guard.failed:
            raise AssertionError((t, guard.reason, guard.blocker))
        self.rows.append(dict(t=t, fixed=drive.vision.fixed, moving=drive.vision.moving,
                              targets=targets, points=drive.points, retake_points=retake_points))

    def check_stop(self, msg, views, targets, detail, retake_points):
        """原误停帧不能随保护后的样本跳过。按实跑路线复核，并回注旧车心验证制动。"""
        t = msg.scene_status.used_time
        vision = self.planning.vision
        vision.update(t, views, msg.pose_gnss.model_dump(mode="json"))
        drive = PatrolDrive(self.region, self.buildings, msg)
        drive.vision, drive.traffic = vision, self.traffic
        drive.planner = RouteTracker(self.original.points, detail["progress_m"])
        drive.track = drive.planner.track(position(msg), msg.main_vehicle.speed, 0.)
        drive._speed(msg, views, targets, retake_points)
        if drive.failed or drive.target <= 0 or t != self.blocker["time_s"]:
            raise AssertionError((t, drive.reason, drive.blocker))
        target_mps = drive.target
        drive._speed(msg, views, [(self.blocker["xy"], None)])
        if not drive.failed or drive.blocker != self.blocker:
            raise AssertionError((drive.blocker, self.blocker))
        with (self.source/"survey/controls.csv").open(encoding="utf-8-sig") as fp:
            history = [r for r in csv.DictReader(fp) if float(r["t_s"]) < t]
        row = dict(t=t, fixed=vision.fixed, moving=vision.moving,
                   targets=targets, points=self.original.points, retake_points=retake_points)
        return dict(time_s=t, target_mps=target_mps, restored_blocker=drive.blocker,
                    continuations=[simulate(self, gain, lag, start=(msg, row, history, detail))
                                   for gain, lag in ((240, 1), (310, 2))])


class Playback(PatrolVision):
    """复用世界坐标观测。视角已改变，不复用原视角的截断框及旧像素。"""

    def __init__(self, rows):
        super().__init__()
        self.rows, self.index = rows, 0

    def sample(self, t):
        while self.index+1 < len(self.rows) and self.rows[self.index+1]["t"] <= t:
            self.index += 1
        return self.rows[self.index]

    def update(self, t, views, pose):
        row = self.sample(t)
        self.fresh_s = self.changed_s = t
        self.fixed = row["fixed"]
        age = t-row["t"]
        self.moving = row["moving"] if age < .35 else []
        # 仅仿真端生成续行数据。保护前最后一组有速度的银车继续匀速直行，
        # 最长 2.6 秒，之后假设没有新来车。这些位置不作为录制证据。
        if self.index == len(self.rows)-1 and age <= 2.6:
            self.moving = [dict(o, xy=[x+v*age for x, v in zip(o["xy"], o["velocity"])], time_s=t,
                                predicted=age > 0)
                           for o in row["moving"] if o["velocity"]]


def simulate(field, gain, delay, start=None, *, crossing_only=False):
    plan = field.planning
    sim = Sim(start=plan.origin, t=plan.start, gain=gain, delay=delay)
    control = PatrolDrive(field.region, field.buildings, sim.state())
    if start:
        # 从原制动位置、实测速度和最近的控制队列续行，避免只验证恰好错峰的情况。
        msg, row, history, detail = start
        sim = Sim(start=position(msg), t=row["t"], gain=gain, delay=delay)
        sim.v, sim.gear = msg.main_vehicle.speed, GearMode.DRIVE.value
        sim.queue = [VehicleControl(gear=GearMode.DRIVE, throttle=float(r["throttle_cmd"]),
                                    brake=float(r["brake_cmd"]), steering=float(r["steering_cmd"]))
                     for r in history[-delay:]]
        control = PatrolDrive(field.region, field.buildings, sim.state())
        control.ready = control.throttle.launch = plan.start
        control.throttle.last = control.previous_speed = sim.v
        control.throttle.pedal = sim.queue[-1].throttle
        control.track["progress_m"] = detail["progress_m"]
        control.traffic.entered_turn = True
        playback = Playback([row])
    else:
        playback = Playback(field.rows)
    control.vision = playback
    control.first_straight = False
    old_plan = None
    min_margin, min_silver = math.inf, math.inf
    min_gaps = [math.inf, math.inf]
    stopped_s, brake = 0., 0.
    entry_stop = None
    crossing_stops = 0
    for _ in range(1700):
        msg = sim.state()
        car = msg.main_vehicle
        car.length, car.width, car.brake = 4.814, 2.18, brake
        row = playback.sample(sim.t)
        # 只应用仿真当前时刻以前产生的规划，并遵守巡检中的连续性检查。
        if row["points"] is not old_plan:
            old_plan = row["points"]
            route = RouteTracker(old_plan)
            station = control.track["progress_m"]
            if control.planner is None or all(math.dist(control.planner.point_at(station+d),
                                                        route.point_at(station+d)) <= .2 for d in (0, 2, 4)):
                route.progress_m = station
                control.planner, control.points = route, old_plan
        cmd = control.update(msg, sim.frames, row["targets"], retake_points=row.get("retake_points"))
        # 独立于控制器，按历史车道中心与车身半长、半宽检查有无停在内圈。
        if control.traffic.entry and 7. < sim.x < 17. and sim.v <= .1:
            crossing_stops += 1
        if control.traffic.waiting and not control.reason:
            if cmd.gear != GearMode.DRIVE or cmd.throttle or not cmd.brake:
                raise AssertionError("让行时踏板或挡位异常")
            if sim.v <= .1:
                stopped_s += 1/15
                if entry_stop is None and control.traffic.watch == "入口内侧通道":
                    entry_stop = [round(sim.t, 3), round(sim.x, 3), round(sim.y, 3)]
        # 入场必须先穿过近侧通道。直行 26 m 已经通过，此后覆盖两个掉头、回程和驻车。
        if field.lanes and control.track["progress_m"] >= 26.:
            gaps = lane_gaps(position(msg), field.lanes, car)
            min_gaps = [min(a, b) for a, b in zip(min_gaps, gaps)]
        for obj in playback.fixed:
            x, y = local_xy(*obj["xy"], position(msg))
            gap = math.hypot(max(0., abs(x)-car.length/2), max(0., abs(y)-car.width/2))
            min_margin = min(min_margin, gap-RADIUS[obj["kind"]])
        for obj in playback.moving:
            min_silver = min(min_silver, math.dist((sim.x, sim.y), obj["xy"]))
        if control.done or (crossing_only and control.track["progress_m"] >= 26.):
            break
        if start and field.source.name == WATER and control.track["progress_m"] >= 53.:
            break
        brake = sim.queue[0].brake
        sim.advance(cmd)
    return dict(gain=gain, delay_frames=delay, events=control.traffic.events,
                stopped_s=round(stopped_s, 2), entry_stop=entry_stop, crossing_stops=crossing_stops,
                lane_gaps_m=[round(g, 3) for g in min_gaps] if all(map(math.isfinite, min_gaps)) else None,
                end_s=round(sim.t, 2), peak_mps=round(sim.peak, 3),
                progress_m=round(control.track["progress_m"], 3),
                fixed_margin_m=round(min_margin, 3) if math.isfinite(min_margin) else None,
                silver_center_m=round(min_silver, 3) if math.isfinite(min_silver) else None,
                detours=len(control.detours), retakes=len(control.retakes), reason=control.reason, blocker=control.blocker,
                parked=control.done and not control.failed and sim.gear == GearMode.PARKING.value)


def crossing_scenarios(field):
    """碰撞前原图只到银车尚未通过。另用模拟的横穿观测检验恢复，结果止于穿出入口。"""
    row = field.rows[-1]
    base = len(field.rows)
    runs = []
    for speed in (4., 6., 8.):
        try:
            # 从碰撞前最后一次观测附近继续，速度分别取慢、正常、快。仅注入测试数据。
            for i in range(1, 42):
                t = row["t"]+.1*i
                obj = dict(id="模拟横穿", xy=[11.9, .6-.1*i*speed], velocity=[0., -speed],
                           state="moving", predicted=False)
                field.rows.append(dict(row, moving=[obj], t=t))
            for gain, delay in ((240, 1), (310, 2)):
                result = simulate(field, gain, delay, crossing_only=True)
                runs.append(dict(result, simulated_silver_mps=speed))
        finally:
            del field.rows[base:]
    return runs


def verify(source) -> dict:
    field = Field(source)
    _, inventory = replay(source, field)
    runs = [simulate(field, gain, delay) for gain, delay in ((240, 1), (310, 2))]
    return dict(source=source.name, scene=read_json(source/"static.json")["scene"],
                groups=field.groups, used_groups=len(field.rows), fixed=field.rows[-1]["fixed"],
                shared=field.planning.shared, route_length_m=round(field.planning.planner.length_m, 2),
                lane_x_m=field.lanes, before_impact_gaps_m=field.original_gaps,
                stop_check=field.recheck,
                original_failure_s=field.failure_time, observed=field.traffic.events,
                candidates=len(inventory.results()), simulations=runs,
                simulated_crossings=crossing_scenarios(field) if source.name == ENTRY else [])


@unittest.skipUnless((BLOCKED/"survey/samples/00000.json").is_file(), "需要场景三绕行误停记录")
class DetourRecordingTests(unittest.TestCase):
    def test_stale_silver_and_far_cone_at_first_stop(self):
        plan = read_json(BLOCKED/"route.json")
        result = read_json(BLOCKED/"patrol.json")
        with (BLOCKED/"survey/controls.csv").open(encoding="utf-8-sig") as fp:
            stop = next(r for r in csv.DictReader(fp) if r["failed"] == "True")
        fixed = {o["id"]: o for o in plan["fixed"]}
        anchor, other = fixed["F02"], fixed["F04"]
        # 原控制帧保留定位汇总，测距视线仅用同时段实际保存的相机样本复核。
        votes = []
        for row in read_json(BLOCKED/"obstacle_views.json")["observations"]:
            if (row["kind"] != other["kind"] or not row["foot_xy"] or row["camera_id"] not in other["cameras"]
                    or not other["first_s"] <= row["time_s"] <= other["last_s"]):
                continue
            index = (BLOCKED/row["file"]).stem.split("_")[0]
            sample = read_json(BLOCKED/f"survey/samples/{index}.json")
            camera = next(s for s in sample["sensor"]["ego_rgb_cams"] if s["id"] == row["camera_id"])
            origin = View(camera, sample["pose_gnss"]).origin[:2]
            votes.append(dict(xy=row["foot_xy"], camera_xy=origin.tolist()))
        self.assertGreaterEqual(len(votes), 3)
        self.assertTrue(_distant_copy(anchor, other, votes))

        old = next(r["observations"] for r in result["parking_excluded"] if r["track_id"] == 5)
        inv = Inventory(result["regions"], result["rules"], None)
        inv.tracks = [old]
        car = SimpleNamespace(**read_json(BLOCKED/"survey/samples/00000.json")["main_vehicle"])

        def plan_at(t, obstacles):
            inv.scan(dict(scene_status=dict(used_time=t), sensor=dict(ego_rgb_cams=[])), [])
            return detour(plan["points"], float(stop["progress_m"]), obstacles, result["regions"][0],
                          [], car, [xy for xy, _ in inv.targets], horizon_m=30.)

        with self.assertRaises(DetourUnavailable):
            plan_at(old[-1]["time_s"], plan["fixed"])
        self.assertIsNot(plan_at(float(stop["t_s"]), plan["fixed"]), plan["points"])
        self.assertFalse(inv.targets)
        self.assertIs(plan_at(float(stop["t_s"]), [r for r in plan["fixed"] if r != other]), plan["points"])


@unittest.skipUnless(all((ROOT/"submissions"/s/"survey/samples").is_dir() for s in SOURCES),
                     "需要本地三个场景的十二份记录")
class TrafficFieldTests(unittest.TestCase):
    def test_original_images_and_simulated_resumption(self):
        for source in SOURCES:
            with self.subTest(source=source):
                data = verify(ROOT/"submissions"/source)
                self.check(data)

    def check(self, data):
        third = data["source"] in SOURCES[2:]
        self.assertEqual(data["shared"], third)
        if third:
            first = next(e for e in data["observed"] if e["action"] == "让行")
            self.assertEqual(first["target"], "入口内侧通道")
            self.assertGreater(first["xy"][0], 17.)
            if data["original_failure_s"] is not None:
                self.assertLess(first["time_s"], data["original_failure_s"]-3.)
            if data["source"] == ENTRY:
                for run in data["simulations"]:
                    self.assertIn("让行超时", run["reason"])
                    self.assertGreater(run["entry_stop"][1], 17.)
                    self.assertEqual(run["crossing_stops"], 0)
                self.assertEqual(len(data["simulated_crossings"]), 6)
                for run in data["simulated_crossings"]:
                    self.assertIsNone(run["reason"], run)
                    self.assertGreaterEqual(run["progress_m"], 26.)
                    self.assertEqual(run["crossing_stops"], 0)
                    self.assertGreater(run["fixed_margin_m"], 0.)
                    self.assertGreater(run["silver_center_m"], 5.5)
                    self.assertEqual([e["action"] for e in run["events"] if e["action"] != "减速观察"],
                                     ["让行", "恢复"])
                return
            if data["source"] == GHOST:
                self.assertEqual(data["candidates"], 6)
                check = data["stop_check"]
                self.assertGreater(check["target_mps"], 0.)
                self.assertEqual(check["restored_blocker"]["source"], "多帧定位")
                for result in check["continuations"]:
                    self.assertTrue(result["parked"], result)
                    self.assertGreater(result["progress_m"], 95.)
                    self.assertLess(result["end_s"], 113.)
                    self.assertGreater(result["fixed_margin_m"], 0.)
            elif data["source"] in COMPLETE:
                self.assertGreaterEqual(len(data["fixed"]), 3)
                self.assertEqual(data["candidates"], 6)
            else:
                self.assertEqual(len(data["fixed"]), 3)
            if data["source"] == IMPACT:
                self.assertLess(data["before_impact_gaps_m"][0], 0.)
            if data["source"] == WATER:
                check = data["stop_check"]
                self.assertGreater(check["target_mps"], 0.)
                for result in check["continuations"]:
                    self.assertIsNone(result["reason"], result)
                    self.assertGreaterEqual(result["progress_m"], 53.)
                    self.assertGreater(result["fixed_margin_m"], 0.)
            if data["source"] in (IMPACT, WATER):
                # 原先两次等待均由反侧远车触发，现应只在内圈入口等候一次。
                self.assertEqual([e["action"] for e in data["observed"] if e["action"] != "减速观察"],
                                 ["让行", "恢复"])
        else:
            self.assertFalse(data["observed"])
            self.assertFalse(data["fixed"])
            self.assertEqual(data["candidates"], 6)
        for run in data["simulations"]:
            self.assertTrue(run["parked"], run)
            self.assertLess(run["end_s"], 113.)
            self.assertLess(run["peak_mps"], 3.)
            if third:
                self.assertEqual(run["crossing_stops"], 0)
                self.assertTrue(17.5 <= run["entry_stop"][1] <= 20.)
                self.assertGreater(run["silver_center_m"], 5.5)
                self.assertGreater(run["fixed_margin_m"], 0.)
                actions = [e["action"] for e in run["events"]]
                if data["source"] == SOURCES[2]:
                    self.assertGreater(run["stopped_s"], 1.)
                    self.assertLess(actions.index("减速观察"), actions.index("让行"))
                # 改线后允许错峰通过。一旦触发让行，必须一一对应恢复。
                self.assertEqual([a for a in actions if a != "减速观察"],
                                 ["让行", "恢复"]*actions.count("让行"))
                if data["source"] == IMPACT:
                    self.assertGreater(run["end_s"], data["original_failure_s"])
                    self.assertGreater(min(run["lane_gaps_m"]), 1.)
            else:
                self.assertFalse(run["events"])
                self.assertFalse(run["detours"])


if __name__ == "__main__":
    batches = []
    for name in SOURCES:
        result = verify(ROOT/"submissions"/name)
        print(name, result["groups"], [(s["reason"], s["end_s"]) for s in result["simulations"]], flush=True)
        TrafficFieldTests().check(result)
        batches.append(result)
    output = ROOT/"inspections"/"violation_numbers"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"summary.json", dict(offline=True, recordings=batches))
