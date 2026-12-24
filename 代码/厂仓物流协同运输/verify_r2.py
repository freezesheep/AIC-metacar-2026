"""仅供离线验证 20261220_095337_387127 局。使用 python -B verify_r2.py <该局日志目录>。
运输车用低速后轴模型跟踪真实规划，信号车按规划路径采样并合成回执。
测试步长和传感器是近似值，不作为比赛成绩。运行时不修改日志，也不连接平台。
"""
import main, json, numpy as np, itertools
from pathlib import Path
from metacar_multiagent import models as mm
from core.scheduler import Scheduler
import sys
d = Path(sys.argv[1])
scene = mm.MultiVehicleSceneStaticData.model_validate_json((d / 'scene.json').read_bytes())
task = mm.ScenarioTaskDefinition.model_validate_json((d / 'task.json').read_bytes())

class Log:

    def say(self, *a):
        pass
log = Log()

def setup():
    global team, sig, tr, cars, m
    m = main.Map(scene, task)
    cars = {v.vehicle_id: main.Car(v) for v in task.vehicles}
    for v in json.loads((d / 'start.json').read_bytes()):
        st = mm.ScenarioVehicleState.model_validate(v)
        cars[st.vehicle_id].refresh(st)
    sig = main.Signals(task, log)
    team = Scheduler(m, cars, log)
    tr = main.Transport(task, team)
    team.dispatch(sig, 0)
    tr.joint_stage(sig, 0)
setup()
rows = [json.loads(x) for x in (d / 'trace.jsonl').read_bytes().splitlines()]

def pose(i, t):
    x = min(rows, key=lambda r: abs(r['t'] - t))['cars'][i]
    c = list(cars.values())[i]
    c.p = np.array(x['xy'])
    c.h = x['heading']
    c.u = np.array([np.cos(c.h), np.sin(c.h)])
    c.rear = c.p - c.par['rear'] * c.u
    c.v = 0
    team.idle(c, 0)
    return c
coords = [[-85.0, -200.0], [-205.0, -134.58], [33.33, -131.67]]
ts = mm.ScenarioTaskState.model_validate_json((d / 'after_scan.json').read_bytes())
sig.update_closures(ts, m)
tr.refresh(ts)
c = pose(2, 349.8)
c.passed = True
bay = next((v for v in tr.bays.values() if v.approach == '140'))
tr.jobs[c.id] = bay

def route(v):
    return tr.routes.find(v, bay.approach, bay.target(m), bay)
leg = route(c)
print('drive', leg and (leg.path.roads, max(leg.path.k)))
from planning.topology import closest
c = pose(2, 394.32)
p = leg.path
tr.plan(c, 'drive', p, 'original', 380)
c.idx = closest(p.xy, c.p)[0]
c.advance()
print('duplicate', tr.worthwhile(c, route(c), 394.32))
assert not tr.worthwhile(c, route(c), 394.32)
c = pose(2, 403)
tr.plan(c, 'drive', p, 'original', 380)
c.idx = closest(p.xy, c.p)[0]
c.advance()
print('offset', c.offset)
from control.tracking import control
from core.world import unit

def drive(c, objects, limit, stop_after=0):
    """按控制器实际方向盘指令积分，速度取低速上限，未模拟传动响应。"""
    for n in range(limit):
        c.advance()
        speed = main.safe_speed(c, {}, objects, m)
        cmd = control(c, speed, 0.08)
        if c.remaining < 0.44 or speed < 0.01 or (stop_after and c.idx > stop_after):
            print('stop at', n, c.why, c.remaining, c.offset, c.p, c.h)
            c.v = 0.0
            return
        c.v = (-1 if c.rev else 1) * min(speed, 1.65)
        ds = c.v * 0.08
        heading = c.h - cmd.steering * c.par['curvature'] * ds
        c.rear += unit((heading + c.h) / 2) * ds
        c.h = heading
        c.u = unit(heading)
        c.p = c.rear + c.par['rear'] * c.u
from core.safety import actors, Actor
objects = actors(m, [], cars)
other = Actor('rear', c.p - 5 * c.u, np.zeros(2), 4.0, 2.0, c.u, 'vehicle')
team.traffic = [other]
assert not tr.retreat_from_edge(c, 402)
c.sensor_age = 0.5
assert not tr.retreat_from_edge(c, 403.5)
c.sensor_age = 0.0
team.traffic = objects
c.why = '实线保护504'
c.lastmove = 401
tr.check_blocked(c, 404)
assert c.rev and c.mission == ('haul', 'recover')
print('回退规划米数', round(c.remaining, 2))
assert main.safe_speed(c, {}, [other], m) == 0
assert 0 < main.safe_speed(c, {}, objects, m) <= 0.75
drive(c, objects, 210)
assert c.remaining < 0.45
tr.finish_recovery(c, 412)
assert not c.rev and c.mission == ('haul', 'drive')
drive(c, objects, 390, 110)
assert c.idx > 110 and abs(c.offset) < 0.1
print('通过运输车重复改道、后方占道、感知过期、低速回退和回正测试')

def simulate(order, coords, red=False):
    """每两秒按轨迹前推并检查记录点。运输车只推进到候场位置，F 由脚本触发。"""
    setup()
    points = dict(zip(order, np.array(coords)))
    history = set()
    duplicates = set()
    previous = {}
    stops = {v.id: 0 for v in team.patrols}
    longest = 0
    for tick in range(1, 301):
        for c in cars.values():
            if not c.path:
                c.v = 0
                continue
            if red and c.name == '信号车1' and (c.mission == ('signal', 'A')) and (20 < tick < 49):
                c.v = 0
                c.why = '灯控红灯'
                continue
            p = c.path
            i = min(len(p.s) - 1, int(np.searchsorted(p.s, p.s[c.idx] + (4.2 if getattr(p, 'axis_stage', False) else 2.8 if getattr(p, 'near_key', False) else 5 if c.rev else 14))))
            seg = p.xy[c.idx:i + 1]
            c.p = p.xy[i].copy()
            c.u = p.u[i].copy() * (-1 if c.rev else 1)
            c.rear = c.p - c.par['rear'] * c.u
            c.idx = i
            c.remaining = p.s[-1] - p.s[i]
            c.v = 0 if c.remaining < 1 else -2.5 if c.rev else 7.0
            if c.cargo:
                continue
            for k, q in points.items():
                if np.min(np.linalg.norm(seg - q, axis=1)) < 30:
                    sig.known[k] = q
            if sig.remaining and np.min(np.linalg.norm(seg - points[sig.remaining[0]], axis=1)) < 3:
                sig.confirmed += 1
            if np.min(np.linalg.norm(seg - m.checkpoint, axis=1)) < 3:
                sig.check_car = c.id
        if sig.confirmed == 3:
            sig.marker = np.array([-83.33, -261.67])
            sig.active = True
            for c in team.patrols:
                if c.mission == ('patrol', 'gate'):
                    u = (c.p - sig.marker) / np.linalg.norm(c.p - sig.marker)
                    n = np.array([-u[1], u[0]])
                    sig.moving = sig.marker + 6 * u + 8 * n
                    sig.motion = -2.4 * u + 1.8 * n
                if np.linalg.norm(c.p - sig.marker) < 2.7:
                    sig.scanned = True
                    sig.scan_car = c.id
            if sig.complete:
                m.closed.update(['156', '157'])
                sig.closed.update(m.closed)
                if team.ready_to_stop(sig):
                    break
        covered = team.front.covered.copy()
        team.dispatch(sig, tick * 2)
        for v in team.patrols:
            if not sig.confirmed:
                assert v.mission != ("patrol", "O")
            if sig.remaining and v.mission and v.mission[0] == "patrol":
                assert v.mission[1] not in ("gate", "approach", "F")
                assert v.mission[1] != "prepare_scan" or not v.path
            if red and v.mission == ('signal', 'B'):
                assert v.name == '信号车2' and v.remaining < 100
            if v.mission and v.mission[0] == 'signal':
                assert team.front.owns(v, sig.known[v.mission[1]])
                assert v.mission[1] in sig.remaining[:1], (tick, v.mission, sig.remaining)
            if v.mission and v.mission[0] == 'search' and (previous.get(v.id) != v.mission):
                assert team.front.owns(v, team.front.bands[v.mission[1]].mid)
                assert v.mission[1] not in covered
                if v.mission[1] in history:
                    duplicates.add(v.mission[1])
                history.add(v.mission[1])
                assert tick == 1 or v.goal.startswith('本区入口') or (not set(v.path.roads[1:]) & team.front.outer), v.path.roads
            previous[v.id] = v.mission
            if sig.remaining and (not v.path) and (not v.mission):
                stops[v.id] += 2
                longest = max(longest, stops[v.id])
            else:
                stops[v.id] = 0
    print(coords[0][1], ''.join(order), tick * 2, team.ready_to_stop(sig), 'idle', longest, 'repeat', duplicates)
    assert team.ready_to_stop(sig) and (not duplicates)
for group in [[[-85, -200], [-205, -134.58], [33.33, -131.67]], [[-85, -195], [-210, -131.08], [38, -134.58]], [[-85, -199], [-205, -125.83], [33, -124.08]]]:
    for order in itertools.permutations('ABC'):
        simulate(order, group)
simulate('CBA', coords, True)
simulate('CBA', [[-85.0, -200.0], [-205.0, -134.58], [-10.0, -70.0]])


# 以下测试用实际地图，给控制器输入合成的车辆状态和感知。
from types import SimpleNamespace as NS
from metacar_multiagent import GearMode
from core.safety import clearance
from core.world import CFG
from planning.local_planner import make_path
from planning.topology import Path as Route


def placed(c, path, index=0):
    c.p = path.xy[index].copy()
    c.u = path.u[index].copy()
    c.rear = c.p - c.par["rear"] * c.u
    c.h = np.arctan2(c.u[1], c.u[0])
    c.v = 0.
    c.path_to(path, '测试直道')
    c.idx = index
    c.advance()
    c.mission = ("haul", "drive") if c.cargo else ("search", "test")
    c.permitted = CFG["dual_cruise_kmh"] / 3.6
    c.stale = False
    c.pose_age = c.sensor_age = 0.
    c.zone = None


def test_cruise_and_lights():
    setup()
    for c in cars.values():
        placed(c, Route([[700, 700], [1000, 700]]))
        c.prev_v = c.v = 5.03 if c.cargo else 4.78
        # 持续模拟日志中的滞速。仅验证目标、油门响应和限速切换。
        for _ in range(45):
            goal = main.safe_speed(c, {}, [], m)
            cmd = control(c, goal, .1)
        assert abs(goal * 3.6 - 55) < .001 and .95 <= cmd.throttle <= 1
        c.permitted = 14.8 / 3.6
        c.zone = {"mode": "区内", "road": "test"}
        goal = main.safe_speed(c, {}, [], m)
        cmd = control(c, goal, .1)
        assert goal <= 14.8 / 3.6 and not cmd.throttle and not c.boost and cmd.brake > 0
    # 真实右转进口，车头距停止线约 1.8 米。
    c = team.patrols[1]
    placed(c, Route(m.lanes['151'][0]), 30)
    right = make_path(m, c, m.search(c, m.lanes['25'][0][-8], 1.2, goalroad='25'))
    stop = next(x for rid, x in right.lights if rid == '359')
    placed(c, right, abs(right.s - stop + c.dim[0] / 2 + 1.8).argmin())
    for color, seconds in (("red", 17), ("yellow", 17), (None, 0), ("green", .2), ("green", 17)):
        lights = {"359": NS(color=color, seconds_until_change=seconds)} if color else {}
        goal = main.safe_speed(c, lights, [], m)
        assert (goal > 0) == (color == "green" and seconds == 17)
    print("通过四车巡航指令、限速及右转停线测试")


def test_sizes_and_crossing():
    setup()
    c = team.patrols[1]
    placed(c, Route([[700, 700], [1000, 700]]))
    # 新帧车宽缺失，由同一 numeric_id 的 SDK 障碍条目补齐。后来的旧帧不得覆盖。
    def observation(t, length):
        detail = NS(id=71, length=6., width=2.4, ori_z=0., vel_x=6., vel_y=0.)
        van = NS(object_id="van", numeric_id=71, object_type="van", observed_at_seconds=t,
                 position=NS(x=720, y=700), velocity=None, orientation=None, length_m=length, width_m=None)
        return NS(vehicle_id=c.id, obstacles=[detail], visible_objects=[van])

    van, = actors(NS(fixed=[]), [observation(2, 7.), observation(1, 4.)], {})
    assert (van.length, van.width) == (7., 2.4)
    raw = NS(id=71, type=NS(value=18, name="TRUCK"), length=7.4, width=2.42,
             pos_x=722., pos_y=700., ori_z=0., vel_x=6., vel_y=0.)
    other = NS(vehicle_id="other", visible_objects=[], obstacles=[raw])
    latest, = actors(NS(fixed=[]), [observation(2, 7.), other], {})
    assert (latest.key, latest.p[0], latest.length, latest.width) == ("van", 722., 7.4, 2.42)
    gap = clearance(c, [van])[0]
    van.length = 10.
    assert clearance(c, [van])[0] < gap
    van.vel = np.zeros(2)
    assert clearance(c, [van])[0] < gap
    cross = Actor('cross', c.p + np.array([13., 9.]), np.array([0., -4.]),
                  5., 2., np.array([0., -1.]), 'suv')
    c.v = 6.
    main.safe_speed(c, {}, [cross], m)
    assert c.why.startswith('避让')
    lane = Route(m.lanes['151'][0])
    assert not m.boundaries.profile(lane, c)
    c.dim = (c.dim[0], 12.)
    assert m.boundaries.profile(lane, c)
    print("通过 SDK 尺寸、车身压线、厢式车跟车和横穿避让测试")


def test_scan_park():
    for vid in [v.vehicle_id for v in task.vehicles if v.role == "Patrol"]:
        setup()
        c = cars[vid]
        other = next(v for v in team.patrols if v is not c)
        sig.confirmed = 3
        sig.active = True
        sig.block = "F"
        seen = NS(object_type="roadblock", object_id="F", distance_m=1.)
        obs = [NS(vehicle_id=vid, visible_objects=[seen])]
        calls = []
        api = NS(interact=lambda *args: calls.append(args) or NS(granted=True, message="ok"))
        log.actions = []
        assert not sig.scan(api, obs, cars, 198)  # 仅看到移动路障
        sig.marker = np.array([-83.33, -261.67])
        c.p = sig.marker + np.array([1.1, 2.06])
        c.u = np.array([0., 1.])
        c.rear = c.p - c.par["rear"] * c.u
        team.plan(c, ("patrol", "F"), Route([c.p, c.p - 2.05*c.u]), "进入黄标", 200, True)
        c.v = -1.5
        assert not sig.scan(api, obs, cars, 200)
        team.dispatch(sig, 201)
        assert c.scan_parked and c.path is None and not sig.scanned
        assert control(c, 10., .1).brake >= .99
        c.v = 0.
        assert sig.scan(api, obs, cars, 202) and sig.scan_car == vid and sig.scanned
        assert calls == [(vid, "F", "scan")]
        sig.active = False
        for tick in range(3):
            if tick == 1:
                sig.check_car = other.id
                m.closed.update(["156", "157"])
                team.idle(other, 202)
                other.v = 0.
                other.p = team.homes[other.id].copy()
            team.dispatch(sig, 202 + tick)
            tr.unblock_exit(sig, 202 + tick)
            new_path = Route([c.p, c.p + 20*c.u])
            team.plan(c, ("home", "drive"), new_path, "模拟错误返航派单", 203)
            c.path_to(new_path, "模拟外部路径重置")
            cmd = control(c, 12., .1)
            assert c.path is None and c.mission == ("patrol", "parked_F")
            assert cmd.gear == GearMode.PARKING and cmd.brake == 1 and cmd.throttle == 0
        assert team.ready_to_stop(sig)
        print(c.name, "F 到点驻车及回执通过")


def test_yield():
    for cargo in (False, True):
        setup()
        c = tr.trucks[0] if cargo else team.patrols[1]
        road = Route(m.lanes['151'][0], ['151'])
        placed(c, road, len(road.s) // 2)
        front = Actor('van', c.p + 5.6*c.u, np.zeros(2), 5., 2.1, c.u, 'van')
        rear = Actor('rear', c.p - 7.*c.u, np.zeros(2), 4.8, 2.1, c.u, 'car')
        c.why = "避让van:van"
        team.traffic = [front]
        team.yield_to_traffic(sig, 77)
        team.yield_to_traffic(sig, 79)
        assert not c.rev  # 同向排队
        front.direction = -c.u
        team.traffic = [front, rear]
        team.yield_to_traffic(sig, 80)
        team.yield_to_traffic(sig, 81.5)
        assert not c.rev
        team.traffic = [front]
        team.yield_to_traffic(sig, 82)
        assert c.rev and c.remaining < 4
        assert 0 < main.safe_speed(c, {}, [front], m) <= 1.15
        assert main.safe_speed(c, {}, [front, rear], m) == 0
        m.closed.add("151")
        assert main.safe_speed(c, {}, [front], m) == 0
        m.closed.remove("151")
        c.p = c.path.xy[-1].copy()
        c.advance()
        team.yield_to_traffic(sig, 86)
        assert not c.rev and c.path is road and abs(c.offset) < .1
    print("通过两种车型后方占用、短倒让行及恢复测试")


test_cruise_and_lights()
test_sizes_and_crossing()
test_scan_park()
test_yield()


def test_signal_order():
    # 共享列表隐藏坐标，且列表顺序和对象 ID 都不能用来推断哪一个是 A。
    setup()
    original = [obj for obj in task.shared_task_objects if obj.object_type == "signal"]
    patrol = team.patrols[0]
    for order in itertools.permutations("ABC"):
        values = [obj.model_copy(update={"display_name": "信号 " + label, "position": None})
                  for obj, label in zip(original, order)]
        channel = main.Signals(task.model_copy(update={"shared_task_objects": values}), Log())
        assert not channel.known
        channel.log.actions = []
        seen = [NS(object_id=v.object_id, state="key_visible", distance_m=1., hint="test") for v in values]
        obs = [NS(vehicle_id=patrol.id, visible_objects=seen)]
        calls = []
        api = NS(interact=lambda vid, oid, *args: calls.append(oid) or NS(granted=True, message="ok"))
        for i, label in enumerate("ABC"):
            assert channel.submit(api, obs, cars, 2*i)
            assert calls[-1] == original[order.index(label)].object_id
            assert not channel.submit(api, obs, cars, 2*i + 1)
            channel.observe(NS(total_signal_count=3, verified_signal_count=i+1,
                               shared_task_objects=values), [], cars)
        assert not channel.remaining and len(calls) == 3
    sig.confirmed = 3
    log.events = [{"event_type": "roadblock_scanned", "vehicle_id": patrol.id}]
    sig.checkpoint_events(cars)
    team.dispatch(sig, 203)
    assert patrol.scan_parked and sig.scan_car == patrol.id
    log.events = []
    print("通过六种随机编号、隐藏位置、顺序提交和扫码事件补偿测试")


test_signal_order()


def test_stop_and_evade():
    from core.world import left
    for reversing, at_scan in itertools.product((False, True), repeat=2):
        setup()
        sig.confirmed = 3
        sig.scanned = True
        c, other = team.patrols if not at_scan else team.patrols[::-1]
        placed(c, Route(m.lanes['151'][0], ['151']), 78)
        scanner, runner = (c, other) if at_scan else (other, c)
        sig.scan_car, sig.check_car = scanner.id, runner.id
        sig.marker = scanner.p.copy()
        other.v = 0.
        origin, side = c.p.copy(), left(c.u)
        if not at_scan:
            # 回执到达时仍在运动，应沿原路减速，停稳后再清除轨迹。
            c.v = 6.
            path = c.path
            team.dispatch(sig, 199, [])
            assert c.mission == ("patrol", "stopping") and c.path is path
            assert not team.ready_to_stop(sig)
            goal = main.safe_speed(c, {}, [], m)
            assert 0 < goal < c.v and control(c, goal, .1).brake > 0
            c.v = 0.
        team.dispatch(sig, 200, [])
        assert team.ready_to_stop(sig)
        assert all(not v.path and v.patrol_finished for v in team.patrols)
        # 相邻车道平行驶过、远离的车辆、静态障碍都不应唤醒驻车。
        passing = Actor("旁车", origin + 3.6*side, c.u*4., 4.7, 1.95, c.u, "suv")
        away = Actor("驶离", origin + 6.*c.u, c.u*5., 4.7, 1.95, c.u, "suv")
        team.dispatch(sig, 201, [passing, away])
        assert team.ready_to_stop(sig)
        # 前方有静止车时必须选后方，前后都堵住时保持驻车。
        cross = Actor("横穿", origin + 21.*side, -5.*side, 4.7, 1.95, -side, "suv")
        front = Actor("前方", origin + 7.*c.u, np.zeros(2), 4.7, 1.95, c.u, "car")
        back = Actor("后方", origin - 7.*c.u, np.zeros(2), 4.7, 1.95, c.u, "car")
        team.dispatch(sig, 202, [front, back, cross])
        assert team.ready_to_stop(sig)
        traffic = [cross, front] if reversing else [cross]
        team.dispatch(sig, 203, traffic)
        assert c.mission == ("patrol", "avoid") and c.rev == reversing
        assert not team.ready_to_stop(sig) and 0 < c.remaining <= 7.21
        assert 0 < main.safe_speed(c, {}, traffic, m) <= 1.8
        assert main.safe_speed(c, {}, [front, back, cross], m) == 0
        c.p = c.path.xy[-1].copy()
        c.advance()
        team.dispatch(sig, 208, [])
        assert team.ready_to_stop(sig) and not c.path
        assert c.mission == ("patrol", "parked_F" if at_scan else "parked")
        assert control(c, 15., .1).gear == GearMode.PARKING
    print("通过双车就地驻车、无关来车、前后受阻、避险和再次驻车测试")


def test_traffic_and_delay():
    setup()
    # 用短时感知抖动复测减速，同时保留过期时的硬制动。
    c = team.patrols[0]
    placed(c, Route([[700., 700.], [1000., 700.]]))
    c.prev_v = c.v = 15.235
    c.sensor_budget = c.sensor_age = 1.144
    c.cycle_s = .323
    cmd = control(c, main.safe_speed(c, {}, [], m), .956)
    assert c.why == "感知留距" and 0 < cmd.brake <= .31 and not cmd.throttle
    c.sensor_age = 2.
    assert main.safe_speed(c, {}, [], m) == 0 and c.hard_brake
    assert control(c, 0., .10, emergency=c.hard_brake).brake == 1.
    # 车道占用信息必须随观测刷新，不能永久写进静态路线缓存。
    tr.refresh(ts)
    t = tr.trucks[0]
    options = tr.routes.options(t, tr.arms[t.id], next(iter(tr.bays.values())))
    assert options
    p = options[0].path
    j = len(p.xy)//2
    van = Actor("van", p.xy[j], np.zeros(2), 6., 2.2, p.u[j], "van")
    team.traffic = [van]
    tr.routes.observe_traffic(team, 200)
    tr.routes.observe_traffic(team, 203)
    tr.routes.observe_traffic(team, 204)
    assert tr.routes.traffic_cost(t, p, 204, 204) > 0
    team.traffic = []
    tr.routes.observe_traffic(team, 206)
    assert tr.routes.traffic_cost(t, p, 206, 206) == 0
    print("通过通信抖动、过期制动和运输路线动态占用测试")


test_stop_and_evade()
test_traffic_and_delay()


def test_priority_and_exit():
    def stop(c, xy, u):
        team.idle(c, 41)
        c.p, c.u = np.array(xy, float), np.array(u, float)
        c.h = np.arctan2(c.u[1], c.u[0])
        c.rear = c.p - c.par['rear'] * c.u
        c.v = c.pose_age = c.sensor_age = 0.
        c.stale = False

    # 15:10 局东段已发现 B，A 未确认时留在掉头入口，收到 A 后就近接 B。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    stop(north, [16.45, -124.08], [-1, 0])
    south.lastmove, south.v = 42., 4.
    sig.known["B"] = np.array([33.33, -131.67])
    team.dispatch(sig, 42.7)
    assert north.mission == ("stage", "B") and north.path.turn[0] == "124"
    sig.confirmed = 1
    sig.known["A"] = np.array([-205., -134.58])
    team.dispatch(sig, 52.4)
    assert north.mission == ("signal", "B") and north.path.turn[0] == "124"
    assert 85 < north.remaining < 95

    # 即使 O 已经派出，也应将能就近执行 C 的车重新分配到 C。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    stop(north, [16.45, -124.08], [-1, 0])
    sig.confirmed = 2
    sig.known["C"] = np.array([33.33, -131.67])
    from planning.patrol import checkpoint_path
    p = checkpoint_path(m, north)
    assert p
    team.plan(north, ("patrol", "O"), p, "测试已派出的 O", 50.)
    team.dispatch(sig, 52.4)
    assert north.mission == ("signal", "C") and north.remaining < 95

    # 已有 O，C 的回执到达后才派一车去 F，优先让占用出口的车移开。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    stop(north, [-81.62, -211.39], [0, 1])
    stop(south, [-85., -202.5], [0, -1])
    sig.confirmed = 3
    sig.marker = np.array([-83.33, -261.67])
    sig.active, sig.check_car = True, north.id
    team.dispatch(sig, 300)
    assert south.mission == ("patrol", "gate") and north.mission != south.mission

    # 运输车不能选被静止车封住的出口。车辆驶离后必须解除占用。
    setup()
    sig.update_closures(ts, m)
    tr.refresh(ts)
    w = tr.trucks[1]
    arm = next(a for a in m.arms if a.arm == "W")
    leg = tr.routes.downstream(w, arm, next(iter(tr.bays.values())))
    s = team.patrols[0]
    stop(s, [-85., -202.5], [0, -1])
    s.patrol_finished = True
    tr.routes.observe_traffic(team, 333)
    assert tr.routes.exit_blocker(w, arm, leg.path) == s.id
    stop(s, [-82., -261.], [0, 1])
    tr.routes.observe_traffic(team, 335)
    assert not tr.routes.exit_blocker(w, arm, leg.path)

    # 同向重复出现的两轮车可用于长期选址。过期观测不能继续占用即时制动。
    memory = team.traffic_memory
    xy, u = np.array([100., 0.]), np.array([1., 0.])
    bike = Actor("bike", xy, 4*u, 2., .8, u, "two_wheeler")
    memory.update([bike], 10.)
    memory.update([bike], 127.)
    assert abs(memory.tracks[bike.key].period - 117.) < .01
    memory.update([], 130.)
    assert not memory.live and memory.parking_risk(s, xy, u)
    assert not memory.parking_risk(s, xy + [0., 6.], u)
    s = team.patrols[1]
    placed(s, Route([[130., 0.], [50., 0.]]))
    s.v = 6.
    memory.update([bike], 135.)
    assert 0 < memory.speed_cap(s) < s.v
    memory.update([], 137.)
    assert np.isinf(memory.speed_cap(s))
    print("通过 ABC 优先、短掉头、F 单车派遣、出环净空和两轮车观测过期测试")


test_priority_and_exit()


def test_patrol_turn_and_gate():
    """回放 16:29 卡弯及 16:37 窄口初始位姿，使用本局路网及模拟来车尺寸。"""
    from planning.patrol import checkpoint_path
    from planning.topology import closest
    from planning.truck_turn import recover_patrol_turn

    def position(car, xy, heading, speed=0.):
        car.p = np.array(xy, float)
        car.h, car.u, car.v = heading, unit(heading), speed
        car.rear = car.p - car.par["rear"] * car.u
        car.stale = False
        car.sensor_age, car.pose_age = .043, .012

    setup()
    c = next(v for v in team.patrols if v.name == "信号车1")
    position(c, [71.40, -125.98], -5.2136)
    p = checkpoint_path(m, c)
    assert p and p.lights
    c.path_to(p, "去O")
    c.mission, c.lastmove = ("patrol", "O"), 248.
    assert main.safe_speed(c, {}, [], m) == 0 and c.why.startswith("实线保护")
    rear = Actor("rear", c.p - 5*c.u, np.zeros(2), 4., 2., c.u, "vehicle")
    recover_patrol_turn(team, c, sig, 250., [rear])
    assert not c.rev
    c.sensor_age = .5
    recover_patrol_turn(team, c, sig, 251., [])
    assert not c.rev
    c.sensor_age = .05
    recover_patrol_turn(team, c, sig, 252., [])
    assert c.rev and 2 < c.remaining < 6
    assert main.safe_speed(c, {}, [rear], m) == 0 and c.hard_brake
    drive(c, [], 130)
    assert c.remaining < .45
    recover_patrol_turn(team, c, sig, 258., [])
    assert not c.rev and c.mission == ("patrol", "O") and c.path
    assert [r for r, _ in c.path.lights] == [r for r, _ in p.lights]
    drive(c, [], 300, 100)
    assert c.idx > 100 and abs(c.offset) < .15

    # 锥桶已在车后。对向直行货车仍远时回正，切入或距离不足时必须硬制动。
    setup()
    c = next(v for v in team.patrols if v.name == "信号车1")
    position(c, [32.52, -131.65], -.0118)
    p = checkpoint_path(m, c)
    assert p
    c.path_to(p, "去O")
    c.mission = ("patrol", "O")
    position(c, [71.15, -254.69], -1.6159, 3.73)
    c.idx = closest(p.xy, c.p)[0]
    c.advance()
    c.zone, c.permitted = {"road": "4", "mode": "区内"}, 14.8/3.6
    truck = Actor("oncoming", np.array([71.75, -279.04]), np.array([0., 4.17]),
                  7.6, 2.4, np.array([0., 1.]), "truck")
    assert c.v < main.safe_speed(c, {}, [truck], m) <= c.permitted
    c.sensor_age = .31
    assert main.safe_speed(c, {}, [truck], m) < c.v
    c.sensor_age = .05
    truck.p = np.array([71.75, -259.])
    assert main.safe_speed(c, {}, [truck], m) == 0 and c.hard_brake
    print("通过信号车弯道回退、停止线保留及窄口会车测试")


test_patrol_turn_and_gate()

def test_shared_south_and_handoff():
    from core.safety import corner_clear
    setup()
    lead, tail = tr.trucks
    assert tr.shared_south
    for c, margin in ((lead, 0.), (tail, 12.)):
        arm = tr.arms[c.id]
        assert (arm.arm, arm.opposite_arm) == ("N", "S")
        assert tr.routes.exit_roads(arm) == ("89", "102", "103")
        p = c.path
        placed(c, p, int(p.s.searchsorted(p.s[-1] - margin)))
        c.mission = ("haul", "stage")
    tr.queue_at_entry()
    assert tail.queue_gap >= 12 and not lead.queue_gap
    assert main.safe_speed(tail, {}, [], m) == 0 and not tr.at_line(tail, tr.arms[tail.id])
    lead.passed = True
    tr.queue_at_entry()
    assert not tail.queue_gap

    def reset(c, xy, heading):
        team.idle(c, 30.)
        c.p = np.array(xy, float)
        c.u = np.array(heading, float) / np.linalg.norm(heading)
        c.h = np.arctan2(c.u[1], c.u[0])
        c.rear = c.p - c.par['rear'] * c.u
        c.v = c.pose_age = c.sensor_age = 0.
        c.stale = False

    # 16:44 局 A 的回执在倒出前抵达。不要把 B 抢派给要走远路的另一车。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    reset(north, [16.46, -124.08], [-1., 0.])
    reset(south, [-82.19, -200.77], [-.041, .999])
    sig.confirmed = 1
    sig.known.update(A=np.array([-85., -200.]), B=np.array([-205., -134.58]),
                     C=np.array([33.33, -131.67]))
    p = Route([south.p-5*south.u, south.p+.9*south.u], ['153'])
    south.path_to(p, "确认A")
    south.mission, south.v = ("signal", "A"), .8
    team.dispatch(sig, 136.65)
    assert north.mission != ("signal", "B")
    south.v = 0.
    team.dispatch(sig, 137.1)
    assert south.rev and south.mission[0] == "escape"
    p = south.path
    south.p, south.u = p.xy[-1].copy(), -p.u[-1]
    south.rear = south.p - south.par["rear"] * south.u
    south.h = np.arctan2(south.u[1], south.u[0])
    south.idx, south.lastmove = len(p.s)-1, 157.
    south.advance()
    team.dispatch(sig, 157.54)
    assert south.mission == ("signal", "B") and 300 < south.remaining < 315

    # B 刚开放时在读取范围内，保留向前轨迹，回执到达后继续补搜。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    p = south.path
    q = np.array([-205., -134.58])
    placed(south, p, int(np.linalg.norm(p.xy - q, axis=1).argmin()))
    south.mission, south.v = ("search", "222"), .45
    sig.confirmed, sig.known["B"] = 1, q
    for t in (74., 74.1, 74.4):
        team.dispatch(sig, t)
        assert south.mission == ("signal", "B") and south.path is p and not south.rev
        assert p.pace_until and 0 < main.safe_speed(south, {}, [], m) <= .5
    sig.confirmed = 2
    team.dispatch(sig, 74.6)
    assert south.path and not south.rev and not getattr(south.path, "pace_until", None)

    # 未定位的下一点要继续搜索。护栏出口绿灯也必须给来车让路。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    reset(south, [-205., -134.58], [1., 0.])
    sig.confirmed = 1
    sig.known.update(A=south.p.copy())
    team.dispatch(sig, 54.)
    assert south.path.roads[:2] == ["222", "492"] and not south.rev
    rid, end_s = south.path.corner_gate
    line_s = dict(south.path.lights)[rid]
    assert not corner_clear(south, [], .5, line_s)
    for i in range(160):
        team.traffic_memory.now = 54. + .1 * i
        free = corner_clear(south, [], .5, line_s)
    assert free
    point = south.path.at(end_s - 8.)
    bike = Actor("cut_in", point, np.array([0., 3.]), 2., .8, np.array([0., 1.]), "two_wheeler")
    assert not corner_clear(south, [bike], .5, line_s)
    assert not corner_clear(south, [], .5, line_s)
    # 已知 C 也必须能复用右转，行驶中收到 B 的回执不要先停车再走。
    setup()
    north, south = sorted(team.patrols, key=lambda c: c.name)
    reset(south, [-202., -134.58], [1., 0.])
    sig.confirmed = 2
    sig.known.update(B=np.array([-205., -134.58]), C=np.array([-85., -200.]))
    p = Route([south.p - 6*south.u, south.p + 3*south.u], ["222"])
    south.path_to(p, "确认B")
    south.mission, south.v = ("signal", "B"), 1.5
    team.dispatch(sig, 81.)
    assert south.mission == ("signal", "C") and not south.rev
    assert south.path.corner_gate[0] == "492" and 220 < south.remaining < 260
    assert main.safe_speed(south, {}, [], m) > 0

    # 空车在观测中断后也要能恢复接单。
    reset(north, [16.46, -124.08], [-1., 0.])
    north.sensor_age = 2.
    assert main.safe_speed(north, {}, [], m) == 0. and north.stale
    north.sensor_age = .05
    assert main.safe_speed(north, {}, [], m) == 0. and not north.stale
    print("通过北进南出、支路接 B、行进接 C、护栏右转及空车感知恢复测试")


test_shared_south_and_handoff()
