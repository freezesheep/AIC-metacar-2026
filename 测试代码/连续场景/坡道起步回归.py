"""坡道起步离线回归。以实跑提取的帧间隔驱动简化纵向模型，不连接平台。

直接运行本文件复测起步。加 --map 同时用本机连续场景 5 地图验证坡顶交接。
加 --stress 扩展微溜测试，统计不同坡度、踏板增益和延迟下超过 1 cm 的组数。
同时加 --map --stress 可叠加多轮换挡纵速扰动、模拟前车驶离、微溜与轮端响应延迟。
单加 --pulse 只检查松刹后间歇牵引的敏感性，无需日志和地图。可附加
--pulse-gain 610 --pulse-detail 查看某一增益下各组峰值和对应的实际输入。
--pulse-long 把间歇牵引延长到 12 轮，检查 8 m 内的停滞补油和提速过程。
--shifts 单独检查最新日志的换挡、坡起等待和纵向差分。也可在后面指定日志文件。
所有测试读取算法库 main.py 中的 HILL_START 以便调参后直接复测。
常规回归读取 fixtures 中的数值样本，仅 --shifts 读取原始日志。
增益、阻力与延迟是测试条件，不能用于判定平台得分。
"""

import argparse
import bisect
import csv
import itertools
import json
import math
import os
import statistics
import sys
from collections import deque
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace

LIBRARY = Path(__file__).resolve().parents[2] / "代码" / "算法库"
sys.path.insert(0, str(LIBRARY))
from aic_algo import ContinuousDispatcher, VehicleState
from aic_algo.tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive
from main import HILL_START


FIXTURES = Path(__file__).resolve().parent / "fixtures"


@cache
def clocks_by_run():
    """按月日和时分区分 2026 年采样。只保留仿真时段的帧间隔和换挡扰动。"""
    return json.loads((FIXTURES / "hill_clocks.json").read_text(encoding="utf-8"))


def frame_times(run_id):
    clock = clocks_by_run()[run_id]
    return clock["first_s"], clock["steps_s"], clock["shift_mps"]


def shift_frames(path):
    """新日志使用逐帧纵向差分。旧日志只有百分秒时刻，用幅值差分辅助估算间隔。"""
    previous = None
    with path.open(encoding="utf-8") as log:
        for number, line in enumerate(log, 1):
            if "GNSS速度 (" not in line or "回显挡位 " not in line:
                continue
            fields = line.split(" | ")
            scene = fields[1].split()[1]
            t = float(fields[0].split("t=")[1].split()[0])
            vx = float(line.split("GNSS速度 (")[1].split(",")[0])
            gear = line.split("回显挡位 ")[1].split()[0]
            rate = line.split("速率变化 ")[1].split()[0]
            accel = None
            if "差分间隔 " in line:
                if rate != "—":
                    accel = float(rate)
            elif previous and previous.scene == scene and .01 <= t - previous.t <= .20:
                dt = t - previous.t
                # 旧日志将速率变化记作 Δ|v| / Δt。符号翻转时要恢复成 Δv / Δt。
                if rate != "—" and float(rate):
                    inferred = (abs(vx) - abs(previous.vx)) / float(rate)
                    if inferred > 0 and abs(inferred - dt) <= .0101:
                        dt = inferred
                accel = (vx - previous.vx) / dt
            previous = SimpleNamespace(line=number, t=t, scene=scene, gear=gear, vx=vx, accel=accel,
                                       throttle=float(line.split("| 油门 ")[1].split()[0]),
                                       echo=float(line.split("回显油门 ")[1].split()[0]))
            yield previous


def diagnose_shifts(filename):
    folder = LIBRARY / "logs"
    path = max(folder.glob("algorithm_*.log"), default=None) if not filename else Path(filename)
    if path is None:
        raise FileNotFoundError(f"{folder} 暂无运行日志，请先运行算法库，或用 --shifts 指定日志路径")
    if not path.is_file():
        path = folder / path
    if not path.is_file():
        raise FileNotFoundError(f"找不到日志 {filename}，请确认 --shifts 指定的文件路径")
    frames = list(shift_frames(path))
    if not frames:
        raise ValueError(f"{path} 没有可用的逐帧数据")

    def peak(window):
        f = max((r for r in window if r.accel is not None), key=lambda r: abs(r.accel), default=None)
        return f"{f.accel:+.2f} m/s²（第 {f.line} 行）" if f else "样本不足"

    print(f"{path.name} 共 {len(frames)} 帧，纵向差分绝对值最大的一帧为 {peak(frames)}。"
          "旧日志按 GNSS 纵速估算，仅用于诊断。")
    for i, (before, now) in enumerate(zip(frames, frames[1:]), 1):
        if before.gear == now.gear:
            continue
        window = [r for r in frames if r.scene == now.scene and abs(r.t - now.t) <= .5001]
        print(f"第 {now.line} 行 {now.scene} {before.gear} → {now.gear}，"
              f"元素内 {now.t:.2f} s，回显前后各 0.50 s 内的纵向差分峰值 {peak(window)}")
        if before.gear in ("P", "PARKING") and now.gear in ("D", "DRIVE"):
            drive = list(itertools.takewhile(
                lambda f: f.gear == now.gear and f.scene == now.scene and f.t >= now.t, frames[i:]))

            def wait(field):
                first = next((r for r in drive if getattr(r, field) > 0.), None)
                return f"{first.t - now.t:.2f} s" if first else "未出现"

            print(f"  从 D 挡回显到首次给油 {wait('throttle')}，到首次油门回显 {wait('echo')}")


@dataclass(frozen=True)
class Case:
    grade: float
    gain: float | str
    throttle_lag: int
    brake_lag: int
    clock: int
    friction: float
    noise: float = 0.
    brake_gain: float = 40.
    rounded: bool = False
    creep_mps: float = 0.
    forced_creep: bool = False
    coupling_s: float = 0.
    lead_speed_mps: float | None = None
    lead_gap_m: float | None = None
    shift_echo_s: float = 0.
    torque_lag: int = 0
    initial_brake: float = .08
    first_oil_frame: int = 0

    def power(self, speed):
        if self.coupling_s:
            # 静摩擦释放后低速增益偏高，随车速上升逐渐回到标称值。
            return 160. + (self.gain - 160.) * max(0., min(1., 1.3 - abs(speed) / .8))
        if self.gain == "突降":
            return 300 if speed < .55 else 130
        if self.gain == "快降":
            return max(125, 310 - 220 * max(0., min(1., (speed - .35) / .6)))
        if self.gain == "缓降":
            return max(110, 225 - 165 * max(0., min(1., (speed - .50) / .60)))
        return self.gain


def launch_cases():
    grades = (.14, .181, .23)
    for g, p, lag, clock, friction in itertools.product(
            grades, (120, 160, 240, 300), (1, 2, 4), (0, 1), (0., .5)):
        yield Case(g, p, lag, lag, clock, friction)
    for g, p, (u, b), clock in itertools.product(
            grades, ("快降", "缓降", "突降"), ((1, 2), (2, 1), (4, 2), (2, 4)), (0, 1)):
        yield Case(g, p, u, b, clock, .45, .05)
    for g, p, (u, b) in itertools.product(
            (.181, .23), (95, 120, 160, 300, 340), ((1, 4), (4, 1), (4, 4))):
        yield Case(g, p, u, b, 1, .90, .075, 35.)


def stress_cases():
    for g, p, (u, b), f, bg in itertools.product(
            (.08, .14, .181, .23), (85, 95, 120, 160, 240, 300, 340, 380),
            ((1, 5), (2, 2), (5, 1), (5, 5)), (0., .90), (30., 40., 55.)):
        yield Case(g, p, u, b, 1, f, .10, bg, True)


def drift_cases(forced):
    # 2.45 cm/s 是复现 12 月 14 日日志中防溜触发时刻的假设，定位只打印到厘米。
    for gain, lag, friction in itertools.product((120, 160, 240, 300), (1, 2, 4), (0., .45)):
        yield Case(.1806615776, gain, lag, lag, 2, friction, rounded=True,
                   creep_mps=.0245, forced_creep=forced)


def extended_drift_cases(forced):
    for g, p, (u, b), f, bg in itertools.product(
            (.08, .14, .181, .23), (120, 160, 240, 300, 340, 380),
            ((1, 4), (2, 2), (4, 1), (4, 4)), (0., .45), (30., 40., 55.)):
        yield Case(g, p, u, b, 2, f, brake_gain=bg, rounded=True,
                   creep_mps=.0245, forced_creep=forced)


def coupling_cases():
    # 延迟到 0.50~0.70 s 才产生牵引力，围绕本次日志首次明显前进的时刻做敏感性测试。
    for delay, gain, lag, bg in itertools.product((.50, .55, .60, .65, .70), (300, 340, 380),
                                                  (1, 2, 3), (35., 40., 50.)):
        yield Case(.1806615776, gain, lag, lag, 3, 0., brake_gain=bg, rounded=True, coupling_s=delay)


# 与 test_hill_regression 的间歇牵引基准相同。脉冲作用于模型的动力增益，
# 与何时收油、是否进入保护无关。绝不把实跑速度当作新控制器的运动结果。
PULSE = (0., 0., 0., 0., 0., 0., 0., .16, .30, .65,
         .80, .93, 1., .65, .55, .54, .35, .27, .11, 0.)


@dataclass(frozen=True)
class PulseResult:
    peak: float
    frame: int
    applied: float
    requested: float
    distance: float
    rollback: float
    elapsed: float
    fault: str | None


def pulse_response(gain, lag, initial, grade, rounded=False, *, trace=False, long_run=False,
                   release_speed=.56):
    """从已松刹并开始前移的 D 挡状态起算，30 Hz。行程按实际有符号速度积分。"""
    drive = SlopeDrive((grade, 0.), hill_start=HILL_START)
    cycles, goal, frames = (12, 8., 600) if long_run else (3, 3., 250)
    start, v, dt = .08, release_speed, 1 / 30
    drive.requested_gear = Gear.D
    drive.stopping = False
    drive.started = drive.motion_established = True
    drive.launch_origin = (0., 0.)
    drive.mode = 1
    drive.hill_throttle = initial
    gravity = 9.81 * math.sin(math.atan(grade))
    drive._begin_hill_roll(0., v, drive._hill_hold(drive._hill_base(gravity), v))
    pending = deque([(initial, 0.)] * lag)
    x = farthest = start
    rollback = 0.
    peak = -1.
    for i in range(frames):
        throttle, brake = pending.popleft()
        if rounded:
            throttle, brake = round(throttle, 3), round(brake, 3)
        sample = Sample(i * dt, x, 0., grade * x, 0., v, abs(v), Gear.D, throttle)
        cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
        pending.append((cmd.throttle, cmd.brake))
        power = gain * PULSE[i % len(PULSE)] if i < cycles * len(PULSE) else 160.
        # 只对执行队列出队的踏板施力。阻力方向与运动相反，不截断负速度。
        free = v + dt * (power * throttle - gravity)
        drag = .15 + .065 * abs(v) + 40. * brake
        new_speed = math.copysign(max(0., abs(free) - dt * drag), free)
        accel = (new_speed - v) / dt
        x += new_speed * dt
        farthest = max(farthest, x)
        rollback = max(rollback, farthest - x)
        if abs(accel) > peak:
            peak, frame, applied, requested = abs(accel), i, throttle, cmd.throttle
        if trace:
            print(f"帧 {i:3d} 速度 {v:+.4f} m/s，增益 {power:.1f}，油门指令 {cmd.throttle:.5f}，"
                  f"生效油门 {throttle:.5f}，生效制动 {brake:.4f}，本步加速度 {accel:+.3f} m/s²，"
                  f"前移 {x-start:.4f} m，{cmd.phase}")
        v = new_speed
        if x >= goal or drive.fault:
            break
    return PulseResult(peak, frame, applied, requested, x - start, rollback, (i + 1) * dt, drive.fault)


def report_pulses(gains, detail=False, *, long_run=False):
    cycles, goal = (12, 8.) if long_run else (3, 3.)
    # 扩展组覆盖实跑松刹速度及两者之间的不同余速，保持短测试的起始条件便于对比。
    speeds = (.361, .40, .45, .50, .56) if long_run else (.56,)
    print(f"间歇牵引敏感性测试，30 Hz，{cycles} 轮脉冲后恢复常规增益，起始里程 0.08 m，目标里程 {goal:g} m。"
          "千分位组假设实际踏板也取整。仅作离线诊断。")
    for gain, rounded in itertools.product(gains, (False, True)):
        label = f"增益 {gain:g}，" + ("千分位" if rounded else "原精度")
        rows = []
        for lag, initial, grade, speed in itertools.product((1, 2, 4), (.016, .0172, .019), (.14, .181), speeds):
            r = pulse_response(gain, lag, initial, grade, rounded, long_run=long_run, release_speed=speed)
            rows.append(r)
            if detail:
                print(f"{label}，延迟 {lag} 帧，松刹速度 {speed:.3f} m/s，起始油门 {initial:.4f}，坡度 {grade:.1%}，"
                      f"第 {r.frame} 帧峰值 {r.peak:.3f} m/s²，生效油门 {r.applied:.5f}，"
                      f"指令 {r.requested:.5f}，前移 {r.distance:.3f} m，最大后溜 {r.rollback:.4f} m，"
                      f"用时 {r.elapsed:.2f} s，{r.fault or '无控制器故障'}")
        finished = [r.elapsed for r in rows if r.distance >= goal - .08 and not r.fault]
        elapsed = f"{max(finished):.2f} s" if finished else "无"
        print(f"{label}，{len(rows)} 组，|a| ≥ 5 的有 {sum(r.peak >= 5. for r in rows)} 组，"
              f"峰值 {max(r.peak for r in rows):.3f} m/s²，完成 {len(finished)} 组，最长 {elapsed}，"
              f"故障 {sum(bool(r.fault) for r in rows)} 组，最短前移 {min(r.distance for r in rows):.3f} m，"
              f"后溜 {sum(r.rollback > 1e-6 for r in rows)} 组，最大 {max(r.rollback for r in rows):.4f} m")


class Scene5:
    """从日志停车位置沿直坡前进。坡度取地图相邻高程点，车辆横向位置固定。"""

    X = 2387.07
    Y = -6.

    def __init__(self):
        from metacar.models import RoadInfo

        folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car" / "scenes"
                  / "lianxu5" / "SmartCar_Data" / "StreamingAssets" / "mapfile")

        def read(name):
            return json.loads((folder / name).read_bytes())

        points = [SimpleNamespace(**p) for p in read("tpoint")]
        if math.hypot(points[13].x - self.X, points[13].y - self.Y) > 1.:
            raise ValueError("本机地图的驻车点已变更，不能沿用日志起点")
        route = [SimpleNamespace(**p) for p in read("route")]
        scenes = [SimpleNamespace(name=name, start_point=points[k], end_point=points[k+1])
                  for k, name in ((12, "上下坡驻车"), (14, "丁字路口通行"))]
        self.static = SimpleNamespace(route=route, sub_scenes=scenes,
                                      roads=[RoadInfo.model_validate(r) for r in read("mapd")])
        start = min(range(len(route)), key=lambda i: math.hypot(route[i].x - self.X, route[i].y - self.Y))
        self.slope = route[start-3:start+100]
        self.xs = [p.x for p in self.slope]
        if any(b <= a for a, b in zip(self.xs, self.xs[1:])):
            raise ValueError("坡顶路段不再沿 x 正向延伸")

    def elevation(self, distance):
        x = self.X + distance
        index = bisect.bisect_right(self.xs, x)
        a, b = self.slope[index-1:index+1]
        grade = (b.z - a.z) / (b.x - a.x)
        return a.z + grade * (x - a.x), grade

    def parked(self):
        dispatcher = ContinuousDispatcher(
            self.static, SimpleNamespace(length=4.814, width=2.18),
            cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5, hill_start=HILL_START,
        )
        state = VehicleState(self.X, self.Y, 0., 0., 0., 5.42, 4.814, 2.18)
        ego = SimpleNamespace(id=1, gear="DRIVE", speed=0., throttle=0., brake=.08)
        status = SimpleNamespace(sub_scene_name="上下坡驻车")
        message = SimpleNamespace(main_vehicle=ego, scene_status=status, obstacles=(), traffic_light_groups=())
        for i in range(7):
            if i == 3:
                ego.gear, ego.brake = "PARKING", 1.
            cmd = dispatcher.update(state, message, i*.05)
        if cmd.gear != "P":
            raise AssertionError("未进入 P 挡")
        status.sub_scene_name = "丁字路口通行"
        for i in range(13):
            cmd = dispatcher.update(state, message, i*.05)
            if cmd.throttle or cmd.brake > .10:
                raise AssertionError("P 挡未释放时的踏板异常")
        ego.gear = "DRIVE"
        return dispatcher, message


def replay_recovery():
    """强制输入 12/17 22:15 的实测后溜轨迹，检查控制器能否退出原来的长期保持。"""
    grade = .1806615776
    drive = SlopeDrive((grade, 0.), hill_start=HILL_START, resume_uphill=True)
    drive.hill_engaging = True
    t, peak, low = 0., 0., math.inf
    with (FIXTURES / "hill_rollback.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number = int(row["source_line"])
            t += float(row["dt"])
            retreat = float(row["retreat_m"])
            v = float(row["speed_mps"])
            oil = float(row["throttle_echo"])
            brake = float(row["brake_echo"])
            sample = Sample(t, round(2387.083 - retreat, 3), 0., -grade*retreat,
                            0., v, abs(v), Gear.D, oil, brake)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            if cmd.gear is not Gear.D or drive.fault:
                raise AssertionError(f"第 {number} 行丢失 D 挡或锁止")
            if number < 11550:
                peak = max(peak, cmd.brake)
            if 11641 <= number < 11676:
                low = min(low, cmd.throttle)
            if number >= 11676 and drive.rollback_retries >= 3 and cmd.throttle > 0.:
                if peak > .115 or not .017 <= low < math.inf or cmd.brake < .06:
                    raise AssertionError(f"防溜压力或重启油门异常 {peak=} {low=} {cmd=}")
                print(f"22:15 实测轨迹回放，首次防溜制动峰值 {peak:.4f}，松刹后最低油门 {low:.4f}，"
                      f"第 {number} 行重新给油。后续行驶由独立闭环验证。")
                return
    raise AssertionError("实测微溜下未解除连续后溜保持")


def run(case, clocks, scene=None):
    first_time, steps, velocities = clocks[case.clock]
    if scene:
        dispatcher, msg = scene.parked()
        transition = dispatcher.session.hill_transition
        drive = transition.drive
        if case.lead_speed_mps is not None:
            # 14:21 日志没有前车坐标，保持原来前方 12 m 的合成场景。
            # 14:52 用 D 挡首帧净距和前车速度构造匀速前车。此后净距随两车运动改变。
            from metacar.models import ObstacleType
            offset = 12. if case.lead_gap_m is None else case.lead_gap_m + (4.814 + 4.6) / 2
            lead = SimpleNamespace(id=2, type=ObstacleType.CAR, pos_x=scene.X+offset, pos_y=scene.Y,
                                   ori_z=0., vel_x=case.lead_speed_mps, vel_y=0., length=4.6, width=1.9)
            msg.obstacles = (lead,)
    else:
        drive = SlopeDrive((case.grade, 0.), hill_start=HILL_START)
    gas = deque([0.] * case.throttle_lag)
    brakes = deque([case.initial_brake] * case.brake_lag)
    torque = deque([0.] * case.torque_lag)
    t = x = speed = peak = previous = jump = farthest = rollback = max_hold = 0.
    flipped = interrupted = moving = reverse_catch = False
    released = first_power = None
    previous_throttle = previous_dt = 0.
    for i, dt in enumerate(itertools.cycle(steps)):
        throttle, brake = gas.popleft(), brakes.popleft()
        if i < case.first_oil_frame:
            throttle = 0.
        if case.rounded:
            throttle, brake = round(throttle, 3), round(brake, 3)
        # 控制器只看到带方向的速度回显及其幅值。模型真实速度只用于动力学和评估。
        echo = speed
        if t < case.shift_echo_s:
            # 将 D 挡初期、油门尚未生效时的纵速仅作为测量扰动叠加一次。
            # 新指令下的真实速度、里程、后溜与加速度均由下方动力学模型独立积分。
            echo = speed + velocities[i]
        elif case.coupling_s:
            # D 挡首帧 1.63 s，油门首次回显 1.87 s。回显和实际牵引力分开模拟。
            if t < .24 - 1e-6:
                throttle = 0.
            if t < case.coupling_s - 1e-6:
                echo = velocities[i] if t < .55 - 1e-6 else 0.
        elif case.creep_mps and abs(echo) < .08:
            # 重放实跑中正负交替的速度回显，实际位移独立由下方的带方向模型计算。
            echo = max(0., speed) + velocities[i % len(velocities)]
        elif abs(echo) < .08:
            echo = speed + .9 * case.noise * math.sin(2*i)
        if scene:
            z, grade = scene.elevation(x)
            if case.lead_speed_mps is not None:
                lead.pos_x = scene.X + offset + case.lead_speed_mps*t
            ego = msg.main_vehicle
            ego.speed, ego.throttle, ego.brake = echo, throttle, brake
            state = VehicleState(scene.X + x, scene.Y, 0., abs(echo), echo, z + .15, 4.814, 2.18,
                                 longitudinal_speed_mps=echo)
            cmd = dispatcher.update(state, msg, first_time + t)
            # 首个真实 D 挡回显才开始计时，不能把此前 P 挡等待或帧间断算进来。
            settle = HILL_START.gear_settle_s
            if HILL_START.direct_after_shift:
                if i == 0 and (cmd.gear != "D" or not 0. < cmd.throttle <= HILL_START.initial_throttle_max):
                    raise AssertionError(f"坡上换入 D 挡首帧未限幅给油 {case} {cmd}")
                if cmd.gear != "D":
                    raise AssertionError(f"坡起中途退出 D 挡 {case} {t=:.3f} {cmd}")
                if not moving and cmd.brake != 0. and not (case.torque_lag and rollback >= .004):
                    raise AssertionError(f"坡上直接起步前出现制动 {case} {t=:.3f} {cmd}")
            elif first_power is None:
                if cmd.gear != "D" or not .075 <= cmd.brake <= .10:
                    raise AssertionError(f"坡上换挡未持续保持制动 {case} {t=:.3f} {cmd}")
                if t > settle + .25:
                    raise AssertionError(f"坡起等待结束后仍无动力 {case} {t=:.3f} {cmd}")
                if cmd.throttle != 0.:
                    if t < settle - 1e-6 or cmd.throttle < 0.:
                        raise AssertionError(f"坡起未等挡位稳定就给油 {case} {t=:.3f} {cmd}")
                    first_power = t
            if first_power is not None and t - first_power < .15 and not moving:
                increase = cmd.throttle - previous_throttle
                if not -1e-6 <= increase <= HILL_START.preload_per_s * max(previous_dt, 1/30) + 1e-6:
                    raise AssertionError(f"坡起预加油变化异常 {case} {t=:.3f} {increase=:.5f} {cmd}")
            previous_throttle, previous_dt = cmd.throttle, dt
            if transition.released_at is not None and released is None:
                released = t
        else:
            grade = case.grade
            sample = Sample(t, x, 0., grade*x, 0., echo, abs(echo), Gear.D, throttle)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            if i == 0 and (cmd.throttle <= 0. or not .075 <= cmd.brake <= .10):
                raise AssertionError(f"纯 D 挡起步首帧的动力或保持制动异常 {case} {cmd}")
        gas.append(cmd.throttle)
        brakes.append(cmd.brake)
        if abs(echo) <= .10:
            max_hold = max(max_hold, cmd.brake)
        moving = moving or speed > .10
        if moving and cmd.throttle < .0001:
            # 额外轮端延迟测试允许防溜卸压及到达目标后的收油。原有无延迟测试保持严格。
            if not case.torque_lag or (drive.motion_established and speed < cmd.target_speed_mps - .20):
                interrupted = True

        # 带方向积分，静摩擦只在静止附近起效。保留负车速以测出后溜。
        gravity = 9.81*math.sin(math.atan(grade))
        torque.append(throttle)
        traction = case.power(speed)*torque.popleft()
        force = traction - gravity
        drag = case.brake_gain*brake + .15 + .065*abs(speed)
        free = speed + force*dt
        new_speed = math.copysign(max(0., abs(free) - drag*dt), free)
        if (abs(speed) < .001 or (case.creep_mps and speed <= 0.)) and 0 < force < drag + case.friction:
            new_speed = 0.
        if case.coupling_s and t < case.coupling_s - 1e-6:
            # 强制注入微溜，以便复现补压后迟到的驱动力。这个阶段的位移是输入假设。
            new_speed = -.0245
        elif case.creep_mps and speed <= 0. and new_speed <= 0.:
            # 常规微溜随牵引力增加而减小。极端扰动持续强制后退，直到车辆真正能向前走。
            balance = gravity + drag + case.friction
            ratio = 1. if case.forced_creep else max(0., 1. - traction / balance)
            new_speed = min(new_speed, -case.creep_mps * ratio)
        accel = (new_speed - speed) / dt
        peak = max(peak, abs(accel))
        jump = max(jump, abs(accel - previous))
        if accel * previous < 0 and min(abs(accel), abs(previous)) > 1.:
            if case.torque_lag and speed < 0. and accel > 0.:
                # 轮端由零突然接入时可能由后滑变为制止后滑，单独统计，峰值照常检查。
                reverse_catch = True
            else:
                flipped = True
        previous, speed = accel, new_speed
        t += dt
        x += speed*dt
        farthest = max(farthest, x)
        rollback = max(rollback, farthest - x)
        finished = (released is not None and t >= released + 1.) if scene else x >= 3.
        if finished or drive.fault or t >= (33. if scene else 10.):
            break
    if (not finished or drive.fault or peak >= 5. or flipped or interrupted or max_hold > .10):
        raise AssertionError(f"{case} {t=:.2f} {x=:.3f} {peak=:.3f} {rollback=:.4f} "
                             f"{flipped=} {interrupted=} {max_hold=:.3f} {drive.fault=}")
    return t, peak, rollback, jump, max_hold, reverse_catch


def report(title, cases, clocks, scene=None, *, diagnostic=False):
    data = [run(case, clocks, scene) for case in cases]
    times, peaks, rollbacks, jumps, holds, catches = zip(*data)
    beyond = sum(r > .01 for r in rollbacks)
    # 常规回归严格检查 1 cm。额外施加的扰动单独报告，仍须完成起步和加速度检查。
    if beyond and not diagnostic:
        raise AssertionError(f"{title} 有 {beyond} 组后溜超过 1 cm，最大 {max(rollbacks):.4f} m")
    print(f"{title} {len(data)} 组完成，{beyond} 组后溜超过 1 cm，用时中位数 {statistics.median(times):.2f} s，"
          f"加速度绝对值峰值 {max(peaks):.3f} m/s²，最大后溜 {max(rollbacks):.4f} m，"
          f"帧间最大变化量中位数 {statistics.median(jumps):.3f} m/s²，近零速最大刹车 {max(holds):.4f}")
    if any(catches):
        print(f"  其中 {sum(catches)} 组轮端动力接入时后滑加速度变号，已计入峰值。")


def observed_drive(filename="hill_crest.csv"):
    """从驻车后 D 挡首帧起，读取实跑样本。航向用弧度，纵速以车头方向为正。"""
    with (FIXTURES / filename).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield SimpleNamespace(**{name: float(value) for name, value in row.items()})


def replay_pedals():
    """固定历史运动状态，比较控制指令。不能用旧车速计算新算法的加速度。"""
    frames = [r for r in observed_drive() if r.t <= 5.]
    grade = .1806615776
    drive = SlopeDrive((grade, 0.), hill_start=HILL_START)
    new = []
    for r in frames:
        sample = Sample(r.t, r.x, r.y, grade * (r.x - frames[0].x), r.heading, r.vx, abs(r.vx), Gear.D, r.echo)
        cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
        if not cmd.throttle or drive.fault:
            raise AssertionError(f"坡起重放中断 {r.t=} {cmd}")
        new.append(cmd)

    def changes(commands):
        pairs = list(zip(commands, commands[1:]))
        return (max(abs(a.throttle - b.throttle) for a, b in pairs),
                max(abs(a.brake - b.brake) for a, b in pairs),
                sum(abs(a.throttle - b.throttle) for a, b in pairs))

    old_steps, steps = changes(frames), changes(new)
    if steps[0] > .0011 or steps[1] > .0071 or steps[2] >= old_steps[2] / 2:
        raise AssertionError(f"坡起踏板变化过快 {old_steps=} {steps=}")
    print(f"坡起实跑轨迹重放 {len(new)} 帧，最大相邻油门变化 {old_steps[0]:.4f} → {steps[0]:.4f}，"
          f"刹车 {old_steps[1]:.4f} → {steps[1]:.4f}，油门累计变化 {old_steps[2]:.4f} → {steps[2]:.4f}")


def replay_crest(scene):
    """重放实跑至急刹前。原日志没有障碍物坐标，按持续帧数注入一个合成切入目标。"""
    from metacar.models import ObstacleType

    dispatcher, msg = scene.parked()
    ego = msg.main_vehicle
    frames = list(observed_drive())
    start = next(i for i, r in enumerate(frames) if r.emergency)
    count = sum(1 for r in frames if r.emergency)
    if count != 7 or not all(r.emergency for r in frames[start:start+count]):
        raise AssertionError("坡顶回归样本的紧急制动区间已变更")

    def update(r, v, x, t):
        z, _ = scene.elevation(x - scene.X)
        ego.speed, ego.throttle, ego.brake = v, r.echo, r.brake_echo
        state = VehicleState(x, r.y, r.heading, abs(v), v, z + .15, 4.814, 2.18,
                             longitudinal_speed_mps=v)
        return dispatcher.update(state, msg, t)

    # 旧日志的油门从 D 挡首帧就已下发。仅带刹等待模式需要补足静止等待时间。
    pause = 0 if HILL_START.direct_after_shift else math.ceil(HILL_START.gear_settle_s * 30) + 1
    for i in range(pause):
        update(frames[0], 0., frames[0].x, frames[0].t + i / 30)
    initial = None
    pending = deque([(frames[0].echo, frames[0].brake_echo)] * 2)
    for r in frames[:start]:
        # 直接起步时不能把旧控制器持续带刹的回显喂给新策略。只重放位姿、速度，
        # 踏板由本次控制指令延迟两帧反馈，队列跨过切入时刻保持连续。
        if HILL_START.direct_after_shift:
            r.echo, r.brake_echo = pending.popleft()
        cmd = update(r, r.vx, r.x, r.t + pause / 30)
        if HILL_START.direct_after_shift:
            pending.append((cmd.throttle, cmd.brake))
        if initial is None:
            if HILL_START.direct_after_shift and (cmd.brake or not 0. < cmd.throttle <= HILL_START.initial_throttle_max):
                raise AssertionError(f"坡顶重放未从直接起步开始 {cmd}")
            initial = cmd.remaining_m
        if r.t >= 3. and dispatcher.session.hill_transition.released_at is None:
            if cmd.brake > .001 or cmd.throttle <= 0.:
                raise AssertionError(f"坡中无障碍巡航意外切刹 {r.t=} {cmd}")
    progress = initial - cmd.remaining_m
    if abs(progress - (r.x - frames[0].x)) > 1. or dispatcher.session.hill_transition.released_at is None:
        raise AssertionError(f"坡后接续进度或交接异常 {progress=}")

    # 从危险发生时的实际位置、速度开始闭环，给制动设置两帧延迟。
    r = frames[start]
    x, v, dt = r.x, r.vx, 1/30
    if not HILL_START.direct_after_shift:
        pending = deque([(r.echo, r.brake_echo)] * 2)
    peak = max_brake = 0.
    for i in range(count + 30):
        msg.obstacles = ()
        if i < count:
            msg.obstacles = (SimpleNamespace(id=2, type=ObstacleType.CAR, pos_x=r.x+2., pos_y=r.y+3.4-2.*i*dt,
                                             vel_x=0., vel_y=-2., ori_z=0., length=4.6, width=1.9),)
        r.echo, r.brake_echo = pending.popleft()
        cmd = update(r, v, x, r.t + pause / 30 + i*dt)
        if i < count and (cmd.throttle > 0 or cmd.brake <= 0):
            raise AssertionError(f"切入时未制动 {cmd}")
        if i >= count and cmd.brake > .001:
            raise AssertionError(f"冲突解除后仍在制动 {cmd}")
        pending.append((cmd.throttle, cmd.brake))
        accel = 80.*r.echo - 55.*r.brake_echo - .15
        peak = max(peak, abs(accel))
        max_brake = max(max_brake, cmd.brake)
        v += dt*accel
        x += dt*v
        if i >= count and cmd.throttle > 0:
            break
    if v <= 0. or peak >= 5. or not cmd.throttle:
        raise AssertionError(f"坡顶制动释放失败 {v=} {peak=} {cmd}")
    print(f"坡后接续进度 {progress:.2f} m，模拟切入 {count} 帧，最大刹车 {max_brake:.4f}，"
          f"模拟加速度绝对值峰值 {peak:.2f} m/s²，恢复油门时车速 {v*3.6:.1f} km/h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", action="store_true", help="再读本机地图，运行至坡顶交接后 1 秒")
    parser.add_argument("--stress", action="store_true", help="扩展微溜压力测试，单列超出 1 cm 的组数")
    parser.add_argument("--pulse", action="store_true", help="单独运行松刹后间歇牵引敏感性测试")
    parser.add_argument("--pulse-long", action="store_true", help="延长到 12 轮间歇牵引与 8 m 里程")
    parser.add_argument("--pulse-gain", type=float, nargs="+", default=None, help="指定一组或多组脉冲峰值增益")
    parser.add_argument("--pulse-detail", action="store_true", help="列出每组的峰值帧、踏板和进展")
    parser.add_argument("--shifts", nargs="?", const="", metavar="日志",
                        help="核查换挡前后纵向差分和 D 挡起步等待，默认读取最新日志")
    args = parser.parse_args()
    if args.shifts is not None:
        try:
            diagnose_shifts(args.shifts)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        if not (args.map or args.stress or args.pulse or args.pulse_long or args.pulse_gain or args.pulse_detail):
            sys.exit(0)
    print("坡道起步参数", HILL_START)
    if args.pulse or args.pulse_long or args.pulse_gain or args.pulse_detail:
        gains = args.pulse_gain or (500., 550., 610.)
        if any(not math.isfinite(g) or g <= 0 for g in gains):
            parser.error("脉冲增益应为正的有限数")
        report_pulses(gains, args.pulse_detail, long_run=args.pulse_long)
        if not args.map and not args.stress:
            sys.exit(0)
    replay_pedals()
    clocks = [frame_times(run_id) for run_id in ("1213_2013", "1213_2335", "1214_1014")]
    report("三米起步", launch_cases(), clocks)
    report("延迟与阻力变化", stress_cases(), clocks)
    report("实跑回显与微溜", drift_cases(False), clocks)
    report("持续强制后退压力测试", drift_cases(True), clocks, diagnostic=True)
    if args.stress:
        clocks.append(frame_times("1214_1100"))
        report("延迟起动与高增益（强制微溜）", coupling_cases(), clocks, diagnostic=True)
        report("扩展微溜压力测试", extended_drift_cases(False), clocks, diagnostic=True)
        report("扩展强制后退压力测试", extended_drift_cases(True), clocks, diagnostic=True)
    if args.map:
        scene = Scene5()
        replay_crest(scene)
        for rounded in (False, True):
            cases = (Case(.181, gain, lag, lag, clock, .45, .05, rounded=rounded)
                     for gain in (120, 160, 240, 300) for lag, clock in ((1, 0), (2, 1), (4, 1)))
            report("场景 5 三位小数踏板" if rounded else "场景 5 原精度踏板", cases, clocks, scene)
        if args.stress:
            # 使用 14:21 场次的帧间隔和换挡纵速。模型的加速度单独由动力学积分计算。
            clock = frame_times("1214_1421")
            cases = (Case(.181, gain, lag, lag, 0, .45, .05, coupling_s=delay,
                          creep_mps=.0245 if not delay else 0., lead_speed_mps=5.)
                     for gain, lag in ((160, 3), (300, 4)) for delay in (0., .40, .55))
            report("场景 5 14:21 换挡扰动、模拟前车及微溜", cases, [clock], scene, diagnostic=True)
            clock = frame_times("1214_1452")
            # 14:52:27 日志第 11627–11634 行。D 挡开始于 2.47 s，此后 8 帧无油门。
            cases = (Case(.181, gain, lag, lag, 0, .45, rounded=rounded,
                          shift_echo_s=sum(clock[1][:8]), lead_gap_m=27.81, lead_speed_mps=10.02)
                     for gain, lag in ((120, 1), (160, 3), (300, 4)) for rounded in (False, True))
            report("场景 5 14:52 换挡纵速扰动及前车驶离", cases, [clock], scene)
            clock = frame_times("1216_1351")
            # 12/16 第 11554~11560 行从 D 挡到首次正油门回显相隔 6 帧。
            # 轮端再滞后 1~3 帧是假设。真实记录的后溜轨迹另在 test_hill_regression 中检查。
            cases = (Case(.181, gain, 6, 6, 0, .45, rounded=True, torque_lag=extra,
                          shift_echo_s=sum(clock[1][:6]), lead_gap_m=23.20, lead_speed_mps=9.99)
                     for gain in (120, 160, 240, 300) for extra in (1, 2, 3))
            report("场景 5 12/16 换挡扰动和轮端延迟", cases, [clock], scene, diagnostic=True)
            clock = frame_times("1217_2045")
            # 12/17 第 11546~11552 行。保留原 6 帧动力迟滞，假设 P 挡已提前松开服务制动。
            # 轮端额外 1~3 帧延迟是假设。零初压时可能需要先防溜恢复，单独报告后退量。
            cases = (Case(.181, gain, 6, 6, 0, .45, rounded=True, torque_lag=extra, initial_brake=0.,
                          shift_echo_s=sum(clock[1][:6]), lead_gap_m=23.20, lead_speed_mps=9.99)
                     for gain in (120, 160, 240, 300) for extra in (1, 2, 3))
            report("场景 5 12/17 零制动换挡和轮端延迟", cases, [clock], scene, diagnostic=True)
            if HILL_START.direct_after_shift and HILL_START.launch_throttle is not None:
                replay_recovery()
            clock = frame_times("1217_2215")
            # 22:15 第 11510~11524 行。前两帧仍有制动，首个油门回显晚 7 帧，
            # 撤油回显只晚 2 帧。实测纵速已包含自由下滑，不能再叠加到积分速度。
            cases = (Case(.181, gain, 2, 2, 0, .45, rounded=True, torque_lag=extra,
                          first_oil_frame=7, lead_gap_m=26.4, lead_speed_mps=9.99)
                     for gain in (95, 120, 160, 240, 300) for extra in (6, 9))
            report("场景 5 12/17 22:15 首脚延迟及防溜重启", cases, [clock], scene, diagnostic=True)
