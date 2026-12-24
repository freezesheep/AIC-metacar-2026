"""按本轮四路视觉和前方巡检路线预测银车交会。仿真时间单位为秒。"""
from __future__ import annotations

import math

from zone_approach import local_xy
from zone_route import CRUISE

LOOK_S = 3.6
CLEAR_S = .85
MAX_WAIT_S = 15.
APPROACH_M = 15.
CAUTION_MPS = 1.05
HISTORY_MPS = 1.85   # 首弯前只剩历史来车记录时的观察速度


class EntryCrossing:
    """入口水马标出两道车流之间的等候区。沿入口直道量距，车流方向由本轮观测确认。"""
    def __init__(self, origin, marker):
        self.origin = origin
        self.stop_m = marker + 1.25
        self.channel_m = marker + 8.
        self.approach = {}
        self.stopping = False
        self.passed = False

    @classmethod
    def locate(cls, planner, fixed):
        if planner.progress_m > 7.:
            return None
        dx, dy = planner.direction[0]
        origin = (*planner.point_at(0.), -math.degrees(math.atan2(dy, dx)))
        for obj in fixed:
            if obj["kind"] != "水马" or obj.get("votes", 0) < 3:
                continue
            x, y = local_xy(*obj["xy"], origin)
            # 限于入口旁的水马，不把挡在直道上的障碍或场内水马当成等候标志。
            if 9.5 <= x <= 11.8 and 2.3 <= abs(y) <= 3.3:
                return cls(origin, x)
        return None

    def hold(self, t, pose, car, moving):
        if self.passed:
            return False
        for obj in moving:
            if obj.get("predicted") or obj["state"] != "moving" or not obj.get("velocity"):
                continue
            x, y = local_xy(*obj["xy"], self.origin)
            vx, vy = local_xy(*obj["velocity"], (0., 0., self.origin[2]))
            if abs(x-self.channel_m) > 2.5 or abs(vy) < max(1.5, abs(vx)):
                continue
            # 相机交接可能换跟踪号。按横穿方向核对先到达、后离开，预测点不能解除等待。
            sign = 1 if vy > 0 else -1
            if -16. <= sign*y <= 2.:
                self.approach[sign] = t
            if sign*y >= 4.5 and t-self.approach.get(sign, -math.inf) <= 4.:
                self.passed = True
                return False
        distance = self.stop_m-local_xy(*pose[:2], self.origin)[0]
        v = max(0., car.speed)
        # 减速后制动距离会缩短，已经触发的停车必须保持到实测横穿结束。
        self.stopping = self.stopping or distance <= .15+.22*v+v*v/8.
        return self.stopping


def approaching_bend(planner, distance=APPROACH_M):
    """用前方路径的切向变化提前降速，不能等主车已经开始转弯。"""
    start = planner.progress_m
    a = planner.point_at(start)
    b = planner.point_at(start+.6)
    c = planner.point_at(min(planner.length_m, start+distance))
    d = planner.point_at(min(planner.length_m, start+distance)+.6)
    return abs(math.remainder(math.atan2(d[1]-c[1], d[0]-c[0]) -
                              math.atan2(b[1]-a[1], b[0]-a[0]), math.tau)) > .15


def conflict(obj, pose, planner, car):
    """返回潜在交会的时间。沿路线检查慢行与恢复巡检两种速度，避免直线外推切弯。"""
    xy, velocity = obj["xy"], obj["velocity"]
    x, y = local_xy(*xy, pose)
    if velocity and obj.get("distant") and -14. < x < 10. and 11. < abs(y) < 26.:
        fwd, side = local_xy(*velocity, (0., 0., pose[2]))
        # 远车沿场边同向超越，可能在弯前被停放车辆遮住再横向驶入。
        # 此时尚未占用侧向通道，先在弯外等候，不能只按当前直线外推。
        bend = planner.point_at(min(planner.length_m, planner.progress_m+APPROACH_M))
        # 只为转弯同侧的远车预留时间。其他方向仍按下方实际交会距离预测。
        if (fwd > max(3., 1.5*car.speed) and abs(side) < .6*fwd and approaching_bend(planner)
                and y*local_xy(*bend, pose)[1] > 0):
            return LOOK_S
    if x < -car.length/2:
        return None
    if not velocity:
        # 初次出现或短时失去测速，近处直接让行，较远时留给多帧确认。
        return 0. if -.5 <= x <= 8. and abs(y) <= 5. else None
    vx, vy = velocity
    forward, lateral = local_xy(vx, vy, (0., 0., pose[2]))
    if x < 0 and forward > 0 and abs(y) > 3.:
        return None  # 从侧后方同向超越，不能停在车道内
    closing = x*forward+y*lateral < 0
    # 侧向来车在较远时深度误差会明显污染横向分量，同时检查穿过前方的时间。
    crossing: float | None = None
    if y*lateral < 0 and abs(lateral) >= 1.3 and abs(lateral) > abs(forward):
        dt = -y/lateral
        if 0 <= dt <= LOOK_S and -.5 <= x <= 5.+(CRUISE+.05)*dt and abs(forward*dt) < 9.:
            crossing = dt
    if not closing and (x <= 0 or abs(y) > 5.) and crossing is None:
        return None
    radius = .5*math.hypot(car.length, car.width)+2.8
    best, when = math.inf, 0.
    for i in range(16):
        dt = LOOK_S*i/15
        other = xy[0]+vx*dt, xy[1]+vy*dt
        for speed in (max(.4, car.speed), CRUISE):
            station = min(planner.length_m, planner.progress_m+speed*dt)
            distance = math.dist(other, planner.point_at(station))
            if distance < best:
                best, when = distance, dt
    # 侧方快车已经超过主车，最近点就是当前帧。限于同向且横向间隔
    # 始终足够的情况，避免把刚超完车的车尾误当成前方挡路车辆。
    if (not closing and when == 0. and forward > max(3., car.speed)
            and abs(y)-abs(lateral)*LOOK_S > car.width+1.):
        return None
    if best <= radius + (.8 if closing else 0.):
        if crossing is not None and crossing > when:
            return crossing
        return when
    return crossing


class Traffic:
    """让行只使用 D 挡制动。持续不明的风险交给上层保护停车。"""
    def __init__(self):
        self.wait_since = None
        self.until = self.last_risk = self.caution_until = self.last_motion = -math.inf
        self.cautious = False
        self.caution_mps = CAUTION_MPS
        self.entered_turn = False
        self.events = []
        self.watch = None
        self.risk_frames = set()
        self.entry = None

    @property
    def waiting(self):
        return self.wait_since is not None

    def update(self, t, pose, planner, car, vision):
        if self.entry is None:
            self.entry = EntryCrossing.locate(planner, getattr(vision, "fixed", ()))
        hold = self.entry is not None and self.entry.hold(t, pose, car, vision.moving)
        threats = []
        for obj in vision.moving:
            x, y = local_xy(*obj["xy"], pose)
            approaching = False
            if obj["velocity"]:
                vx, vy = local_xy(*obj["velocity"], (0., 0., pose[2]))
                approaching = x*vx+y*vy < 0
            if obj["state"] == "moving" and approaching:
                self.last_motion = t
            if -.5 < x < 15. and abs(y) < 17. and (approaching or not obj["velocity"]):
                self.caution_until = t+.8
            dt = conflict(obj, pose, planner, car)
            if self.waiting and obj["velocity"] and -1. <= x < 13.:
                # 车停住后交会点可能移到车头数米外。仍需等横穿的银车车尾离开。
                forward, side = local_xy(*obj["velocity"], (0., 0., pose[2]))
                if abs(side) > max(1.3, abs(forward)):
                    if 0 <= -y/side <= LOOK_S:
                        dt = max(dt or 0., -y/side)
                    elif abs(y) < 4.5:
                        dt = max(dt or 0., 0.)
            if dt is not None:
                threats.append((dt, obj))
        # 无关相机画面变化，不能解除另一相机仍停留在危险帧上的等待。
        self.risk_frames.intersection_update(vision.visible_frames)
        for _, obj in threats:
            self.risk_frames.update(obj.get("frames", ()))
        clipped = 0 in vision.clipped or (self.waiting and bool(vision.clipped))
        if threats or clipped or hold:
            if not self.waiting:
                self.wait_since = t
                self.watch = "入口内侧通道" if hold else threats[0][1]["id"] if threats else "前视截断"
                self.events.append(dict(action="让行", time_s=t, xy=pose[:2], target=self.watch,
                                        progress_m=planner.progress_m,
                                        vehicles=[o for _, o in threats]))
            self.last_risk = t
            # 短暂出画不等于通过。至少等过预测交会时刻，再确认四路画面已刷新。
            self.until = max(self.until, t+max((dt for dt, _ in threats), default=0.)+.45)
        elif self.waiting and t >= self.until and t-self.last_risk >= CLEAR_S:
            if not self.risk_frames and vision.changed_s > self.last_risk and t-vision.fresh_s <= .25:
                self.events.append(dict(action="恢复", time_s=t, xy=pose[:2], target=self.watch,
                                        progress_m=planner.progress_m, wait_s=round(t-self.wait_since, 3)))
                self.wait_since = self.watch = None
                self.last_motion = -math.inf
                self.cautious = True
                self.caution_until = t+1.2
        if self.waiting and t-self.wait_since >= MAX_WAIT_S:
            raise ValueError("银车让行超时，未确认通道恢复")
        # 入口直道上的远车可能被遮挡，允许提前观察。首次转向后只响应当前风险，
        # 两段圆弧之间的直线不能把历史限速再打开。
        self.entered_turn = self.entered_turn or approaching_bend(planner, 3.5)
        approach = (self.entry is not None and not self.entry.passed
                    and planner.progress_m >= self.entry.stop_m-2.5)
        history = not self.entered_turn and t-self.last_motion < 14. and approaching_bend(planner)
        slow = approach or t < self.caution_until or history
        # 仅历史记录触发观察且整段预测时间内没有新来车时，适当恢复速度。
        # 入口等候、刚恢复、近车、相机截断或画面未刷新时沿用低速限制。
        clear = (history and not approach and not self.waiting and t >= self.caution_until
                 and t-self.last_motion >= LOOK_S and not vision.moving and not vision.clipped
                 and t-min(vision.fresh_s, vision.changed_s) <= .25)
        self.caution_mps = HISTORY_MPS if clear else CAUTION_MPS
        if slow and not self.cautious and not self.waiting:
            self.events.append(dict(action="减速观察", time_s=t, xy=pose[:2], progress_m=planner.progress_m))
        self.cautious = slow
