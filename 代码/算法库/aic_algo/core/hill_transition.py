"""连续场景中从坡道驻车点到下个元素的接管。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

from ..tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive
from .curve_planning import CurvePlan, CurveSpeedSettings, SteeringResponse, smooth_reference
from .geometry import PolylinePath
from .lane_reference import straight_to_bend
from .longitudinal import ROAD_ROLLING_ACCEL_MPS2
from .model import Command

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ConnectionSettings(CurveSpeedSettings):
    lookahead_min_m: float = 2.2
    lookahead_max_m: float = 8.0
    lookahead_speed_gain_s: float = 0.65


@dataclass(frozen=True)
class HillDeparture:
    """仅包含静态几何，不复用坡度、踏板、路权或控制器状态。"""

    origin: tuple[float, float, float]
    connection: CurvePlan | None
    approach: CurvePlan | None
    span: float
    approach_road: str | None

    def locate(self, state, start) -> tuple[float, float] | None:
        """一次投影同时完成实际停车位姿校验和接续区间定位。"""
        x, y, yaw = self.origin
        if (math.hypot(state.x - x, state.y - y) > 0.75
                or math.cos(state.yaw_rad - yaw) < math.cos(math.radians(8.0))):
            return None
        gap = math.dist(start, (state.x, state.y))
        if self.connection is None:
            return (0.0, 0.0) if gap <= 3.0 else None
        if gap <= 3.0:
            return None
        return _approach_span(self.connection, state, start, self.span)


def _approach_span(plan, state, start, expected):
    here = plan.path.project(state.x, state.y)
    there = plan.path.project(*start)
    span = there.station_m - here.station_m
    if (here.distance_m > 1.0 or there.distance_m > 1.0 or span <= 0.0
            or abs(span - expected) > max(2.0, 0.05 * expected)
            or math.cos(here.heading_rad - state.yaw_rad) < 0.9):
        return None
    return here.station_m, there.station_m


def build_connection(route, here, there, roads, origin, length, width, cruise, lateral):
    """只在下一任务不能与坡后共用参考线时单独建接续段。"""
    raw = route.slice_stations_raw(here.station_m, min(route.length_m, there.station_m + 18.0))
    path = smooth_reference(raw, roads, width, vehicle_length_m=length, follow_lane_center=False)
    path = straight_to_bend(path, roads, width, length, origin, cruise)
    settings = _ConnectionSettings(
        cruise_speed_mps=cruise,
        curve_lateral_accel_mps2=1.2 if lateral is None else lateral or math.inf,
        target_drop_rate_mps2=1.2, target_rise_rate_mps2=ROAD_ROLLING_ACCEL_MPS2,
        wheelbase_m=2.7, wheel_angle_per_steer_rad=0.70, max_steering=0.95,
        steering_slew_per_s=2.0, smooth_curve_control=True,
    )
    return CurvePlan(path, settings, steering=SteeringResponse(settings), include_finish=False,
                     roads=roads, vehicle_size=(length, width))


def _local_gradient(points, state, previous_grade):
    """返回停车点局部坡度和可信的高程起点。跨元素的平均坡度可能严重偏小。"""
    fallback = math.tan(previous_grade)
    if not math.isfinite(fallback) or abs(fallback) > 0.55:
        fallback = 0.0
    if not points or not hasattr(points[0], "x"):
        return fallback, None
    i = min(range(len(points)), key=lambda j: math.hypot(points[j].x - state.x, points[j].y - state.y))
    p = points[i]
    if math.hypot(p.x - state.x, p.y - state.y) <= 3.0:
        for q in points[i+1:i+32]:
            dx, dy = q.x - p.x, q.y - p.y
            along = dx * math.cos(state.yaw_rad) + dy * math.sin(state.yaw_rad)
            if (3.0 <= along <= 10.0 and getattr(p, "z", None) is not None
                    and getattr(q, "z", None) is not None):
                gradient = (q.z - p.z) / along
                if 0.001 < abs(gradient) <= 0.55:
                    return gradient, i
                break
    return fallback, None


class HillTransition:
    """坡度稳定后交还踏板，抵达下个起点后交还转向。"""

    DESCENT_PREVIEW_S = 5.0
    DESCENT_COAST_S = 2.2
    DESCENT_RESPONSE_S = 0.85
    DESCENT_DECEL_MPS2 = 0.75
    DESCENT_RECOVERY_MPS2 = 0.70

    def __init__(self, ctx, state, previous_grade, departure: HillDeparture | None = None):
        self.route = getattr(ctx.static_data, "route", ()) or ()
        slope, self.grade_index = _local_gradient(self.route, state, previous_grade)
        self.drive = SlopeDrive((slope * math.cos(state.yaw_rad), slope * math.sin(state.yaw_rad)),
                                hill_start=ctx.extra.get("hill_start"), resume_uphill=True)
        # P 挡期间还没有 D 挡采样，首帧跟车仲裁也要能识别已确认的上坡。
        self.drive.grade_rad = math.atan(slope)
        self.cruise = (ctx.extra.get("cruise_speed_kmh") or 18.0) / 3.6
        self.descent_limit = math.inf
        self.descent_only = False
        self.steering = 0.0
        self.plan = None
        self.station = self.end = self.level_s = 0.0
        self.released_at = None
        self.blocked = False
        self.obstacle_limited = False
        self.drive_requested = False
        self.park_release_at = None
        self.backlog_clock = None
        self.last_wall = None
        self.fresh_frames = 0
        start = ctx.element.start
        bounds = departure.locate(state, start) if departure is not None else None
        self.preplanned = bounds is not None
        if self.preplanned and departure.connection is not None:
            self.plan = departure.connection
            self.station, self.end = bounds
            self.cruise = self.plan.cruise_mps
        elif math.dist(start, (state.x, state.y)) > 3.0:
            try:
                route = PolylinePath(ctx.route)
                here = route.project(state.x, state.y)
                there = route.project(*start)
                if (here.distance_m > 3.0 or there.distance_m > 4.0
                        or there.station_m <= here.station_m
                        or math.cos(here.heading_rad - state.yaw_rad) < 0.5):
                    raise ValueError("无法确认坡后接续路线方向或位置")
                self.plan = build_connection(
                    route, here, there, getattr(ctx.static_data, "roads", ()) or (),
                    (state.x, state.y, state.yaw_rad), state.length_m, state.width_m,
                    self.cruise, ctx.extra.get("curve_lateral_accel_mps2"),
                )
                self.end = self.plan.path.project(*start).station_m
            except ValueError as exc:
                self.blocked = True
                log.warning("坡后接续路线无效，保持制动：%s", exc)
        log.info("坡后接管 %s，局部坡度 %+.1f%%，接续路线 %.1f m，预规划%s",
                 ctx.element.name, slope * 100, self.end - self.station, "命中" if self.preplanned else "未命中")

    def use_approach(self, plan, state, start):
        """路口路径已包含接续段时，沿同一条车道参考线计算前后两段的转向。"""
        if self.plan is None or plan is None:
            return
        bounds = _approach_span(plan, state, start, self.end)
        if bounds is None:
            return
        self.plan = plan
        self.cruise = plan.cruise_mps
        self.station, self.end = bounds
        log.info("坡后至路口共用参考线，接续长度 %.1f m", self.end - self.station)

    def waiting_for_live_frame(self, gear, elapsed, wall, first_cost):
        """仅在首帧阻塞且仍处于 P 挡时消化积压，不推迟已挂 D 挡的动力。"""
        if gear not in ("P", "PARKING"):
            self.backlog_clock = None
            return False
        if first_cost >= 0.10:
            # 平台可能继续计时并积压旧帧，也可能在规划期间暂停计时。
            self.backlog_clock = wall - first_cost - elapsed
            self.last_wall = wall
            self.fresh_frames = 0
        if self.backlog_clock is None:
            return False
        # 回放旧帧期间本机也在前进。即使仿真时间跳过了规划耗时，仍可能落后数帧。
        lag = wall - elapsed - self.backlog_clock
        self.fresh_frames = self.fresh_frames + 1 if wall - self.last_wall >= 0.020 else 0
        self.last_wall = wall
        if lag <= 1.0 / 30.0 or self.fresh_frames >= 2:
            self.backlog_clock = None
            log.info("坡后积压结束，重新判断换挡与放行，元素时间 %.3f s", elapsed)
            return False
        return True

    def _preview_gradient(self, state):
        """按约 90 ms 的踏板延迟预看坡顶。偏离路线或高程不连续时沿用实测坡度。"""
        if self.grade_index is None or self.drive.grade_rad <= 0.0 or state.speed_mps <= 2.0:
            return None
        center = min(1.0, 0.09 * state.speed_mps)
        left, right = center - 0.45, center + 0.45
        ux, uy = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
        prev = z_left = None
        for i in range(max(0, self.grade_index - 2), min(len(self.route), self.grade_index + 16)):
            point = self.route[i]
            dx, dy = point.x - state.x, point.y - state.y
            along = dx * ux + dy * uy
            z = getattr(point, "z", None)
            if z is None or not math.isfinite(z) or abs(dx * uy - dy * ux) > 3.0:
                prev = z_left = None
                continue
            if along <= left:
                self.grade_index = i
            if prev is not None:
                s0, z0 = prev
                if 0.01 < along - s0 <= 5.0 and abs(z - z0) <= 0.55 * (along - s0):
                    gradient = (z - z0) / (along - s0)
                    if s0 <= left <= along:
                        z_left = z0 + gradient * (left - s0)
                    if z_left is not None and s0 <= right <= along:
                        return (z0 + gradient * (right - s0) - z_left) / (right - left)
                else:
                    z_left = None
            prev = along, z
        return None

    def _descent_speed(self, state):
        """下坡可能在下个起点之后。沿连续高程提前收油，用坡度和踏板响应时间留出速度余量。"""
        points = self.route
        if not points or not hasattr(points[0], "x"):
            return math.inf
        # 驻车点恰在平路时没有可用的起坡索引，交接后按当前位置重新定位一次。
        local = (range(len(points)) if self.grade_index is None else
                 range(max(0, self.grade_index - 3), min(len(points), self.grade_index + 30)))
        i = min(local, key=lambda j: math.hypot(points[j].x - state.x, points[j].y - state.y))
        self.grade_index = i
        start = points[i]
        dx, dy = start.x - state.x, start.y - state.y
        if math.hypot(dx, dy) > 3.0:
            return math.inf
        ux, uy = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
        distance = dx * ux + dy * uy
        horizon = max(15.0, self.cruise * self.DESCENT_PREVIEW_S)
        limit = math.inf
        span = 0.0
        # 在约 4 m 内取平均，避免高程量化、坡顶单点抖动放大为过陡的瞬时坡度。
        for j in range(i + 1, len(points)):
            p, q = points[j - 1], points[j]
            dx, dy = q.x - p.x, q.y - p.y
            ds = math.hypot(dx, dy)
            if (not 0.01 <= ds <= 6.0 or (j == i + 1 and dx * ux + dy * uy < 0.5 * ds)
                    or any(getattr(r, "z", None) is None or not math.isfinite(r.z) for r in (p, q))
                    or abs(q.z - p.z) > 0.55 * ds):
                break
            span += ds
            if span < 4.0:
                continue
            grade = (start.z - q.z) / span
            if grade >= 0.05:
                gravity = 9.81 * math.sin(math.atan(grade))
                reserve = min(0.18 * self.cruise, gravity * self.DESCENT_RESPONSE_S)
                coast = self.cruise * self.DESCENT_COAST_S
                speed_sq = (self.cruise - reserve)**2 + 2 * self.DESCENT_DECEL_MPS2 * max(0., distance - coast)
                limit = min(limit, self.cruise, math.sqrt(speed_sq))
            distance += span
            if distance >= horizon:
                break
            span, start = 0.0, q
        return limit

    def prepare(self, state, elapsed, dt, tracker, last_command, obstacles):
        """在下游计算踏板、判断升挡前约束车速，避免未实际发送的升挡占用次数。"""
        speed = abs(state.speed_mps)
        self.limit = math.inf
        if hasattr(tracker, "uphill_pedal_control"):
            tracker.uphill_pedal_control = False
        if self.plan is not None:
            path = self.plan.path
            p = path.project(state.x, state.y, self.station)
            self.station = p.station_m
            if p.distance_m > 3.0:
                self.blocked = True
            if self.station >= self.end - 0.5:
                self.plan = None
            else:
                self.limit = self.plan.speed_at(self.station, path.length_m - self.station, speed)[0]
                response = self.plan.steering
                target = response.track_command(self.plan, p, state.yaw_rad, speed, travel_yaw=state.travel_yaw_rad)
                if speed >= 0.10 and self.drive.body_direction > 0:
                    self.steering = response.smooth_command(target, self.steering, dt)

        if self.released_at is not None and tracker is not None:
            preview = self._descent_speed(state)
            if self.descent_limit < self.cruise:
                # 坡尾逐步恢复巡航，避免下坡最后几米尚在加速就重新给大油门。
                preview = min(preview, self.cruise, self.descent_limit + self.DESCENT_RECOVERY_MPS2 * dt)
            self.descent_limit = preview
            self.limit = min(self.limit, self.descent_limit)
            if self.plan is None and not self.blocked and math.isfinite(self.descent_limit):
                # 路口已接手转向、让行和前车判断。这里只保留下坡限速，不再按车头直线另判障碍物。
                self.descent_only = True
                tracker.speed_ceiling_mps = min(tracker.speed_ceiling_mps, self.limit)
                return True
            if self.descent_only:
                return False

        obstacle_limit = math.inf
        for other in obstacles:
            if self.plan is not None:
                obs = self.plan.path.project(other.x, other.y)
                ahead, lateral = obs.station_m - self.station, obs.distance_m
            else:
                dx, dy = other.x - state.x, other.y - state.y
                u, v = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
                ahead, lateral = dx*u + dy*v, abs(dy*u - dx*v)
                if ahead > 20.0:
                    continue
            if ahead <= 0.0 or lateral > (state.width_m + other.width_m) / 2 + 0.3:
                continue
            gap = ahead - (state.length_m + other.length_m) / 2
            obstacle_limit = min(obstacle_limit, math.sqrt(2.4 * max(0.0, gap - 5.5 - 0.35 * speed)))

        self.obstacle_limited = obstacle_limit <= min(4.3, self.limit)
        self.limit = min(self.limit, obstacle_limit)
        if self.blocked:
            self.limit = 0.0
        if self.released_at is None:
            moving = (self.drive.motion_established and self.drive.position_speed > 0.5
                      and speed > 0.7 and not self.drive.fault and self.drive.rollback_m < 0.01)
            self.level_s = self.level_s + dt if moving and abs(self.drive.grade_rad) < 0.035 else 0.0
            if self.level_s >= 0.35 and not self.blocked:
                self.released_at = elapsed
                self.release_speed = speed
                if tracker is not None:
                    if hasattr(tracker, "standing_start"):
                        tracker.standing_start = None
                    tracker.resync(last_command.throttle, speed)
                    tracker.ramped_target = tracker.last_target = speed
                log.info("坡后交还踏板，实速 %.1f km/h，距下一起点 %.1f m", speed * 3.6, self.end - self.station)
        if self.released_at is None:
            self.limit = min(self.limit, 4.3)
        else:
            ramp = self.release_speed + 0.45 + ROAD_ROLLING_ACCEL_MPS2 * (elapsed - self.released_at)
            if self.plan is None and ramp >= speed + 1.0 and not self.blocked:
                return False
            self.limit = min(self.limit, ramp)
        if tracker is not None:
            tracker.speed_ceiling_mps = min(tracker.speed_ceiling_mps, self.limit)
            self.limit = tracker.speed_ceiling_mps
            if hasattr(tracker, "uphill_pedal_control"):
                tracker.uphill_pedal_control = (
                    self.released_at is None and not self.blocked and not self.drive.fault
                    and self.drive.grade_rad > 0.0
                )
        return True

    def apply(self, command, state, elapsed, gear, ego, tracker):
        parked = gear in ("P", "PARKING")
        release_at, self.park_release_at = self.park_release_at, None
        if self.blocked:
            return Command(gear="P" if parked else "D", brake=0.0 if parked else 0.10,
                           phase="坡后路线无效保持", target_speed_mps=0.0)
        if self.drive.park_latched:
            return Command(gear="P", brake=0.10, phase="坡起溜车保护", target_speed_mps=0.0)
        if command.gear != "D" or command.done:
            return command
        if self.plan is not None:
            command.steering = self.steering
        speed = abs(state.speed_mps)
        target = min(self.limit, command.target_speed_mps if command.target_speed_mps is not None else self.limit)
        emergency = tracker is not None and tracker.emergency_braking
        # 车距、让行或制动仍要求停车时让 P 挡保持。跟车模式本身并不禁止起步。
        # 一旦请求过 D，滞后的 P 回显不能引发反向换挡。此后遇到停车要求走制动分支。
        if self.released_at is None and not self.drive_requested:
            if parked and (target <= 0.05 or emergency or command.brake > 0.001 or speed > 0.10):
                # 记录真实驻车，若下一帧平台已切到 D，沿用驻车后直接起步而非临停重启。
                self.drive.hill_engaging = True
                return replace(command, gear="P", throttle=0.0, brake=0.0, target_speed_mps=0.0,
                               phase="坡后保持P挡等待放行")
            self.drive_requested = True
        last = self.drive.last
        if (self.released_at is None and last is not None
                and (gear not in ("D", "DRIVE") or not 0.0 <= elapsed - last.t <= self.drive.MAX_FRAME_S)):
            # 挡位丢失或帧间隔过长时重新确认制动与动力，保留已有的溜车保护。
            previous = self.drive
            self.drive = SlopeDrive((previous.grade.gx, previous.grade.gy),
                                    hill_start=previous.hill_start, resume_uphill=True)
            self.drive.grade_rad = previous.grade_rad
            self.drive.fault = previous.fault
            self.drive.rollback_m = previous.rollback_m
            self.drive.max_rollback_m = previous.max_rollback_m
            self.drive.episode_rollback_m = previous.episode_rollback_m
            self.drive.rollback_retries = previous.rollback_retries
            self.drive.hill_recovering = previous.hill_recovering
            self.drive.recovering_rollback = previous.recovering_rollback
            self.level_s = 0.0
        # P 挡自带的 1.0 回显可能比挡位晚一帧消失。仅紧接着主动撤刹申请 D 的
        # 首帧可以直接给油。未知来源的制动、急停和真实停车要求仍保持联锁。
        brake_echo = getattr(ego, "brake", 0.0) or 0.0
        from_park = (release_at is not None and brake_echo >= 0.99
                     and 0.0 <= elapsed - release_at <= self.drive.MAX_FRAME_S
                     and gear in ("D", "DRIVE") and target > 0.05 and not emergency
                     and command.brake <= 0.001 and speed <= 0.10)
        parking_brake = self.drive.last is None and not from_park and brake_echo > 0.11
        if self.released_at is None and (gear not in ("D", "DRIVE") or parking_brake):
            # 仅实际驻车后切 D 使用直接起步。帧间断、临时丢失挡位不等于从 P 挡起步。
            if gear in ("P", "PARKING") or parking_brake:
                self.drive.hill_engaging = True
            if (self.drive.adaptive_launch and self.drive.grade_rad > 0.035 and target > 0.05
                    and not emergency and command.brake <= 0.001 and speed <= 0.10
                    and gear in ("P", "PARKING", "D", "DRIVE")):
                # 正常跟车时 stop_or_yield 也会置位，以实际制动和目标判断是否放行。
                # P 挡自身负责驻车，放行时不把 0.08 的制动排在第一脚油门前面。
                if parked and brake_echo >= 0.99:
                    self.park_release_at = elapsed
                return replace(command, throttle=0.0, brake=0.0, phase="坡起等待D挡及驻车释放",
                               target_speed_mps=target)
            return replace(command, throttle=0.0, brake=max(0.08, command.brake), phase="坡起等待D挡及驻车释放",
                           target_speed_mps=target)
        # 正常跟踪中的轻收油不能把坡道控制器切回停车状态。
        stop = target <= 0.0 or emergency or (command.target_speed_mps is None and command.brake > 0.001)
        if self.released_at is not None:
            if (speed > 5.0 and 0.0 < command.throttle < 0.5
                    and tracker is not None and not stop and command.brake <= 0.001):
                # 高速巡航的大油门按普通速度环逐帧退到零可能需要数秒。仅削减正扭矩，
                # 制动、避让及较低的路口目标仍由下游决定，速度环同步实发踏板。
                predicted = speed + 0.65 * max(0.0, tracker.accel_filtered)
                ceiling = max(0.0, 0.020 + 0.065 * (min(self.cruise, self.descent_limit) - predicted))
                if command.throttle > ceiling:
                    tracker.resync(ceiling, speed, keep_accel=True)
                    phase = "/下坡收油" if math.isfinite(self.descent_limit) else "/坡后收油"
                    return replace(command, throttle=ceiling, phase=command.phase + phase,
                                   target_speed_mps=target)
            if self.descent_only:
                return command
            if stop or (tracker is None and speed > target):
                return replace(command, throttle=0.0, brake=max(command.brake, 0.08 if stop else 0.03),
                               target_speed_mps=target)
            return command
        # 坡起制动回显与坡顶的小幅速度误差都可能令下游速度环给出轻刹。
        # 普通跟踪只接收其速度目标。让行、前车约束、明确制动及紧急停车仍有优先权。
        margin = min(0.60, max(0.20, 0.15 * target)) if self.drive.motion_established else 0.20
        uphill_tracking = (
            self.drive.grade_rad > 0.0 and target > 0.05 and speed <= target + margin
            and command.target_speed_mps is not None and command.brake <= 0.06
            and not self.obstacle_limited and command.bumper_gap_m is None
            and tracker is not None and not getattr(tracker, "stop_or_yield", False)
        )
        override = stop or (command.brake > 0.001 and not uphill_tracking)
        if override and (self.drive.hill_active or self.drive.hill_roll_origin is not None
                         or self.drive.hill_recovering or speed <= 0.10
                         or not self.drive.motion_established):
            # 制动优先期间不能在后台继续累积起步油门。
            stop = True
        if (self.drive.hill_recovering and not (self.drive.adaptive_launch and self.drive.recovering_rollback)
                and (getattr(ego, "brake", 0.0) or 0.0) > 0.11):
            # 紧急制动的高压回显可能落后于上游放行，等它退至正常保持压力再起步。
            # 自适应起步防溜时由恢复窗口检查回显，避免自身的制动把目标错误清零。
            stop = True
        sample = Sample(elapsed, state.x, state.y, state.z, state.yaw_rad,
                        state.longitudinal_speed, speed, Gear.D, getattr(ego, "throttle", None),
                        getattr(ego, "brake", None))
        pedals = self.drive.update(sample, 0.0 if stop else target, Gear.D,
                                   assist_uphill=True, assist_downhill=True,
                                   preview_gradient=self._preview_gradient(state))
        if self.drive.fault:
            return replace(command, gear=pedals.gear.value, throttle=0.0,
                           brake=max(command.brake, 0.10), phase=self.drive.fault, target_speed_mps=0.0)
        if self.drive.hill_recovering:
            phase = command.phase if override and command.phase else "坡后接管/" + pedals.phase
            return replace(command, throttle=0.0, brake=max(command.brake, pedals.brake),
                           target_speed_mps=0.0, phase=phase)
        if override:
            return replace(command, throttle=0.0, brake=max(command.brake, pedals.brake),
                           target_speed_mps=target)
        if uphill_tracking and command.brake > 0.001 and not self.drive.hill_active:
            # 下游轻刹未实际下发，不能留在其速度环里逐帧累加成一次强制动。
            tracker.resync(pedals.throttle, speed, keep_accel=True)
        return replace(command, throttle=pedals.throttle, brake=pedals.brake,
                       phase="坡后接管/" + pedals.phase, target_speed_mps=target)
