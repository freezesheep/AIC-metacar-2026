"""连续场景 5 离线回归，需本机地图。直接运行本文件，不连接平台。

坡起固定历史位姿，比较指令变化。下坡用日志覆盖的高速区间，航向、位置闭环积分。
路口转向负载、踏板增益、起步阻力和响应延迟均为测试假设，不能用来推断平台得分。
"""

import itertools
import math
from collections import deque

from 坡道起步回归 import Scene5, VehicleState, SlopeDrive, Sample, Gear, observed_drive
from aic_algo.core.curve_planning import LaneEdges
from aic_algo.core.geometry import STEERING_SPEED_LOSS
from aic_algo.tasks.junction.controller import JunctionController


def replay_roll():
    # 12/14 11:27 松刹至稳定滚动的 7.5 s 内采样。
    frames = list(observed_drive("hill_roll.csv"))
    grade = .1806615776
    drive = SlopeDrive((grade, 0.))
    old, new = [], []
    for r in frames:
        if r.t > 7.5:
            break
        sample = Sample(r.t, r.x, r.y, grade * (r.x - frames[0].x), r.heading,
                        r.vx, abs(r.vx), Gear.D, r.echo)
        cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
        if drive.fault or cmd.throttle <= 0. or cmd.brake > .10:
            raise AssertionError((r.t, cmd))
        if 2.75 <= r.t < 6.50:  # 日志中松刹完成至实速波动收敛
            old.append(r.throttle)
            new.append(cmd.throttle)

    def variation(pedals):
        return sum(abs(a - b) for a, b in zip(pedals, pedals[1:]))

    if not new or variation(new) > .5 * variation(old):
        raise AssertionError("松刹后仍在频繁收油和补油")
    print(f"坡起松刹后 {len(new)} 帧，固定历史速度重放，油门累计变化 "
          f"{variation(old):.4f} → {variation(new):.4f}")


def downhill(controller, edges, lag, gain, speed):
    """从交接点前 17 m 跟踪到下坡结束，检验全车矩形到地图边线的净距。"""
    x, y, yaw, rate = 2514., -6.11, 0., 0.
    pending = deque([0.] * lag)
    p = controller.path.project(x, y)
    controller.steering = 0.
    gap = math.inf
    peak = lateral = 0.
    dt = 1 / 30
    for _ in range(600):
        p = controller.path.project(x, y, p.station_m)
        state = VehicleState(x, y, yaw, speed, speed, 0., 4.814, 2.18, yaw)
        steer = controller._steering_control(state, p, speed, dt)
        peak = max(peak, abs(steer))
        lateral = max(lateral, abs(p.lateral_m))
        gap = min(gap, edges.body_clearance(x, y, yaw, 2.407, 1.09))
        if x >= 2660. or gap <= 0.:
            break
        pending.append(steer)
        curvature = -math.tan(.70 * pending.popleft()) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
        rate += (speed * gain * curvature - rate) * -math.expm1(-dt / .075)
        yaw += rate * dt
        x, y = x + speed * math.cos(yaw) * dt, y + speed * math.sin(yaw) * dt
    if x < 2660. or not 0. < gap < math.inf or peak >= .35:
        raise AssertionError((lag, gain, speed, x, gap, peak))
    return lateral, peak, gap


def turn(base, gain, lag, resistance=0., threshold=0.):
    """分别从实跑弯前和停滞位置出发。起步阈值只在真正静止时生效。"""
    c = JunctionController(base.path, base.settings, curve_plan=base.curve_plan)
    if threshold:
        x, y, yaw = 2994.12, -12.45, math.radians(-71.5)
        speed, initial, c.steering = 0., .0044, .207
    else:
        x, y, yaw = 2981.86, -5.91, math.radians(-2.1)
        speed, initial, c.steering = 3.17, .0376, .01
    c.tracker.resync(initial, speed)
    c.tracker.standing_start = None
    c.tracker.low_speed_control_active = bool(threshold)
    c.tracker.stall_time = .30 if threshold else 0.
    c.last_speed = c.tracker.previous_rolling_speed = speed
    travel = yaw
    pending = deque([(round(initial, 3), 0., c.steering)] * lag)
    min_speed = speed
    peak = 0.
    dt = 1 / 30
    for i in range(600):
        u, b, steer = pending.popleft()
        state = VehicleState(x, y, yaw, speed, speed, 0., 4.814, 2.18, travel)
        cmd = c.update(state, i * dt, dt, (), gear_echo="D", brake_echo=b, throttle_echo=u)
        pending.append((round(cmd.throttle, 3), round(cmd.brake, 3), cmd.steering))
        if threshold:
            load = .26 + .55 * abs(steer)
        else:
            load = .28 + resistance * steer**2 * min(1., speed / 1.9)
        accel = gain * u - 45. * b - load
        if not speed and u < threshold:
            accel = 0.
        speed = max(0., speed + accel * dt)
        min_speed = min(min_speed, speed)
        peak = max(peak, abs(accel))
        curvature = -math.tan(.70 * steer) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
        yaw += curvature * speed * dt
        travel = yaw + math.atan(1.3 * curvature)
        x, y = x + speed * math.cos(travel) * dt, y + speed * math.sin(travel) * dt
        if y < (-14.45 if threshold else -20.):
            if peak >= 5. or (not threshold and min_speed < .1):
                raise AssertionError((gain, lag, resistance, threshold, min_speed, peak))
            return min_speed, peak, (i + 1) * dt
    raise AssertionError((gain, lag, resistance, threshold, x, y))


if __name__ == "__main__":
    replay_roll()
    scene = Scene5()
    dispatcher, _ = scene.parked()
    controller = dispatcher.session.adapter.controller
    if dispatcher.session.hill_transition.plan is not controller.curve_plan:
        raise AssertionError("坡后与路口没有共用参考线")
    borders = LaneEdges(scene.static.roads, longitudinal_only=True)
    road = [downhill(controller, borders, lag, response, speed)
            for lag, response, speed in itertools.product((1, 2, 3), (.6, .8, 1.), (14., 15.3, 16.4))]
    print(f"下坡 {len(road)} 组，最大横偏 {max(v[0] for v in road):.3f} m，最大转向 "
          f"{max(v[1] for v in road):.3f}，车身最小净距 {min(v[2] for v in road):.3f} m")
    turns = [turn(controller, gain, lag, resistance)
             for gain, lag, resistance in itertools.product((9., 13., 20.), (1, 3), (2.1, 2.6, 3.))]
    print(f"带速转弯 {len(turns)} 组，最低车速 {3.6 * min(v[0] for v in turns):.2f} km/h，"
          f"加速度绝对值峰值 {max(v[1] for v in turns):.2f} m/s²")
    restarts = [turn(controller, gain, lag, threshold=threshold)
                for gain, lag, threshold in itertools.product((90., 200., 340.), (2, 5), (.008, .010, .012))]
    print(f"带舵再起步 {len(restarts)} 组，前进约 2 m 最长 {max(v[2] for v in restarts):.2f} s，"
          f"加速度绝对值峰值 {max(v[1] for v in restarts):.2f} m/s²")
