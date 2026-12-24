"""基于后轴的变前视跟踪，按实测加速度调整直路油门。"""

from metacar_multiagent import GearMode, VehicleControl

from core.world import cruise_speed, CFG, left


def hold():
    return VehicleControl(brake=1.0, gear=GearMode.PARKING)


def target_speed(distance, decel=CFG["decel"]):
    # v * 0.55 + v² / (2a) <= 可用距离。超过可用距离时禁止给油。
    delay = 0.55 * decel
    return max(0.0, (2 * decel * max(0, distance) + delay**2) ** 0.5 - delay)


def requires_stop(c, goal):
    """零目标含计划停车和紧急避险。后者随时中断换向减速。"""
    return c.hard_brake or (goal == 0 and abs(c.v) > 3.4 and not c.shift_brake)


def control(c, goal, dt, emergency=False):
    if ((c.scan_parked or c.patrol_finished)
            and not (c.patrol_finished and getattr(c.path, "parking_threat", None))):
        # 任务完成后的驻车锁仅对预测冲突时的避险短移放行。
        c.integral = c.lastcmd = c.command_accel = c.boost = 0.0
        if abs(c.v) < 0.12:
            return hold()
        return VehicleControl(brake=1.0, gear=GearMode.REVERSE if c.v < 0 else GearMode.DRIVE)
    goal = min(goal, c.permitted, cruise_speed(c)) if c.path else 0.0
    v = -c.v if c.rev else c.v
    dt = max(0.025, min(0.8, dt))
    h = max(c.cycle_s, min(dt, 1.35 * c.cycle_s))
    sluggish = h > 0.17
    previous = getattr(c, "prev_v", v)
    c.prev_v = v
    c.accel = max(-6.0, min(6.0, 0.6 * getattr(c, "accel", 0.0) + 0.4 * (v - previous) / dt))
    if abs(v) < 0.12 and (goal < 0.06 or emergency):
        c.integral = c.lastcmd = c.command_accel = c.boost = 0.0
        return hold()
    if v < -0.12:
        c.boost = c.command_accel = 0.0
        return VehicleControl(
            brake=1.0 if emergency else 0.65, gear=GearMode.DRIVE if c.rev else GearMode.REVERSE
        )

    err = goal - v
    limited = c.zone and (c.zone["mode"] == "区内" or c.permitted <= CFG["zone_target_kmh"] / 3.6 + 0.05)
    approaching = c.zone and c.zone["mode"] == "预减速"
    # 限速区仅余 0.2 km/h 余量，提前抵消油门响应引起的惯性超调。
    if limited or approaching or goal > 12.0:
        err -= min(0.38, 0.16 * max(0.0, c.accel))
    if sluggish:
        # 每次命令可能保持多个仿真步。预估下次生效前的速度变化，避免反复过冲。
        delay = min(0.3, max(0.0, c.act_delay - 0.035) + 0.25 * (h - 0.17))
        err -= max(-0.25, min(0.5, c.accel * delay))
        if abs(err) < 0.045 and goal > 0.3:
            err = 0.0
    if 0 < err < 0.8 and not limited and not approaching:
        c.integral = min(0.18, c.integral + dt * err)
    else:
        c.integral = 0.0
    gain = min(3.25, 0.36 / dt) if (limited or goal > 12.0) and err > -0.5 else 3.25
    if (approaching and err > -0.65) or (limited and err > 0):
        gain = min(2.4, 0.29 / dt)
    if sluggish:
        gain = min(gain, (0.49 if err > 0 else 0.58) / h)
    reversing = c.rev and not c.cargo and goal > 5.0 and h < 0.28 and abs(c.offset) < 0.25 and not c.zone
    acc = min(
        CFG["reverse_accel"] if reversing else CFG["accel"], max(-4.25, gain * err + 0.6 * c.integral)
    )
    dual = getattr(c, "dual", False)
    if dual and not emergency:
        # 常规给油逐步建立，保留限速、紧急停车和换挡制动。
        acc = min(acc, 2.45, max(0.0, getattr(c, "command_accel", 0.0)) + 4.0 * dt)
        if (c.why in ("感知留距", "低频控速") and goal > .2
                and not c.zone and not c.hard_brake and not c.stale):
            # 轮询短暂抖动时马上收油，避免在直路把单帧降速目标变成持续强刹。
            # 过期、碰撞、停止线等硬制动仍直接生效。
            acc = max(acc, -.31 * c.par["braking"])
        if goal > 0.2 and not c.zone and c.why in (
            "巡航", "弯道", "到位", "倒车直段", "倒车对位", "倒车弯道"
        ):
            acc = max(-2.85, acc)
    if not emergency and goal > 0.2 and sluggish:
        # 只平滑恢复给油。红灯、越线、障碍触发的减速不经过滤波。
        acc = min(acc, max(0.0, getattr(c, "command_accel", 0.0)) + 6.0 * dt)
    c.command_accel = acc
    if goal < 0.06:
        acc = min(-1.25, acc)
    if limited and v > c.permitted - 0.12 and c.accel > 0.25:
        # 临近区内目标时，预测下一次反馈前的惯性增量，避免加速冲过 15 km/h。
        predicted = v + c.accel * min(0.32, h + c.act_delay)
        if predicted > c.permitted + 0.025:
            acc = min(acc, -min(0.42, 1.5 * (predicted - c.permitted)))
    if limited and v > c.permitted + 0.035:
        acc = min(-0.32, acc)
    if v >= cruise_speed(c):
        acc = min(-0.22, acc)
    # 2+2 实测固定油门 0.31 / 0.778 时车速长期不再增长。
    # 仅在前方有制动余量的直段按实测加速度补油，不把速度差直接换算成满油门。
    boost = getattr(c, "boost", 0.0)
    if dual:
        free = (
            goal >= 6.0 and err > 0.8 and acc > 0 and not c.rev and not emergency
            and c.path is not None and not limited and not approaching and not c.stale
            and c.sensor_age < .35 and c.pose_age < .24 and h < .20
            and abs(c.offset) < .27 and abs(c.lastcmd) < .19
            and c.why in ("巡航", "弯道", "到位", "窄口")
            and c.remaining > 10 + v * .8 + v*v / (2*CFG["decel"])
            and max(c.path.k[c.idx:c.idx+32]) < .018
        )
        if free:
            # 起步时只用常规加速度。滞速后逐步补足，实测加速度恢复就快速撤销。
            rate = .27 if v > 2.5 and c.accel < 1.15 else (-1.35 if c.accel > 1.95 else 0.)
            margin = min(1., (err-.8)/1.8)
            boost = min(max(0., boost + dt*rate), margin, max(0., 1.-acc/c.par["accel"]))
            if c.accel > 2.45:
                boost = 0.
        else:
            boost = 0.
    elif goal >= 6.0 and err > 1.2 and abs(c.offset) < 0.4 and not c.rev and h < 0.26 and not limited and not approaching:
        boost = min(0.62, max(0., boost + dt * (0.22 if c.accel < 1.6 else -0.48)))
    else:
        boost = 0.0
    c.boost = boost
    throttle = min(1.0, max(0.0, acc / c.par["accel"] + c.boost))
    if dual and not c.rev and c.accel > 2.8:
        throttle = min(throttle, 1.6 / c.par["accel"])
    if c.accel > (4.55 if reversing else 3.7):
        throttle = min(throttle, 1.4 / c.par["accel"])
    brake = 1.0 if emergency else min(1.0, max(0.0, -acc / c.par["braking"]))
    if getattr(c, "shift_brake", 0.0) and not emergency and goal == 0 and not c.cargo:
        brake = c.shift_brake
        c.command_accel = -brake * c.par["braking"]
    steer = 0.0
    if c.path is not None:
        p = c.path
        look = (2.4 if c.rev else 2.8) + 0.32 * max(0.0, v)
        look += max(0.0, v - 4.0) * (0.23 + 2 * max(0.0, min(0.32, h) - 0.12))
        if sluggish:
            look += min(1.25, max(0.0, v) * max(0.0, c.act_delay - 0.055))
        if dual and c.mission == ("haul", "drive") and max(p.k[c.idx:c.idx+18]) > 0.085:
            # 提前进入最大转角，缩短急弯中的前视距离，减小弯外偏差。
            look = min(look, 3.1)
        t = p.s[-1] - c.remaining + (1 if c.rev else -1) * c.par["rear"] + look
        delta = p.at(t) - c.rear
        k = 2 * float(delta @ left(c.u)) / max(2.0, float(delta @ delta))
        steer = max(-1.0, min(1.0, -k / c.par["curvature"]))
    if c.rev and hasattr(c.path, "reverse_k"):
        # 反向行驶时正转向指令增加车身方位角。以实测航向修正低速倒车弧。
        desired = -c.path.u[c.idx]
        correction = float(desired @ left(c.u))
        steer = max(-1., min(1., c.path.reverse_k / c.par["curvature"] + 2.2 * correction))
    c.lastcmd = steer
    return VehicleControl(
        throttle=0.0 if brake else throttle,
        brake=brake,
        steering=steer,
        gear=GearMode.REVERSE if c.rev else GearMode.DRIVE,
    )
