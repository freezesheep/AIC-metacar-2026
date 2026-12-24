"""路口低速回退与前进重接。使用后轴运动学，先验证两个挡位的轨迹。"""
import numpy as np

from core.world import dist, left
from planning.cargo import clear
from planning.topology import Path, closest


def reverse_arc(c, curvature, length):
    steps = max(12, int(np.ceil(length / 0.12)))
    s = np.linspace(0., length, steps + 1)
    angle = (s * curvature)[:, None]
    axes = np.cos(angle)*c.u + np.sin(angle)*left(c.u)
    rear = c.p - c.par["rear"]*c.u
    travel = np.cumsum(np.vstack([np.zeros(2), axes[1:]+axes[:-1]]), axis=0)
    xy = rear - travel * (length / (2*steps)) + c.par["rear"]*axes
    return xy, axes


def rejoin(m, c, original, index, point, u):
    # 从停稳后的实测位姿平滑接回弯后的直道，保留后续灯控和泊位对线信息。
    p = original
    for ahead in (14., 18., 23., 28.):
        j = int(p.s.searchsorted(p.s[index]+ahead))
        if j >= len(p.s)-3 or p.k[j] > 0.012:
            continue
        if any(p.s[index]-2 <= x <= p.s[j]+3 for _, x in p.lights):
            return None
        end = p.xy[j]
        d = dist(point, end)
        if (end-point) @ u < 0.8*d or p.u[j] @ u < 0.74:
            continue
        t = np.linspace(0., 1., int(d/0.2)+2)[:, None]
        xy = (point + t*t*(3-2*t)*(end-point)
              + d*t*(1-t)*((1-t)*u - t*p.u[j]))
        lights = [(r,p.stop_geometry[r][2]) for r,x in p.lights if x>p.s[j]]
        merged = Path(np.vstack([xy[:-1],p.xy[j:]]),p.roads,lights)
        if (len(merged.lights)!=len(lights) or max(merged.k[merged.s<d+1])>c.par["curvature"]*0.96
                or not clear(m,c,merged)):
            continue
        merged.slow = [(merged.s[closest(merged.xy,p.at(x))[0]],h) for x,h in p.slow if x>p.s[j]]
        merged.slow.append((0.,d))
        if hasattr(p, "through"):
            x, mark = p.through
            if x <= p.s[j]:
                continue
            merged.through = (float(merged.s[closest(merged.xy, p.at(x))[0]]), mark)
        for attr in ("local_probe", "first_pass", "axis_stage", "near_key"):
            if hasattr(p, attr):
                setattr(merged, attr, getattr(p, attr))
        merged.realign_until = d
        return merged
    return None


def safe_arc(m, c, original, index, traffic):
    # 仅用于车头已驶过本车停止线的出口。不得退过原进口或驶入封路。
    if (set(original.roads) & m.closed or c.cargo and set(original.roads) & m.checkpoint_roads
            or any(abs(x-original.s[index])<8 for _,x in original.lights)):
        return None
    for length in (4.2,3.4,5.,2.6,5.8):
        for ratio in (0.,0.92,-0.92,0.65,-0.65):
            k = ratio*c.par["curvature"]
            xy,axes = reverse_arc(c,k,length)
            if (len(m.boundaries.hits(xy,axes,c.dim,0.03)[0])
                    or len(m.boundaries.hits(xy[-1:],axes[-1:],c.dim,0.24)[0])):
                continue
            if any(closest(xy, m.lines[r])[1] < c.dim[0]/2+0.7 for r in original.roads if r in m.lines):
                continue
            if any(obj.key != c.id and dist(obj.p,c.p)<35 and
                   any(closest(xy,obj.p+t*obj.vel)[1] < (c.dim[0]+obj.length)/2+0.9
                       for t in np.arange(0.,length/0.75+1.,0.5)) for obj in traffic):
                continue
            p = Path(xy,original.roads)
            p.edge_retreat = True
            p.reverse_k = k
            # 使用实际车身方向检查，倒车时车身中心轨迹切线与后轴切线不同。
            angle = (k*length*p.s/p.s[-1])[:,None]
            p.u = -(np.cos(angle)*c.u + np.sin(angle)*left(c.u))
            if not clear(m,c,p):
                continue
            if rejoin(m,c,original,index,xy[-1],axes[-1]):
                return p
    return None


def recover_patrol_turn(team, c, sig, now, traffic):
    """仅在普通弯道因车身实线保护停稳时回退，保留原任务的归属和后续停止线。"""
    p, m = c.path, team.m
    if (not p or not c.mission or c.cargo or c.scan_parked or c.patrol_finished
            or sig.complete or c.stale or c.sensor_age > .32 or c.pose_age > .22
            or abs(c.v) > .10):
        return
    hold = getattr(p, "patrol_recovery", None)
    if hold:
        original, i, goal = hold
        if c.remaining > .45 and now - c.lastmove < 9. and not m.closed.intersection(p.roads):
            return
        # 停稳后按实际车身姿态重新计算，不能直接拼上预测倒车终点。
        merged = rejoin(m, c, original, i, c.p, c.u)
        if not merged:
            team.idle(c, now, "回退后入口变化，按当前位姿重新规划")
            team.next_retry = now
            return
        c.path_to(merged, goal)
        c.hold = c.lastmove = now
        team.log.say("信号车回退后重新入弯", c.name, goal)
        return
    if (c.rev or not c.why.startswith("实线保护") or now - c.lastmove < .8
            or now < getattr(c, "turn_retry_at", 0.) or c.remaining < 18.
            or c.mission[0] not in ("signal", "patrol", "search")
            or c.mission[0] == "patrol" and c.mission[1] not in ("O", "approach")
            or hasattr(p, "turn") or c.patrol_wait or not p.roads
            or max(p.k[max(0,c.idx-24):c.idx+18]) < .045
            or dist(c.p, m.center) < 34 or any(dist(c.p, z) < 10 for z in m.lines.values())):
        return
    c.turn_retry_at = now + 1.
    attempts = getattr(c, "turn_retries", [])
    attempts = [a for a in attempts if dist(a, c.p) < 14]
    if len(attempts) >= 2:
        return
    back = safe_arc(m, c, p, c.idx, traffic)
    if back is None:
        return
    c.turn_retries = attempts + [c.p.copy()]
    back.patrol_recovery = (p, c.idx, c.goal)
    c.path_to(back, "弯道回退校正", True)
    c.hold = c.lastmove = now
    team.log.say("信号车弯道回退校正", c.name, round(c.remaining, 2), "米", c.mission)
