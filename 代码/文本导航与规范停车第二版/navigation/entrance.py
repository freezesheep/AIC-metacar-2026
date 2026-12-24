"""有明确方位的园区入口。按当轮外墙中点估算门位，沿墙或朝向入口停车。"""

import math
from dataclasses import dataclass
from itertools import pairwise

import config
from navigation.compass import infer_east
from navigation.corridor import bypass_segments
from navigation.map_builder import SLOT
from navigation.open_campus import OpenCampus, opening_lead
from navigation.passage import passage_path
from navigation.planner import (
    Path, Planner, check_body, parallel_detour, sample_segments, tangent_segments,
)


# 各方位相对于本轮园区东向的数学角，不受开场车头影响。
_BEARING = {"东": 0.0, "北": math.pi / 2, "西": math.pi, "南": -math.pi / 2}


def _wall(block, bearing):
    """从旋转后的四条边中找外法线最接近指定方向的边。"""
    center = block.shape.centroid
    walls = []
    for a, b in pairwise(block.shape.exterior.coords):
        x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        normal = math.atan2(y - center.y, x - center.x)
        error = abs(math.remainder(normal - bearing, math.tau))
        walls.append((error, x, y, normal))
    walls.sort()
    if walls[1][0] - walls[0][0] < 1e-6:
        raise ValueError("两面外墙与指定方位的夹角相同，无法唯一定位入口")
    return walls[0][1:]


def _direct(pose, goal, lead, tail):
    """用起终点切线的交点计算单弯路线，两端各扣除圆弧切距。"""
    a, b = pose[2], goal[2]
    turn = math.remainder(b - a, math.tau)
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    across = dy * math.cos(a) - dx * math.sin(a)
    if abs(math.sin(turn)) < 1e-6:
        along = dx * math.cos(a) + dy * math.sin(a)
        if abs(turn) >= 1e-6 or along <= lead:
            return None
        if abs(across) < 1e-4:
            return ((along, 0),)
        # 临路入口常只需平移一两米。用两段长相切弧分摊横移，不在起点和门前急打方向。
        run = along - lead - tail
        if run < 6 * abs(across):
            return None
        radius = (run**2 + across**2) / (4 * abs(across))
        if radius < 4 * config.TURN_RADIUS_M:
            return None
        length = 2 * radius * math.atan2(abs(across), run)
        k = math.copysign(1 / radius, across)
        return (lead, 0), (length, k), (length, -k), (tail, 0)
    r = config.TURN_RADIUS_M
    trim = r * math.tan(abs(turn) / 2)
    before = (dx * math.sin(b) - dy * math.cos(b)) / math.sin(turn) - trim
    after = across / math.sin(turn) - trim
    if before < lead or after < tail:
        return None
    return (before, 0), (r * abs(turn), math.copysign(1 / r, turn)), (after, 0)


def _arc_paths(solver, pose, goals, lead, tail, method):
    for goal in goals:
        if method == "direct":
            options = [_direct(pose, goal, lead, tail)]
        elif method == "corridor":
            options = bypass_segments(solver, pose, goal, lead, tail)
        else:
            options = [
                tangent_segments(pose, goal, lead, tail, first, last)
                for first in (-1, 1) for last in (-1, 1)
            ]
        for parts in options:
            if not parts:
                continue
            points = sample_segments(pose, parts)
            if (
                math.dist(points[-1, :2], goal[:2]) > 0.01
                or abs(math.remainder(points[-1, 2] - goal[2], math.tau)) > 1e-5
            ):
                continue
            try:
                gap = check_body(points, solver.campus, solver.domain, measure_domain=True)
            except ValueError:
                continue
            yield Path(points, gap, 0, method)


@dataclass(frozen=True)
class CampusEntrance:
    site: OpenCampus
    direction: str
    wall_midpoint: tuple[float, float]
    stop_x: float
    stop_y: float
    tangent: float
    compass: dict

    @classmethod
    def build(cls, ext, start, task):
        direction = task.entrance_direction
        if direction not in _BEARING or task.unit is not None:
            raise ValueError("缺少唯一的园区入口方位")
        markers = [o for o in start["obstacles"] if o["type"] == SLOT]
        site = OpenCampus(ext, start, markers, reserve_parking=True)
        matches = [b for b in site.blocks if b.info["name"] == task.building_name]
        if len(matches) != 1 or str(matches[0].info["id"]) != task.building_id:
            raise ValueError("园区入口无法唯一匹配本轮建筑")
        if config.CAMPUS_EAST_DEG is None:
            east, compass = infer_east(site.blocks, site.frame)
        else:
            east = math.radians(config.CAMPUS_EAST_DEG)
            if not math.isfinite(east):
                raise ValueError("园区东向角度必须是有限数值")
            compass = {"source": "manual", "east_deg": config.CAMPUS_EAST_DEG}
        x, y, normal = _wall(matches[0], east + _BEARING[direction] - site.frame.angle)
        return cls(
            site, direction, (x, y),
            x + config.DOOR_STANDOFF_M * math.cos(normal),
            y + config.DOOR_STANDOFF_M * math.sin(normal),
            math.remainder(normal + math.pi / 2, math.tau),
            compass,
        )

    def record(self, path=None):
        data = {
            "source": "estimated_wall_midpoint",
            "compass": self.compass,
            "entrance_confirmed": False,  # 方位推定和停稳回显都不能证明已到评分点
            "direction": self.direction,
            "wall_midpoint_world": self.site.frame.world(*self.wall_midpoint),
            "stop_world": self.site.frame.world(self.stop_x, self.stop_y),
            "standoff_m": config.DOOR_STANDOFF_M,
        }
        if path is not None:
            yaw = float(path.points[-1, 2])
            data.update(
                approach="face_wall" if math.sin(yaw - self.tangent) > 0.99 else "parallel",
                stop_ori_z_deg=-math.degrees(yaw + self.site.frame.angle) % 360,
                method=path.method,
            )
        return data

    def plan(self, pose, objects, *, prior=None):
        solver = Planner(self.site, hypothesis=True, obstacles=objects, clearance_weight=config.PLANNER_CLEARANCE_WEIGHT)
        lead, tail = opening_lead(pose), config.FINAL_STRAIGHT_M
        if prior is not None and len(prior) and not lead:
            # 行驶中优先绕过路障接回原路线，旧路线的剩余部分也按新观测重查。
            detour = parallel_detour(
                self.site, pose, (self.stop_x, self.stop_y, prior[-1, 2]),
                objects, solver.domain, prior,
            )
            if detour is not None:
                # 直道重接仍标 rejoin，带弧线的避障保留 passage 供控制器提前限速。
                detour.method = detour.method or "rejoin"
                return detour

        # 保持入口位置不变。两侧有楼挡住沿墙进路时，还可正对入口驶入。
        goals = []
        failures = []
        for angle, label in ((0, "沿墙正向"), (math.pi, "沿墙反向"), (math.pi / 2, "正对入口")):
            yaw = math.remainder(self.tangent + angle, math.tau)
            begin = self.stop_x - tail * math.cos(yaw), self.stop_y - tail * math.sin(yaw), yaw
            try:
                final = sample_segments(begin, [(tail, 0)])
                check_body(final, self.site, solver.domain, measure_domain=True)
            except ValueError:
                failures.append(f"{label}末段受阻")
                continue
            goals.append((self.stop_x, self.stop_y, yaw))

        for goal in goals:
            path = passage_path(self.site, pose, goal, objects, solver.domain, lead=lead, tail=tail)
            if path is not None:
                return path
        # 先试简单圆弧，再按楼体间隙绕行，最后使用带航向的栅格搜索。
        for method in ("direct", "tangent", "corridor"):
            paths = list(_arc_paths(solver, pose, goals, lead, tail, method))
            if paths:
                # 同类路线优先平行停靠，保留更多车头净空。
                parallel = [p for p in paths if abs(math.cos(p.points[-1, 2] - self.tangent)) > 0.99]
                return min(parallel or paths, key=lambda p: p.points[-1, 3])
        paths = []
        for goal in goals:
            try:
                path = solver.route_to_pose(goal, pose=pose, lead=lead, tail=tail)
                path.method = "astar"
                paths.append(path)
            except ValueError as exc:
                failures.append(f"终向 {math.degrees(goal[2]):.0f}° 搜索失败，{exc}")
        if not paths:
            raise ValueError(f"{self.direction}入口无满足整车净空的前进路线，{'，'.join(failures)}")
        return min(paths, key=lambda p: p.points[-1, 3])
