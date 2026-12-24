"""按本轮楼栋表与面向楼体左一右二的固定入口布局规划停车点。"""

import math
from dataclasses import dataclass, replace

import numpy as np
import shapely

import config
from navigation.campus import Campus
from navigation.map_builder import SLOT
from navigation.open_campus import OPENING_LEAD_M
from navigation.planner import (
    Path, Planner, TRACKING_MARGIN_M, _integrate, _shift, check_body, sample_segments,
)
from navigation.target import entrance_candidates


@dataclass(frozen=True)
class Course:
    site: Campus
    stop_x: float
    stop_y: float
    _nominal: tuple[float, float] | None = None

    @property
    def nominal_stop(self):
        return self._nominal or (self.stop_x, self.stop_y)

    @property
    def stop_offset(self):
        x, y = self.nominal_stop
        return self.stop_x - x, self.stop_y - y

    @classmethod
    def build(cls, ext, start, task):
        # 只将固定车位写入底图，移动物体在每次搜索及每帧行驶时重新评估。
        fixed = dict(start, obstacles=[o for o in start["obstacles"] if o["type"] == SLOT])
        site = Campus(ext, [fixed], task.building_id, yaw_tolerance_deg=config.NAV_START_YAW_DEG)
        b = site.target
        if b.info["name"] != task.building_name:
            raise ValueError("目标楼栋名称与编号不符")
        if not 0 < config.UNIT_OFFSET_M < b.info["length"] / 2:
            raise ValueError("单元横向偏移超出楼体范围")
        # 局部 X 沿楼体长边向右，车辆从哪边驶来都用同一单元顺序。
        x, _ = entrance_candidates(b.x, config.UNIT_OFFSET_M, task.unit)
        return cls(site, x, b.face - config.DOOR_STANDOFF_M)

    def plan(self, pose, objects, *, prior=None):
        solver = Planner(self.site, hypothesis=True, obstacles=objects, clearance_weight=config.PLANNER_CLEARANCE_WEIGHT)
        return solver.route((self.stop_x, self.stop_y), pose=pose, prior=prior)

    def plan_arrival(self, pose, objects, *, prior=None, temporary=()):
        """只在住宅门前受静态物体阻挡时调整停车点，返回与路线对应的新任务。

        objects 是已确认静物，temporary 是临时占用。两组都以园区局部坐标
        表示，路线必须同时绕开。短时横穿、车位记录本身不触发目标漂移。
        """
        x, y = self.nominal_stop
        if not all(math.isfinite(v) for v in (*pose, x, y)):
            raise ValueError("规划位姿无效")
        fixed = tuple(objects)
        solver = Planner(self.site, hypothesis=True, obstacles=(*fixed, *temporary), clearance_weight=config.PLANNER_CLEARANCE_WEIGHT)
        # 从原路线另一侧绕来的车可能在几十米前已沿楼面行驶，应以车头和
        # 剩余位移决定接近方向，不再套用从中央通道出发时的楼栋左右关系。
        forward = math.cos(pose[2])
        opposite = (abs(forward) >= math.cos(math.pi / 8) and forward * x < 0
                    and (x - pose[0]) * forward > 0 and abs(y - pose[1]) < 2 * config.TURN_RADIUS_M)
        near = math.dist(pose[:2], (x, y)) <= 2 * config.TURN_RADIUS_M + config.FINAL_STRAIGHT_M
        along = x - pose[0] if near or opposite else x
        if near and abs(along) < 1e-7:
            along = math.cos(pose[2])
        direction = 1 if along >= 0 else -1
        heading = 0.0 if direction > 0 else math.pi
        a, b = self.site.length / 2, self.site.width / 2
        limit = config.TARGET_SIZE_M / 2 - 1.20
        # 回正所需的双圆弧也占用纵向空间，不能只看最后 4 m 是否有障碍。
        return_distance = config.FINAL_STRAIGHT_M + _shift(max(0., limit))[0]
        tail = min(abs(x - pose[0]), return_distance) if near else return_distance
        back = x - direction * tail
        approach = shapely.box(min(x, back) - a, y - b, max(x, back) + a, y + b)
        gap = config.BODY_MARGIN_M + config.PATH_STEP_M / 2 * (1 + self.site.radius / config.TURN_RADIUS_M)
        occupied = any(
            shape.distance(approach) < gap + TRACKING_MARGIN_M
            and not any(kind in ("slot", "region") and obstacle.equals(shape)
                        for kind, obstacle in self.site.outer)
            for shape in fixed
        )
        # 静物消失时优先恢复原路线。若已太近而无法回正，仍可沿用安全的旧落点。
        current = self.stop_x, self.stop_y
        if not occupied:
            if opposite and not near:
                path = self._approach(solver, pose, (x, y), heading, prior, search=False)
                if path is not None:
                    nominal = self if current == (x, y) else replace(self, stop_x=x, stop_y=y, _nominal=None)
                    return nominal, path
            if current != (x, y):
                try:
                    path = solver.route((x, y), pose=pose, prior=prior)
                    return replace(self, stop_x=x, stop_y=y, _nominal=None), path
                except ValueError:
                    pass
            return self, solver.route(current, pose=pose, prior=prior)
        # 保留已选的可达停车点，避免临近停车时因检测框抖动而反复横移。
        footprint = shapely.box(self.stop_x - a, self.stop_y - b, self.stop_x + a, self.stop_y + b)
        if solver.domain.covers(footprint) and footprint.distance(solver.domain.boundary) >= gap:
            # 直入末段已被占用时，跳过代价高且无法通过末段的全局搜索。
            final = x - direction * min(tail, config.FINAL_STRAIGHT_M)
            straight = shapely.box(min(x, final) - a, y - b, max(x, final) + a, y + b)
            blocked = not solver.domain.covers(straight) or straight.distance(solver.domain.boundary) < gap
            path = self._approach(solver, pose, current, heading, prior, search=not (near or opposite or blocked))
            if path is not None:
                return self, path

        # 规则按定位参考点判断 8×8 m。原推算中心固定，预留停车控制误差
        # （纵向 1.1 m、横向 0.9 m）及边界余量，另对整车做独立净空检查。
        if limit <= 0:
            raise ValueError("住宅门前目标区域没有可调整余量")
        candidates = self._candidates(solver.domain, pose, direction, near, gap, limit, tail)
        for gx, gy in candidates:
            path = self._approach(solver, pose, (gx, gy), heading, prior, search=not (near or opposite))
            if path is None:
                continue
            # 栅格路线末端可能略有取整，不能因此越过目标区的保留边界。
            if max(abs(path.points[-1, 0] - x), abs(path.points[-1, 1] - y)) <= limit + 1e-6:
                return replace(self, stop_x=gx, stop_y=gy, _nominal=(x, y)), path
        raise ValueError("住宅门前受阻，目标区内未找到满足整车净空的可达停车点")

    @staticmethod
    def _approach(solver, pose, goal, heading, prior, *, search):
        # 沿楼前行时，尽早完成一次横移，在障碍物旁保持平行直至停车。
        # 不强制在仅剩几米时再向原中心回摆，转向起点使用实时航向。
        angle = math.remainder(heading - pose[2], math.tau)
        if abs(angle) < math.pi / 8:
            radius = config.TURN_RADIUS_M
            align = (radius * abs(angle), math.copysign(1 / radius, angle))
            x, y, _ = _integrate(*pose, *align)
            direction = math.cos(heading)
            along, across = (goal[0] - x) * direction, (goal[1] - y) * direction
            if abs(across) > .05:
                fallback = None
                for factor in (2., 1.5, 1.):
                    run, curves = _shift(across, factor * radius)
                    if along - run < config.FINAL_STRAIGHT_M:
                        continue
                    points = sample_segments(pose, (align, *curves, (along - run, 0)))
                    try:
                        clearance = check_body(points, solver.campus, solver.domain, measure_domain=True)
                    except ValueError:
                        continue
                    path = Path(points, clearance, 0, "door_shift")
                    # 优先在车头到达路障之前回正。纵向不足时仍保留通过了
                    # 逐姿态净空复核的方案，不用直线包络误杀合法的转弯路线。
                    a, b = solver.campus.length / 2, solver.campus.width / 2
                    end = x + direction * run
                    lane = shapely.box(min(x, end) - a, y - b, max(x, end) + a, y + b)
                    if solver.domain.covers(lane):
                        return path
                    if fallback is None or clearance > fallback.clearance:
                        fallback = path
                if fallback is not None:
                    return fallback
        # 楼面附近格点使用整车外接圆会误封车侧窄缝，先用连续曲线按实际车身复核。
        path = solver._near_door(pose, (*goal, heading))
        if path is not None:
            at_start = abs(pose[0]) < 1 and abs(pose[2] - math.pi / 2) < .1
            if not at_start or not np.any(path.points[path.points[:, 3] <= OPENING_LEAD_M - pose[1], 4]):
                return path
        if not search:
            return None
        try:
            return solver.route(goal, pose=pose, prior=prior)
        except ValueError:
            return None

    def _candidates(self, domain, pose, direction, near, gap, limit, tail):
        """一次矢量过滤候选的整车和末段直线，再限制精确规划的次数。"""
        x, y = self.nominal_stop
        axis = np.linspace(-limit, limit, 2 * math.ceil(limit / (2 * config.GRID_M)) + 1)
        dx, dy = (v.ravel() for v in np.meshgrid(axis, axis))
        gx, gy = x + dx, y + dy
        a, b = self.site.length / 2, self.site.width / 2
        back = gx - direction * tail
        boxes = shapely.box(np.minimum(gx, back) - a, gy - b, np.maximum(gx, back) + a, gy + b)
        clearance = shapely.distance(boxes, domain.boundary)
        valid = shapely.covers(domain, boxes) & (clearance >= gap + 0.10)
        if near:
            valid &= (gx - pose[0]) * direction >= 0
        # 优先靠近原点、沿楼面提前停车。仅给有限净空奖励，避免追求更空的远处。
        cost = (np.hypot(dx, dy) + .35 * abs(dy) + .18 * np.maximum(0., direction * dx)
                - .5 * np.minimum(clearance, 1.2))
        picks = []
        for i in np.argsort(np.where(valid, cost, np.inf)):
            if not valid[i]:
                break
            goal = float(gx[i]), float(gy[i])
            if any(math.dist(goal, p) < 0.8 for p in picks):
                continue
            picks.append(goal)
            yield goal
            if len(picks) >= (10 if near else 3):
                break
