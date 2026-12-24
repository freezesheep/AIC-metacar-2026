"""只在已有锥桶候选的局部像素和地图位置复核，不对整图重复做颜色分割。"""

import math

import numpy as np
from shapely import Point

import config
from perception.camera import GroundProjection


def _wall_edge(item, pose, model, image, walls):
    """投影误差内有楼体且暗轮廓越过锥尖继续向上时，排除窗角和墙脚。"""
    if walls is None:
        return False
    x, y, w, h = item.box
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    foot = Point(px + c * item.forward + s * item.right,
                 py + s * item.forward - c * item.right)
    depth, _, _ = model.project(item.forward, item.right)
    off_axis = math.hypot(item.forward - model.x, item.right + model.y) / max(depth, .1)
    margin = min(1.2, item.radius + 1.5 * item.sigma * off_axis)
    if not walls.query(foot, predicate="dwithin", distance=margin).size:
        return False
    # 用目标下方路面作局部亮度参照。窄楼角有时只占两列中的一列。
    floor = image[y + h:y + h + max(3, h // 3), x:x + w, 1]
    column = image[max(0, y - h):y + h, x:x + w, 1]
    if not floor.size or len(column) < 1.5 * h:
        return False
    floor_level = np.median(floor)
    # 背光真锥即使紧贴墙脚，仍可能保留横向反光带和独立的宽黑底座。
    stripe = column[-h + 1:-1] > max(160, floor_level)
    if stripe.any() and stripe.mean(axis=1).max() > .5 and np.median(column[-1]) < .5 * floor_level:
        return False
    dark = column < .72 * floor_level
    return dark.mean() >= .48 and dark.mean(axis=0).max() >= .8


def _tail_light(item, pose, model, tracks, t):
    """按当前视角重投影最近的车辆近侧边缘，验证红点是否悬在车身上。"""
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    candidate_depth, _, _ = model.project(item.forward, item.right)
    for car in tracks:
        if (car.kind != "parked_car" or not car.confirmed
                or not 0 <= t - car.last_seen <= config.YOLO_MAX_AGE_S):
            continue
        dx, dy = car.x - px, car.y - py
        forward, right = dx * c + dy * s, dx * s - dy * c
        depth, _, _ = model.project(forward, right)
        if not 0 < depth < candidate_depth:
            continue
        # 将假设落地的红点沿视线拉回车身深度，检查横向位置及离地高度。
        ratio = depth / candidate_depth
        above = model.z * (1 - ratio)
        if not .32 <= above <= 1.35:
            continue
        x = model.x + ratio * (item.forward - model.x)
        y = -model.y + ratio * (item.right + model.y)
        if math.hypot(forward - x, right - y) <= math.hypot(*car.half_edge) + car.radius:
            return True
    return False


def filter_cones(items, pose, camera, image, gate, tracks=(), t=0.):
    """保留原有次序和置信度。相机坐标、位姿沿用各路已完成的水平旋转。"""
    if not any(item.kind == "cone" for item in items):
        return items
    model = GroundProjection.from_camera(camera, image.shape)
    result = []
    for item in items:
        if item.kind != "cone":
            result.append(item)
            continue
        x, y, w, h = item.box
        body = image[y:y + h, x:x + w]
        if not body.size:
            result.append(item)
            continue
        # 鲜明的橙色锥身单独保留，不能仅因邻近建筑或汽车就删除真实路障。
        warm = np.subtract(body[..., 2], body[..., 0], dtype=np.int16)
        strongest = warm.max()
        if strongest < 64:
            # 水泥地纹理的亮度会起伏，但色差与周围一致。无纹理的平色块不提供反证。
            strip = image[y:y + h, max(0, x - w):x + 2 * w]
            background = strip[..., 2].mean() - strip[..., 0].mean()
            if (strongest >= 32 and strongest - background < 10
                    and np.ptp(strip[..., 1]) >= 8
                    and body[..., 1].min() >= .7 * strip[..., 1].mean()):
                continue
            if _wall_edge(item, pose, model, image, gate._walls):
                continue
        # 只有红色偏紫、未见橙色锥身的窄小红点才复核车灯，不能误删车前的锥桶。
        if (tracks and w <= .65 * h and (body[..., 1] <= body[..., 0] + 5.).mean() >= .7
                and _tail_light(item, pose, model, tracks, t)):
            continue
        result.append(item)
    return result
