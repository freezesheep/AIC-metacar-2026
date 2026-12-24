"""独立式银色波形梁。用横梁、柱间开口和立柱落地点估计地面线段。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

import config
from perception.camera import GroundProjection


@dataclass(frozen=True)
class Rail:
    box: tuple[int, int, int, int]
    feet: tuple[tuple[float, float], ...]  # 从左到右，像素中心坐标
    height: float  # 中柱到梁顶的像素高度。双柱观测使用较完整的一根。
    slope: float  # 梁顶随横坐标变化的斜率
    confidence: float
    distant: bool = False  # 远处仅由三根暗柱和横梁对比度支持，脚点须共同拟合


def _metal(image):
    # 冷灰阴面、近白高光。只沿竖直方向接通横梁反光造成的缺口，保留柱间空隙。
    b, g, r = cv2.split(image)
    blue = cv2.subtract(b, r)
    cool = ((b >= 101) & (g >= 76) & (r >= 55) & (blue >= 6) & (blue <= 115)
            & (cv2.subtract(g, b) < 6) & (cv2.subtract(r, g) < 6))
    crest = (b > 208) & (g >= 187) & (cv2.subtract(r, b) <= 3) & (blue < 40)
    return cv2.morphologyEx((cool | crest).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _structure(mask, green, x, y):
    h, w = mask.shape
    # 柱子在纵向投影中形成三个独立峰。阴影可能接在脚下，不能把整块外框当作梁长。
    counts = mask.sum(axis=0)
    # 大斜角下远端柱明显更短，第二次降低峰高，仍须通过后续横梁和开口检查。
    for fraction in (.64, .52):
        high = counts >= fraction * counts.max()
        runs = np.flatnonzero(np.diff(np.r_[False, high, False])).reshape(-1, 2)
        if len(runs) >= 3:
            break
    if len(runs) != 3:
        return None
    widths = runs[:, 1] - runs[:, 0]
    centers = runs.mean(axis=1) - .5
    gaps = np.diff(centers)
    span = centers[-1] - centers[0]
    if (span < .48 * w or min(gaps) < .49 * max(gaps)
            or max(widths) > .36 * span + .5 or max(widths) > 2.6 * min(widths) + .5):
        return None

    # 只在外柱之间拟合梁顶，去掉地面阴影和包围框留白。透视下梁顶和地面斜率不同。
    cols = np.arange(runs[0, 0], runs[-1, 1])
    top = mask.argmax(axis=0)
    u = cols - cols.mean()
    slope = (u @ top[cols]) / (u @ u)
    intercept = np.median(top[cols] - slope * cols)
    roof = slope * np.arange(w) + intercept
    on_beam = (np.abs(top - roof) <= max(1.5, .065 * h)) & (counts > 0)
    if abs(slope) > 1.6 or on_beam[cols].mean() < .80:
        return None
    bottom = h - 1 - mask[::-1].argmax(axis=0)
    feet = np.array([np.median(bottom[l:r]) for l, r in runs])
    heights = feet + 1 - (slope * centers + intercept)
    tall = heights[1]
    base_slope = (feet[-1] - feet[0]) / span
    base = feet[0] + base_slope * (np.arange(w) - centers[0])
    if (tall < 5 or min(heights) < .48 * max(heights)
            or abs(base_slope - slope) > .32 + .58 * abs(base_slope)
            or abs(feet[1] - feet[0] - base_slope * gaps[0]) > max(1.5, .085 * tall)):
        return None
    # 横梁下方两块开口须通透，三根支柱须连续。排除实心墙面、车身与多层扶手。
    rows = np.rint(roof + np.linspace(.46, .83, 5)[:, None] * (base - roof)).astype(int)
    support = mask[rows.clip(0, h - 1), np.arange(w)]
    if any(support[:, l:r].mean() < .69 for l, r in runs):
        return None
    if any(support[:, l:r].mean() > .32 for l, r in zip(runs[:-1, 1], runs[1:, 0])):
        return None

    # 沿斜梁校正后取亮度中位数。上下两道高光之间有暗槽，远处仅几行像素时允许合并。
    levels = np.arange(max(3, round(.32 * tall)))[:, None]
    ys = np.rint(roof[cols] + levels).astype(int).clip(0, h - 1)
    profile = np.median(green[ys, cols], axis=1)
    ridge = np.minimum(np.maximum.accumulate(profile), np.maximum.accumulate(profile[::-1])[::-1])
    groove = (ridge - profile).max()
    resolved = profile.max() >= 180 and groove >= 13
    if not resolved and (tall >= 13 or profile.max() < 172 or np.ptp(profile) < 9):
        return None
    begin, last = np.flatnonzero(on_beam)[[0, -1]]
    left = int(begin)
    box = x + left, y, int(last) - left + 1, h
    posts = tuple((float(x + a + .5), float(y + b + .5)) for a, b in zip(centers, feet))
    return Rail(box, posts, float(tall), float(slope), .9 if resolved else .67)


def _partially_visible(mask, green, x, y, width):
    """只剩两根柱时，必须有裁边或明显的余梁，还须辨认出梁面凹槽。"""
    h, w = mask.shape
    if h < 10 or w < 16:
        return None
    bottom = h - 1 - mask[::-1].argmax(0)
    # 远方天空和梁可能属于同一色块，只选每列从底部向上连续的金属像素。
    linked = mask | (np.arange(h)[:, None] > bottom)
    solid = mask & np.logical_and.accumulate(linked[::-1], axis=0)[::-1]
    counts = solid.sum(0)
    runs = np.flatnonzero(np.diff(np.r_[False, counts >= .52 * counts.max(), False])).reshape(-1, 2)
    runs = runs[np.diff(runs, axis=1).ravel() >= max(2, .07 * counts.max())]
    if len(runs) != 2:
        return None
    centers = runs.mean(1) - .5
    span = centers[1] - centers[0]
    if span < max(10, .60 * h) or np.diff(runs, axis=1).max() > .22 * span:
        return None
    left, right = runs[0, 1], runs[1, 0]
    cols = np.arange(left, right)
    top = solid.argmax(0)
    # 梁端被遮时仍可拟合两根柱之间的横梁。按两侧分位数估计斜率，忽略孤立噪点。
    a, b = np.array_split(cols, 2)
    slope = (np.median(top[b]) - np.median(top[a])) / (b.mean() - a.mean())
    base = np.median(top[cols] - slope * cols)
    roof = base + slope * np.arange(w)
    feet = np.array([np.median(bottom[l:r]) for l, r in runs])
    heights = feet + 1 - base - slope * centers
    tall = heights.max()
    if (tall < 10 or min(heights) < .5 * tall or abs(slope) > .9
            or (np.abs(roof[cols] - top[cols]) <= .08 * tall + 1).mean() < .84):
        return None
    # 支柱间要有开口。多层楼梯扶手、车身和窗户不应通过。
    if np.mean(bottom[cols] - roof[cols] < .46 * tall) < .82:
        return None
    levels = np.arange(round(.39 * tall))[:, None]
    rows = np.rint(roof[cols] + levels).astype(int).clip(0, h - 1)
    profile = green[rows, cols].astype(float)
    ridge = np.minimum(np.maximum.accumulate(profile, 0), np.maximum.accumulate(profile[::-1], 0)[::-1])
    if np.mean(((ridge - profile).max(0) >= 30) & (profile.max(0) >= 205)) < .35:
        return None
    # 只有两个落脚点可测。重叠在遮挡物上的像素不用于推断第三根柱的脚点。
    visible = (np.abs(top - roof) <= .13 * tall + 2) & (counts >= .16 * tall)
    interior = np.flatnonzero(visible)
    if not len(interior):
        return None
    begin, last = interior[[0, -1]]
    # 小于柱距 1/3 的短断口允许插值。更长的断口可能跨到旁边的建筑上。
    cuts = np.flatnonzero(np.diff(interior) > .33 * span)
    for k in cuts:
        if interior[k] < centers[0]:
            begin = max(begin, interior[k + 1])
        elif interior[k] > centers[1]:
            last = min(last, interior[k])
    if x > 0 and x + w < width and max(centers[0] - begin, last - centers[1]) < .43 * span:
        return None
    begin, last = min(begin, runs[0, 0]), max(last, runs[-1, 1] - 1)
    y0 = max(0, int(roof[begin:last + 1].min()))
    box = x + int(begin), y + y0, int(last - begin + 1), int(feet.max()) + 1 - y0
    posts = tuple((float(x + a + .5), float(y + b + .5)) for a, b in zip(centers, feet))
    return Rail(box, posts, float(tall), float(slope), .62)


def _distant(image):
    """不足十行的梁面难以解析凹槽。寻找间距相近的三根窄暗柱和两块透亮开口。"""
    b, g, r = cv2.split(image)
    dark = ((b >= 90) & (r >= 50) & (g >= 76) & (g <= 162)
            & (cv2.subtract(r, b) <= 8) & (cv2.subtract(b, r) <= 99))
    upright = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 1), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, _, stats, _ = cv2.connectedComponentsWithStats(upright)
    x, y, w, h, area = stats[1:].T
    keep = (h <= 12) & (w <= 3) & (w <= .32 * h + .5) & (area >= .75 * w * h)
    posts = sorted(zip(x[keep].tolist(), y[keep].tolist(), w[keep].tolist(), h[keep].tolist()))
    # 密集格栅不做穷举配对，保留主检测器的结果。
    if len(posts) > 120:
        return
    # 仅检查邻近且脚点同高的相邻柱子，透视允许两边略有偏斜。
    for i, (x, y, w, h) in enumerate(posts):
        group = [(x, y, w, h)]
        for a, b, c, d in posts[i + 1:]:
            if a - x > 4 * h:
                break
            if abs(b + d - y - h) <= 2 and abs(b - y) <= 2 and abs(d - h) <= 3:
                group.append((a, b, c, d))
        if len(group) != 3:
            continue
        gaps = [v[0] - u[0] for u, v in zip(group, group[1:])]
        if min(gaps) < max(4, .67 * max(gaps)) or max(gaps) > 1.85 * h:
            continue
        # 不从多柱围栏的末尾单独取三根。
        if any(x - a <= 1.5 * gaps[0] and abs(b + d - y - h) <= 2 and abs(b - y) <= 2
               for a, b, _, d in posts[:i]):
            continue
        top = min(u[1] for u in group)
        if top < 2:
            continue
        for (a, b, c, d), (e, f, _, _) in zip(group, group[1:]):
            left, right = a + c, e
            if right - left < 3:
                break
            opening = g[max(b, f) + 3:b + d, left:right]
            strip = g[min(b, f) - 1:max(b, f) + 3, left:right]
            if (not opening.size or np.mean(opening > 164) < .75 or
                    np.mean(strip.min(0) <= 159) < .70 or strip.mean(1).min() > 157):
                break
        else:
            end = group[2][0] + group[2][2]
            bottom = max(u[1] + u[3] for u in group)
            feet = tuple((a + c * .5, b + d - .5) for a, b, c, d in group)
            slope = (group[2][1] - y) / (end - x)
            yield Rail((x, top, end - x, bottom - top), feet, float(group[1][3]), slope, .60, distant=True)


def find_guardrails(image) -> list[Rail]:
    """只检查外观，可用于裁剪图。量距必须使用带原始标定和完整视野的画面。"""
    mask = _metal(image)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    rails = []
    for i, row in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, row)
        if w < 8 or h < 5 or not .26 * h <= w <= 7 * h or not .12 <= area / (w * h) <= .86:
            continue
        roi = np.s_[y:y + h, x:x + w]
        part, green = labels[roi] == i, image[roi][:, :, 1]
        rail = _structure(part, green, x, y)
        if rail is None:
            rail = _partially_visible(part, green, x, y, image.shape[1])
        if rail is not None:
            rails.append(rail)
    for small in _distant(image):
        u, v = small.feet[1]
        if not any(x <= u <= x + w and y <= v <= y + h for x, y, w, h in (r.box for r in rails)):
            rails.append(small)
    return rails


def projected_rails(image, model: GroundProjection):
    """两外柱分别反投影，按梁顶伸出量补齐两端。返回车辆前右坐标系下的中点和半边。"""
    h, w = image.shape[:2]
    fx, fy, cx, cy = model.fx * w, model.fy * h, model.cx * w, model.cy * h
    start, end = int(cy), int(.84 * h)
    c, s = math.cos(model.yaw), math.sin(model.yaw)
    for rail in find_guardrails(image[start:end]):
        x, y, width, height = rail.box
        partial = len(rail.feet) == 2
        if (y < 1 or y + height >= end - start - 1
                or not partial and (x < 1 or x + width >= w)):
            continue
        feet = np.array(rail.feet)
        rises = feet[:, 1] + start - cy
        if rises.min() < 5:
            continue
        # 等高横梁与地面的投影相对地平线成比例。远处脚底取整相差一行就
        # 可能造成一米以上的纵向偏差，借助整条梁顶拟合，仅修正像素量级的残差。
        if partial:
            # 任一柱脚明显被遮挡时不根据外观推测其深度。
            if (abs(rises[1] - rises[0] - rail.slope * (feet[1, 0] - feet[0, 0]))
                    > .26 * rail.height):
                continue
        elif rail.distant:
            # 远端脚点量化后中心柱有时高出地面一行。用三点拟合共线的接地线。
            u = feet[:, 0] - feet[:, 0].mean()
            rises = rises.mean() + u * (u @ rises) / (u @ u)
        elif rises[1] > rail.height + 2:
            slope = rail.slope * rises[1] / (rises[1] - rail.height)
            trend = slope * (feet[:, 0] - feet[1, 0])
            fitted = np.mean(rises - trend) + trend
            if np.max(np.abs(fitted - rises)) <= .85:
                rises = fitted
        depths = fy * model.z / rises
        if (depths.min() < model.near_depth or depths.max() > config.GUARDRAIL_VIEW_M
                or not .40 <= rail.height * depths[1] / fy <= 1.45):
            continue
        across = (feet[:, 0] - cx) * depths / fx
        points = np.column_stack((model.x + c * depths - s * across, -model.y + s * depths + c * across))
        vector = points[-1] - points[0]
        length = math.hypot(*vector)
        if (not .65 <= length <= 6.0
                or not partial and math.dist(points[1], (points[0] + points[-1]) / 2) > .30 * length):
            continue
        # 外柱不一定在梁端。按各自景深修正像素比例，限制阴影带来的过度延长。
        span = feet[-1, 0] - feet[0, 0]
        left = (feet[0, 0] - x) / span * depths[0] / depths[-1]
        right = (x + width - feet[-1, 0]) / span * depths[-1] / depths[0]
        extension = 1.1 if partial else .30
        a = points[0] - max(0., min(extension, left)) * vector
        b = points[-1] + max(0., min(extension, right)) * vector
        if partial and math.dist(a, b) > 6.0:
            continue
        forward, lateral = (a + b) / 2
        edge = tuple(map(float, (b - a) / 2))
        sigma = math.hypot(.025 * depths[1], .85 * depths[1] / rises[1])
        yield float(forward), float(lateral), edge, sigma, rail.confidence, (x, start + y, width, height)
