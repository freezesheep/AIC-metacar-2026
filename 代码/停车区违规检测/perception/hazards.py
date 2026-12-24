"""巡检避障专用。只处理原始相机和本车位姿，不向停车识别增加车号或票数。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import zlib

import cv2
import numpy as np

from .camera import Camera
from .settings import CAR_LENGTH, CAR_WIDTH

_WINDSHIELD_WIDTH = .78*CAR_WIDTH
_SILVER_HISTORY_S = 1.35


@dataclass(frozen=True)
class Hazard:
    """seen_s 时刻的世界坐标、包围半径和短时速度，单位为米和秒。"""
    x: float
    y: float
    radius: float
    vx: float
    vy: float
    kind: str  # barrier 路障，vehicle 银灰等车辆，parked 彩色车身。运动状态看 moving。
    seen_s: float
    moving: bool = False
    confirmed: bool = False
    track_id: int = 0


def _boxes(mask, *, include_clipped=False):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        inside = x > 0 and x+w < mask.shape[1] and y+h < mask.shape[0]
        if (inside or include_clipped) and w >= 2 and h >= 3:
            yield x, y, w, h


def _runs(active):
    """一维掩膜中连续的半开区间。"""
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def _cone_boxes(mask, white):
    """先按锥尖分开并排相贴的底座，再按轮廓缩颈分开纵向重叠的锥桶。"""
    for x, y, w, h in _boxes(mask):
        if not y or w < .15*h:
            continue
        blob = mask[y:y+h, x:x+w]
        cuts = [0]
        if w >= .85*h:
            # 每个锥尖下方都有贯穿大部分高度的橙色立柱，底座相贴处只有下几行。
            peaks = [(a+b)/2 for a, b in _runs(np.count_nonzero(blob, axis=0) >= .60*h)]
            cuts.extend(round((a+b)/2) for a, b in zip(peaks, peaks[1:]) if b-a >= max(2., .25*h))
        cuts.append(w)
        for a, b in zip(cuts, cuts[1:]):
            if b-a < 2 or b-a > 1.35*h:
                continue
            widths = np.count_nonzero(blob[:, a:b], axis=1)
            rows = np.flatnonzero(widths)
            if not rows.size:
                continue
            start, end = int(rows[0]), int(rows[-1])+1
            layers = [start]
            # 上方宽底座骤缩为另一锥尖，后面又变宽。反光带和锯齿不能作为切口。
            for r in np.flatnonzero(widths[1:] < .60*widths[:-1])+1:
                if (r-start >= 3 and end-r >= 3 and widths[r] and
                        not white[y+r, x+a:x+b].any() and widths[r+1:].max() > 1.6*widths[r]):
                    start = int(r)
                    layers.append(start)
            layers.append(end)
            for top, bottom in zip(layers, layers[1:]):
                # 远锥只占近锥的一部分宽度，各层独立计算底边中点和物理宽度。
                i, j, width, height = cv2.boundingRect(blob[top:bottom, a:b])
                if width >= 2 and height >= 3:
                    yield x+a+i, y+top+j, width, height, x, w


def _barriers(hsv):
    # 仅橙红区域成候选。黄网格、车顶黄标和白色车位线不能单独触发。
    core = cv2.inRange(hsv, (0, 110, 80), (15, 255, 255))
    if cv2.countNonZero(core) < 2:
        return
    color = cv2.inRange(hsv, (3, 76, 50), (16, 255, 255))
    color |= core
    white = cv2.inRange(hsv, (0, 0, 175), (179, 60, 255))
    # 横向水马或栏杆要求多行交替色带，排除整块车漆和反光。
    combined = cv2.morphologyEx(color | white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for x, y, w, h in _boxes(combined):
        if not (w >= 10 and h >= 5 and 1.1*h <= w <= 7*h):
            continue
        patch = np.s_[y:y+h, x:x+w]
        red = color[patch]
        if cv2.countNonZero(red) < .22*w*h or cv2.countNonZero(white[patch]) < .18*w*h:
            continue
        # 栏杆两侧的锥桶可能与色带相贴。按连续竖条定位栏杆边界，保留两侧的锥桶。
        solid = np.maximum(np.count_nonzero(red, axis=0), np.count_nonzero(white[patch], axis=0))
        left, right = max(_runs(solid >= .75*h), key=lambda p: p[1]-p[0], default=(0, 0))
        if right-left >= max(10, 1.1*h):
            red = red[:, left:right]
            x, w = x+left, right-left
        changes = np.count_nonzero(red[:, 1:] != red[:, :-1], axis=1)
        if np.count_nonzero(changes >= 3) >= .45*h:
            color[y:y+h, x:x+w] = 0
            yield x, y, w, h, '栏'
    # 只在上下都有橙色的白反光带上补洞，禁止穿过路面填补前后锥桶间的空隙。
    band = max(3, 2*(color.shape[0]//12)+1)
    bridge = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((band, 1), np.uint8),
                              borderType=cv2.BORDER_REPLICATE)
    # 反光带在亮路面上会带少许底色。补洞仍要求同列上下均出现锥身。
    white |= cv2.inRange(hsv, (0, 0, 205), (179, 84, 255))
    mask = color | (bridge & white)
    for x, y, w, h, group_x, group_w in _cone_boxes(mask, white):
        if not .15*h <= w <= 1.35*h:
            continue
        patch = np.s_[y:y+h, x:x+w]
        c = color[patch]
        if cv2.countNonZero(c) < .18*w*h or cv2.countNonZero(core[patch]) < max(4 if h == 3 else 2, .06*w*h):
            continue
        third = max(1, h//3)
        widths = np.count_nonzero(c, axis=1)
        stripe = white[patch][third:-third, w//3:w-w//3]
        tapered = (widths[:third].max() < .82*widths[-third:].max()
                   or widths[:third].mean() < .85*widths[-third:].mean())
        if not tapered and stripe.mean(axis=1).max() < 128:
            continue
        # 红车尾灯、黄网格边缘也会产生橙色小三角。两侧需有一侧露出路面。
        margin = max(3, min(10, w//2))
        field = hsv[max(0, y-2):y+h+3, max(0, group_x-margin):group_x+group_w+margin]
        area = field.shape[0]*field.shape[1]
        if (cv2.countNonZero(cv2.inRange(field, (144, 80, 0), (179, 255, 255))) > .10*area
                or cv2.countNonZero(cv2.inRange(hsv[patch], (0, 80, 128), (16, 255, 255))) < .10*w*h):
            continue
        road = cv2.inRange(field, (0, 0, 95), (179, 70, 245))
        yellow = cv2.inRange(field, (19, 75, 0), (30, 255, 255))
        left = min(group_x, margin)
        if (cv2.countNonZero(yellow) > .12*area or
                max(road[:, :left].mean(), road[:, left+group_w:].mean()) < 130):
            # 黄网格可以是锥桶的背景。仅在中间有白色反光带、上窄下宽且上下
            # 均有明亮橙色时接受。黄线和格底本身的锯齿、红车尾灯不算锥身。
            orange = cv2.inRange(hsv[patch], (4, 88, 135), (16, 255, 255))
            if (not tapered or h < 5 or stripe.mean(axis=1).max() < 110
                    or cv2.countNonZero(orange[:third]) < .10*w*third
                    or cv2.countNonZero(orange[-third:]) < .20*w*third):
                continue
            road |= yellow | cv2.inRange(field, (0, 0, 48), (179, 75, 245))
        if max(road[:, :left].mean(), road[:, left+group_w:].mean()) < 130:
            continue
        # 黑色底座可比最后一排橙色像素低几行。
        base = hsv[y+h:y+h+max(1, round(h*.15)), x:x+w, 2]
        h += int(np.cumprod(np.mean(base < 85, axis=1) > .55).sum())
        yield x, y, w, h, '锥'


def _windshield(glass, body):
    """车身可与邻车、地面阴影相连，单独找完整前窗及其下方成片的银灰引擎盖。"""
    height, width = glass.shape
    clear = cv2.morphologyEx(glass, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for x, y, w, h in _boxes(clear):
        if not (y < .2*height and h > .075*height and max(.08*width, 1.75*h) < w < 3.5*h):
            continue
        if cv2.countNonZero(clear[y:y+h, x:x+w]) < .58*w*h:
            continue
        hood = body[y+h:y+2*h, x:x+w]
        if hood.shape[0] < .4*h:
            continue
        # 低饱和的暖色路面也很亮，另要求接近中性灰或带天光的冷灰。
        silver = cv2.inRange(hood, (0, 0, 110), (179, 15, 255))
        silver |= cv2.inRange(hood, (89, 0, 110), (142, 90, 255))
        if cv2.countNonZero(silver) > .75*silver.size:
            return x, y, w, h
    return None


def _vehicles(hsv, fx=None, sides=()):
    # 车窗反射天光，车身银灰或深蓝。进入画面边缘后仍需保留近车占用。
    glass = cv2.inRange(hsv, (92, 74, 18), (135, 255, 165))
    if cv2.countNonZero(glass) < 8:
        return
    mask = cv2.inRange(hsv, (89, 10, 0), (142, 255, 218))
    # 裁剪区上两行偶有一条天光横跨多辆车。仅保留下方仍有车身支持的列，
    # 防止闭运算把远车、相邻彩车连成过宽的轮廓。玻璃原图不变。
    unsupported = np.count_nonzero(mask[2:7], axis=0) < 2
    if np.count_nonzero(mask[:2, unsupported]) > .08*mask.shape[1]:
        mask[:2, unsupported] = 0
    for i, j, u, v in sides:
        # 车门色块一般不含保险杠，沿两端稍作扩张，避免将余下的轮毂单独报成车。
        pad = round(.08*u)
        mask[:j+v, max(0, i-pad):i+u+pad] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for x, y, w, h in _boxes(mask, include_clipped=True):
        if w < 9 or h < 8 or not .65*h < w < 6*h:
            continue
        patch = np.s_[y:y+h, x:x+w]
        upper_glass = cv2.countNonZero(glass[patch][:h//2])
        if upper_glass < .035*w*h:
            continue
        at_base = y+h == mask.shape[0]
        if fx is not None and y < .13*mask.shape[0] and h >= .25*mask.shape[0]:
            window = _windshield(glass[patch], hsv[patch])
            if window is not None:
                i, j, u, v = window
                depth = fx*_WINDSHIELD_WIDTH/u
                # 远一点或未触底时只用接近正面的前窗。斜侧窗的宽度不能估深。
                centered = abs(x+i+.5*u-.5*mask.shape[1]) < .65*fx
                frontal = at_base or (u >= 2*v and w < 1.8*h)
                if (.6 < depth < 6.25 and (depth < 4.5 or u > 2.5*v)
                        and (centered or depth < 2.5) and frontal):
                    yield x+i, y+j, u, v, '前窗'
                    continue
        if cv2.countNonZero(mask[patch]) < .39*w*h:
            continue
        base = hsv[patch][h//2:, :, 2]
        # 近车一部分轮胎可能已在画面外，仍需大块车窗、车漆和剩余暗部同时成立。
        partial = at_base and h > .75*mask.shape[0] and upper_glass > .09*w*h
        if np.count_nonzero(base < 100) < (.022 if partial else .035)*w*h or np.ptp(base) < 40:
            continue
        # 路面阴影或红车的车窗不能单独构成车体。
        body = hsv[patch]
        if cv2.countNonZero(cv2.inRange(body, (145, 70, 0), (179, 255, 255))) > w*h*.10:
            continue
        # 轮毂与阴影、深蓝色网格会粘在一起。玻璃下方必须能看到大块车漆。
        middle = body[h//4:3*h//4]
        finish = cv2.inRange(middle, (0, 0, 105), (179, 90, 255))
        finish |= cv2.inRange(middle, (90, 72, 95), (133, 220, 190))
        clipped = x == 0 or x+w == mask.shape[1] or at_base
        if cv2.countNonZero(finish) < (.22 if clipped else .12)*finish.size:
            continue
        if clipped and (h < 20 or upper_glass < .06*w*h):
            continue
        if clipped and y+h < mask.shape[0]:
            # 只露出挡风玻璃的侧相机不提供车底，避免把玻璃下沿投影成第二辆车。
            middle_glass = glass[patch][h//3:2*h//3]
            if cv2.countNonZero(middle_glass) > .55*middle_glass.size:
                continue
        # 高饱和蓝色玻璃和车底阴影之外，网格块可向下多连几十行。去掉孤立细尾。
        if (h >= 32 or (h >= 24 and not clipped and w < 3*h)) and y+h < mask.shape[0]:
            rows = np.flatnonzero(np.count_nonzero(glass[patch], axis=1) >= .16*w)
            if rows.size and rows[-1] >= .5*h:
                h = min(h, int(rows[-1])+3)
        yield x, y, w, h, '车'


def _paint_mask(hsv):
    paint = cv2.inRange(hsv, (0, 90, 27), (7, 255, 255))
    paint |= cv2.inRange(hsv, (139, 72, 22), (179, 255, 255))
    paint |= cv2.inRange(hsv, (38, 100, 45), (90, 255, 255))
    paint |= cv2.inRange(hsv, (95, 200, 155), (133, 255, 255))
    return paint


def _painted(hsv):
    """仅提取避障轮廓，不要求车门编号可见。黄网格、橙锥和天空反光单独不能成车。"""
    paint = _paint_mask(hsv)
    if cv2.countNonZero(paint) < 10:
        return
    # 只用轮胎和玻璃补齐车漆空洞，避免暗色方格并入车底导致测距过近。
    mask = paint | cv2.inRange(hsv, (88, 35, 0), (145, 255, 190))
    mask |= cv2.inRange(hsv, (0, 0, 0), (179, 255, 48))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    for x, y, w, h in _boxes(mask):
        if w < 10 or h < 7 or not .65*h <= w <= 5.9*h:
            continue
        body = paint[y+h//3:y+h, x:x+w]
        if cv2.countNonZero(body) < .08*w*h:
            continue
        # 银车遮住红车时轮廓可能相连。一侧只有车灯的颜色不能吞掉前面的银车。
        if min(cv2.countNonZero(body[:, :w//2]), cv2.countNonZero(body[:, w//2:])) < .015*w*h:
            continue
        if cv2.countNonZero(mask[y:y+h, x:x+w]) < .4*w*h:
            continue
        if np.mean(hsv[y:y+h//2, x:x+w, 2] < 145) < .18:
            continue
        yield x, y, w, h, '彩车'

    # 近景彩车的暗轮胎可能与整片网格连通，改由完整车漆和上窗独立成框。
    panel = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    panel = cv2.morphologyEx(panel, cv2.MORPH_OPEN, kernel)
    for x, y, w, h in _boxes(panel):
        if h < max(18, .16*hsv.shape[0]) or not 1.4*h <= w <= 5.*h:
            continue
        if cv2.countNonZero(paint[y:y+h, x:x+w]) < .26*w*h:
            continue
        glass = cv2.inRange(hsv[y:y+h//2, x:x+w], (90, 60, 15), (135, 255, 155))
        if cv2.countNonZero(glass) >= .05*w*h:
            yield x, y, w, h, '侧身'


def _overlap(a, b):
    """候选框 a 与已接受车身 b 的重合度，远景小框不能否掉整个近景银车。"""
    x, y, w, h = a
    i, j, u, v = b
    dx = max(0, min(x+w, i+u)-max(x, i))
    dy = max(0, min(y+h, j+v)-max(y, j))
    # 同时要求覆盖小框的四成、候选框的两成，防止车轮与网格合并后框变大。
    return dx*dy/max(.5*w*h, min(w*h, u*v))


def _side_center(hsv, camera, top, x, y, w, h):
    """由两处车门下沿估计可见侧面，沿法线向车内平移半车宽。"""
    paint = _paint_mask(hsv[y:y+h, x:x+w])
    pixels = []
    for mid in (.25, .75):
        columns = paint[:, int((mid-.09)*w):int((mid+.09)*w)]
        if np.count_nonzero(columns.any(axis=0)) < .6*columns.shape[1]:
            return None
        bottom = h-1-np.median(np.argmax(columns[::-1], axis=0))
        # 车门下沿离地约为可见车身高度的四分之一。
        pixels.append([x+w*mid, top+y+bottom+.23*h])
    a, b = camera.ground(pixels)
    along = b-a
    span = math.hypot(*along)
    if not 1.5 < span < 3.4:
        return None
    normal = np.array([-along[1], along[0]])/span
    mid = (a+b)/2
    return mid+normal*np.sign((mid-camera.origin[:2]) @ normal)*(CAR_WIDTH/2)


def _wheel_tip(hsv, x, y, w, h):
    """开运算会削掉圆轮胎最底下一行。仅两处独立胎尖均接上轮廓时还原它。"""
    if y+h >= hsv.shape[0]:
        return 0
    dark = hsv[y+h-1:y+h+1, x:x+w, 2] < 90
    tips = np.flatnonzero(dark[1])
    return int(2 <= len(tips) <= .25*w and tips[0] < .4*w and tips[-1] > .6*w
               and dark[0, tips].all() and np.count_nonzero(dark[0]) > len(tips)
               and len(_runs(dark[1])) == 2)


def _hidden_side(hsv, sides, x, y, w, h):
    """仅半幅侧身可见时，根据外侧轮胎、车窗和遮挡边界补全车心。"""
    if not sides or not .8*h < w < 1.9*h:
        return 0
    # 只校正由相邻彩车遮挡截断的银车，不能补出完全被挡的目标。
    full = round(h*CAR_LENGTH/1.7)
    for i, j, u, v in sides:
        pad = round(.08*u)
        if j+v <= y+h or j > y+.4*h:
            continue
        if x+w == i-pad:
            sign = 1
        elif x == i+u+pad:
            sign = -1
        else:
            continue
        body = hsv[y:y+h, x:x+w][:, ::sign]
        # 可见边缘向内约六分之一车长应有一只轮胎，玻璃延伸至另一边。
        tire = np.flatnonzero(body[-1, :, 2] < 90)
        window = cv2.inRange(body[:h//2, -2:], (92, 74, 18), (135, 255, 165))
        if (tire.size and .1*full < tire.mean() < .25*full and tire[-1] < .75*w and
                cv2.countNonZero(window) >= .2*window.size):
            return sign*(full-w)
    return 0


def _detections(image, camera, t):
    # 不把地平线上天空的蓝色反光并入车窗，避免引擎盖与近车相连。
    top = max(0, int(camera.cy)+2)
    roi = image[top:int(camera.h*.86)]
    if not roi.size:
        return
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    cars = []
    painted = list(_painted(hsv))
    sides = [box[:4] for box in painted if box[4] == '侧身']
    # 先保留原图中的完整目标。若两车的车窗相连，再去掉彩车侧身找其旁边露出的银车。
    split = _vehicles(hsv, camera.fx, sides) if sides else ()
    silver = sorted(_vehicles(hsv, camera.fx), key=lambda b: (b[1], -b[2]*b[3]))
    for x, y, w, h, category in (*painted, *_barriers(hsv), *silver, *split):
        # 近车的三角后窗有时与整块侧窗分离，又同时触到侧边和底边。
        # 仅在本镜头同一位置已有完整侧窗及车身时，剔除这个小碎片。
        if (category == '车' and y > .2*hsv.shape[0] and y+h == hsv.shape[0]
                and (x == 0 or x+w == hsv.shape[1])
                and any(b[4] == '车' and b[1] < .1*hsv.shape[0] and b[3] > .5*hsv.shape[0]
                        and _overlap((x, y, w, h), b[:4]) > .08 for b in silver)):
            continue
        if category == '前窗':
            if any(_overlap((x, y, w, h), box) > .4 for box in cars):
                continue
            # 不能将车窗下沿当成地面投影。按前窗宽约占车宽的 78% 估深，再补窗到车心的距离。
            depth = camera.fx*_WINDSHIELD_WIDTH/w
            direction = camera.forward + camera.right*((x+.5*w-camera.cx)/camera.fx)
            center = camera.origin[:2] + direction*(depth+.12*CAR_LENGTH)
            cars.append((x, y, w, h))
            yield Hazard(*map(float, center), 2.5, 0., 0., 'vehicle', t)
            continue
        wheels = category in ('车', '彩车') and _wheel_tip(hsv, x, y, w, h)
        h += wheels
        hidden = _hidden_side(hsv, sides, x, y, w, h) if category == '车' else 0
        foot = camera.ground([[x+(w-1+hidden)/2, top+y+h-1]])[0]
        ray = foot - camera.origin[:2]
        distance = math.hypot(*ray)
        if not 1.1 < distance <= 21.0:
            continue
        if category == '侧身' and distance > 10.:
            continue
        depth = float(ray @ camera.forward)
        width, height = (w+abs(hidden))*depth**2/(camera.fx*distance), h*depth/camera.fy
        if category in ('车', '彩车', '侧身'):
            clipped_base = category == '车' and y+h == hsv.shape[0]
            if not ((.7 if clipped_base else 1.05) <= width <= 5.6 and .97 <= height <= 2.25):
                continue
            if any(_overlap((x, y, w, h), box) > .4 for box in cars):
                continue
            # 窄面视为车头/尾，宽面视为侧身，估算车心而非用车底压在线上。
            # 宽侧身驶出视场时，宽度投影会随观察角度缩短。保留车身高宽比反映的
            # 侧向尺度，避免将同一辆车的车心从偏移半车宽外推到半个车长。
            extent = max(width, min(w*depth/camera.fx, w/h*1.55)) if wheels else width
            offset = np.interp(extent, [CAR_WIDTH, 3.6], [CAR_LENGTH/2, CAR_WIDTH/2])
            if clipped_base:
                # 车头已经进入图像下缘，截断的宽度与底边不能再外推半个车长。
                offset = CAR_WIDTH/2
            center = foot + ray*(offset/distance)
            if category != '车':
                if category == '侧身':
                    side = _side_center(hsv, camera, top, x, y, w, h)
                    if side is not None:
                        center = side
                cars.append((x, y, w, h))
                yield Hazard(*map(float, center), .5*math.hypot(CAR_LENGTH, CAR_WIDTH), 0., 0., 'parked', t)
            else:
                cars.append((x, y, w, h))
                yield Hazard(*map(float, center), 2.5, 0., 0., 'vehicle', t)
        elif ((category == '锥' and .12 <= width <= .95 and .26 <= height <= 1.4)
              or (category == '栏' and .65 <= width <= 4.6 and .28 <= height <= 1.75)):
            yield Hazard(*map(float, foot), max(.23, width*.56), 0., 0., 'barrier', t)


def _expiry(h, here):
    if not h.confirmed:
        # 远景小目标可能要等本车前进一米才会投影到下一行。保留候选直到新图像
        # 到来，复用同一帧仍不算独立确认，近景无证据的候选照常快速过期。
        if h.kind == 'barrier' and math.hypot(h.x-here[0], h.y-here[1]) >= 15.:
            return .95
        return .55
    if h.kind == 'barrier':
        return 5.
    if h.kind == 'parked' and not h.moving:
        return 4.
    return .9 if h.moving else 2.5


def _car_gate(a, b, origin):
    """远景相机切换时允许沿视线的深度误差，横向相邻的车仍要分开。"""
    if a.kind != b.kind:
        return 2.15
    dx, dy = a.x-origin[0], a.y-origin[1]
    depth = math.hypot(dx, dy)
    if abs(dx*(b.y-a.y)-dy*(b.x-a.x)) > 1.3*depth:
        return 2.15
    far = max(depth, math.hypot(b.x-origin[0], b.y-origin[1]))
    return min(CAR_LENGTH-.25, 2.15+.19*max(0., far-9.))


class _PaintAnchor:
    """仅用彩车的独立实测车心判断静止和驶离，不能把平滑历史算成静止证据。"""

    def __init__(self):
        self.center = None
        self.recent = []

    def refine(self, raw, estimate, stationary, camera):
        t = raw.seen_s
        xy = raw.x, raw.y
        self.recent = [(s, p) for s, p in self.recent if t-s <= 1.35]
        if not self.recent:
            self.center = None
        self.recent.append((t, xy))
        if len(self.recent) < 2 or not estimate.confirmed:
            return estimate

        # 已有多视角停车图时也需两次车漆实测相符。未建图时以短窗内的稳定簇为准。
        # 坐标固定，避免缓慢起步的车拖着锚点一直移动。
        prior = self.recent[-2][1]
        if self.center is None:
            if stationary:
                nearest = min(stationary, key=lambda p: math.dist(p, xy))
                # 同一车的车轮框和侧身框可交替出现。允许夹杂偏远的投影，
                # 已有运动记录时则需至少三次实测回到同一小片区域。
                # 地图车心和图像投影都有误差。用当前点关联地图，独立观测之间
                # 仍要求紧密成簇，避免同一簇在关联半径边缘被拆开。
                near = [s for s, p in self.recent if math.dist(p, xy) <= .45]
                if (math.dist(nearest, xy) <= 1.15 and len(near) >= 2 and
                        (not estimate.moving or (len(near) >= 3 and t-near[0] >= .4))):
                    self.center = nearest
            if self.center is None and len(self.recent) >= 4 and t-self.recent[0][0] >= .45:
                points = [p for _, p in self.recent]
                middle = tuple(np.median(points, axis=0))
                if (math.dist(points[0], xy) <= .35 and
                        all(math.dist(p, middle) <= .45 for p in points)):
                    self.center = middle
            if self.center is None:
                return estimate

        distance = math.dist(xy, self.center)
        if distance > .85:
            dx, dy = xy-camera.origin[:2]
            side = abs(dx*(raw.y-self.center[1])-dy*(raw.x-self.center[0]))/max(.1, math.hypot(dx, dy))
            step = _depth_step(raw, camera)
            vel = self._departing(distance)
            # 车心和当前车底的定位各有误差。纯纵深变化需额外越过约一行像素，
            # 横向驶离的误差小些；真实车体始终保留，尚未解锁时只抑制错误外推。
            uncertainty = min(step, .7 if side >= 1.2 else 1.8)
            if vel is not None and distance >= .85+uncertainty:
                self.center = None
                self.recent.clear()
                return replace(estimate, x=raw.x, y=raw.y, vx=float(vel[0]), vy=float(vel[1]),
                               moving=True)
            # 交替单相机测量时，远景沿视线的跳变优先采用已平滑的观测。
            # 近处或横向偏移仍按最新车体位置保留占用，持续偏离则重新建锚。
            if distance > 1.25 and math.dist(prior, self.center) > 1.25:
                self.center = None
            if step > .4 and side < .65 and not estimate.moving:
                return estimate
            return replace(estimate, x=raw.x, y=raw.y, moving=False, vx=0., vy=0.)
        x, y = self.center
        return replace(estimate, x=.7*x+.3*raw.x, y=.7*y+.3*raw.y, moving=False, vx=0., vy=0.)

    def _departing(self, distance):
        # 连续三步都应远离原位置。转弯时单次深度跳变可达数米，不能据幅度缩短观察窗。
        minimum = 4
        if len(self.recent) < minimum:
            return None
        t, xy = self.recent[-1]
        section = self.recent[-minimum:]
        if math.dist(section[0][1], xy) < .30:
            section = self.recent  # 低速驶离时扩大观测窗口。
        s, start = section[0]
        vel = np.subtract(xy, start)/(t-s)
        speed = math.hypot(*vel)
        # 仅在车身边缘小幅连续漂移不足以证明驶离。真实位移需解释锚点偏差的大部分，
        # 并且运动方向和驶离方向一致。
        if (speed*(t-s) < max(.75, .70*distance) or not .2 < speed <= 12.
                or vel @ np.subtract(xy, self.center) <= .85*speed*distance):
            return None
        # 从锚点一侧跳到另一侧时，整段拟合也可能呈单向移动。至少要有两帧
        # 在驶离方向上，且最后一步继续远离，不能把切换视角的跨点跳变当成起步。
        previous = np.subtract(section[-2][1], self.center)
        if (np.subtract(start, self.center) @ vel < -.35*speed
                or previous @ vel <= 0. or math.hypot(*previous) >= distance):
            return None
        # 视角切换时，平移可能全来自最后一步，或前一步和后一步互相抵消。
        if all(np.subtract(b, a) @ vel > .25*(u-v)*speed**2
               for (v, a), (u, b) in zip(section, section[1:])):
            return vel
        return None


def _depth_step(hit, camera):
    """底部像素竖直移动一行时的地面距离变化，随测距及镜头焦距调整。"""
    ray = (hit.x, hit.y)-camera.origin[:2]
    return math.hypot(*ray)*max(0., ray @ camera.forward)/(camera.fy*camera.origin[2])


def _receding_jitter(h, camera, stationary, ego_velocity):
    """车已在停车图上，远处车底的两三行误差可让它随本车一起远离。"""
    if not h.moving or not stationary:
        return False
    dx, dy = h.x-camera.origin[0], h.y-camera.origin[1]
    distance = math.hypot(dx, dy)
    if dx*ego_velocity[0]+dy*ego_velocity[1] >= -.15*distance:
        return False
    # 仅针对沿视线向远处漂移的彩车，接近、横穿以及银车均不受影响。
    if dx*h.vx+dy*h.vy <= 0. or abs(dx*h.vy-dy*h.vx) > .85*distance:
        return False
    step = _depth_step(h, camera)
    if step < .45:
        return False
    depth_gate = min(CAR_LENGTH, .85+2.7*step)
    return any(math.hypot(h.x-x, h.y-y) <= depth_gate and
               abs(dx*(h.y-y)-dy*(h.x-x)) < .65*distance for x, y in stationary)


def _barrier_gate(old, hit, camera):
    """只沿视线容许一行的测距误差，紧邻的并排锥桶仍分别跟踪。"""
    dx, dy = hit.x-camera.origin[0], hit.y-camera.origin[1]
    side = abs(dx*(old.y-hit.y)-dy*(old.x-hit.x))/max(.1, math.hypot(dx, dy))
    if side > .35:
        return .85
    return max(.85, min(1.8, 1.1*_depth_step(hit, camera)))


def _update(track, hit, camera, paint):
    """同一世界系短窗估速。已确认移动的车短暂停下时保留身份，速度回落。"""
    old = track[-1]
    window = 1.35 if hit.kind == 'parked' and not old.moving else 1.
    history = [a for a in track if hit.seen_s-a.seen_s <= window]
    if hit.kind == 'vehicle' and len(history) < 2:
        # 低帧率或短暂遮挡时，三个独立观测可能刚好跨过一秒。
        history = [a for a in track[-2:] if hit.seen_s-a.seen_s <= _SILVER_HISTORY_S]
    if old.kind == 'parked' and hit.kind == 'vehicle' and not old.moving and history:
        # 反光或角度变化可能仅剩玻璃和轮胎可见。短暂失色不改变跟踪策略。
        hit = replace(hit, kind=old.kind, radius=old.radius)
    if hit.kind == 'parked' and not old.moving:
        # 首次看清彩色车漆时，之前的银灰轮廓不提供彩车的位移证据。
        history = [a for a in history if a.kind == 'parked']
    moving = old.moving
    vx, vy = 0., 0.
    if hit.kind != 'barrier' and len(history) >= 2:
        seq = history + [hit]
        span = hit.seen_s-seq[0].seen_s
        if span >= .30:
            times = np.array([a.seen_s for a in seq])
            dt = times-times.mean()
            xy = np.array([(a.x, a.y) for a in seq])
            # 平滑后的车心会把一次视角跳变拖成连续多帧的假运动。判断彩车首次
            # 起步时使用各帧原始测量，已确认运动的跟踪仍按原有窗口更新。
            if hit.kind == 'parked' and not moving and paint is not None:
                raw = dict(paint.recent)
                xy = np.array([raw.get(a.seen_s, (a.x, a.y)) for a in seq])
            vel = (dt @ xy) / (dt @ dt)
            residual = xy-xy.mean(axis=0)-dt[:, None]*vel
            speed = math.hypot(*vel)
            travel = speed*span
            threshold = .36 if moving else .85
            if not moving:
                dx, dy = hit.x-camera.origin[0], hit.y-camera.origin[1]
                side = abs(dx*vel[1]-dy*vel[0])*span/max(.1, math.hypot(dx, dy))
                # 远景静止目标的车底可能数帧停在同一像素，投影结果会跟着本车走。
                # 只提高纯纵深运动的门槛，横穿车辆仍用原有的短窗快速确认。
                if hit.kind == 'parked':
                    threshold = 1.9 if side >= 1.2 else 3.0
                    # 近处明确横穿仍可三帧确认。远景或沿视线变化时，多观察一步，
                    # 要求原始位置每一步都沿拟合方向前进，避免把跨镜头跳点当成起步。
                    prior = (old.x-seq[0].x, old.y-seq[0].y)
                    steps = np.diff(xy, axis=0)
                    # 低帧率或慢速接近时，像素量化会让单步位移忽正忽负。
                    # 有接近一秒的连续直线证据且没有一次位移占绝大多数时，用整窗拟合。
                    if (span >= .95 and np.max(np.linalg.norm(residual, axis=1)) <= min(.45, .22*travel)
                            and np.max(np.linalg.norm(steps, axis=1)) < .75*travel):
                        threshold = min(threshold, 1.75*span)
                    elif (prior @ vel < .15*speed*travel
                            or (len(seq) < 4 and span < .95 and (_depth_step(hit, camera) > .5 or side < 1.2))
                            or np.any(steps @ vel < .15*speed**2*np.diff(times))):
                        threshold = math.inf
                    if side < 1.5:
                        # 只有一行多的地面投影变化时，不能靠稀疏拟合降低起步门槛。
                        threshold = max(threshold, 1.8*_depth_step(hit, camera))
                elif (len(seq) == 3 and _depth_step(hit, camera) > 1.
                      and np.linalg.norm(np.diff(xy, axis=0), axis=1).max() > .8*travel):
                    # 远车每像素超过一米，单次底边跳变不能当成连续高速运动。
                    threshold = math.inf
                elif side < .65:
                    threshold = max(threshold, 1.15*_depth_step(hit, camera))
            if travel >= threshold and speed <= 12 and np.mean(residual**2) <= .32:
                moving = True
                vx, vy = map(float, vel)
    elif hit.kind == 'vehicle' and old.moving and history:
        # 低帧率下漏掉一帧就可能只剩两次观测。必须有沿原运动方向的实测位移，
        # 才能续用短窗速度。确实停下的车仍回落至零。
        dt = hit.seen_s-old.seen_s
        dx, dy = hit.x-old.x, hit.y-old.y
        if (dt > .25 and math.hypot(dx, dy) > .36
                and dx*old.vx+dy*old.vy > 0 and math.hypot(dx-old.vx*dt, dy-old.vy*dt) < 1.5):
            vx, vy = .4*old.vx+.6*dx/dt, .4*old.vy+.6*dy/dt
    if hit.kind == 'barrier':
        # 远景底边一像素即可引起米级误差。接近时逐步提高新观测权重。
        hit = replace(hit, x=.45*old.x+.55*hit.x, y=.45*old.y+.55*hit.y)
    elif hit.kind == 'parked' and not moving and history:
        hit = replace(hit, x=.6*old.x+.4*hit.x, y=.6*old.y+.4*hit.y)
    track[:] = history + [replace(hit, vx=vx, vy=vy, moving=moving, confirmed=True, track_id=old.track_id)]


def _silver_views(hits, cameras):
    """镜头交界处有时只拍到半个车身。先处理截断副本，防止它抢走另一条轨迹。"""
    views = [(h, key) for h, key in hits if h.kind == 'vehicle']
    if len(views) < 2:
        return hits
    discard = set()
    for h, key in views:
        camera = cameras[key]
        # 以较居中的视角为准。另一个相机要落在图像边缘，并指向同一车宽范围内。
        u = camera.project([(h.x, h.y)])[0, 0]
        if not (u < .18*camera.w or u > .82*camera.w):
            continue
        neighbors = [(g, k) for g, k in views if g is not h
                     and math.hypot(g.x-h.x, g.y-h.y) < .8*CAR_LENGTH]
        if len(neighbors) != 1:
            continue
        g, k = neighbors[0]
        other = cameras[k]
        center = other.project([(g.x, g.y)])[0, 0]
        if k == key or not .25*other.w < center < .75*other.w or abs(center-other.cx) >= other.fx:
            continue
        dx, dy = g.x-other.origin[0], g.y-other.origin[1]
        if abs(dx*(g.y-h.y)-dy*(g.x-h.x)) < CAR_WIDTH*math.hypot(dx, dy):
            discard.add((h, key))
    return [item for item in hits if item not in discard]


class HazardTracker:
    """每轮创建一个实例。observe 单线程调用，控制端可直接读取不可变 snapshot。"""

    def __init__(self):
        self.snapshot = ()
        self._last = -math.inf
        self._here = (0., 0.)
        self._previous = {}
        self._tracks = {}
        self._paint = {}
        self._next = 1

    def observe(self, sample, images, stationary=()):
        t = sample["scene_status"]["used_time"]
        if not math.isfinite(t) or t <= self._last:
            return self.snapshot
        pose = sample["pose_gnss"]
        here = pose["pos_x"], pose["pos_y"], pose["ori_z"]
        ego_velocity = tuple((a-b)/(t-self._last) for a, b in zip(here[:2], self._here))
        self._last, self._here = t, here[:2]
        hits, repeated, cameras = [], {}, {}
        for cam in sample["sensor"]["ego_rgb_cams"]:
            key = cam["id"]
            frame = images.get(key)
            if frame is None or not frame.size:
                continue
            token = zlib.crc32(np.ascontiguousarray(frame[frame.shape[0]//2:int(frame.shape[0]*.86)]))
            prior = self._previous.get(key)
            if prior and token == prior[0]:
                _, origin, ids, captured = prior
                if (math.dist(here[:2], origin[:2]) < .08 and
                        abs(math.remainder(here[2]-origin[2], 360)) < .8):
                    for i in ids:
                        repeated[i] = max(captured, repeated.get(i, -math.inf))
                continue
            self._previous[key] = (token, here, set(), t)
            camera = Camera(cam, pose, frame.shape)
            cameras[key] = camera
            for hit in _detections(frame, camera, t):
                hits.append((hit, key))

        # 静止占用可由相同姿态的复用图保留。运动银车必须用真实采样时刻，
        # 不能因某一路相机卡帧而清零速度、覆盖另一个镜头的有效观测。
        dormant = set()
        for i, track in list(self._tracks.items()):
            h = track[-1]
            coasting = h.kind == 'vehicle' and h.moving and math.hypot(h.vx, h.vy) > .35
            if i in repeated and not coasting and (not h.moving or t-h.seen_s > .25):
                track[-1] = replace(h, seen_s=t, vx=0., vy=0.)
            elif t-h.seen_s > _expiry(h, here):
                if coasting and t-h.seen_s <= _SILVER_HISTORY_S:
                    # 过期后只留短时关联依据，不能把外推结果当成实测障碍送给规划。
                    dormant.add(i)
                    continue
                del self._tracks[i]
                self._paint.pop(i, None)
        # 所有相机共用世界坐标系，按预测位置一对一关联。同帧跨相机不重复确认。
        hits = _silver_views(hits, cameras)
        hits.sort(key=lambda item: item[0].kind == 'vehicle')
        pairs = []
        for j, (hit, key) in enumerate(hits):
            for i, track in self._tracks.items():
                a = track[-1]
                if (hit.kind == 'barrier') != (a.kind == 'barrier'):
                    continue
                if a.kind == 'vehicle' and a.moving and hit.kind == 'parked':
                    # 银车经过彩车时会短暂被遮住。不能把彩车车心接到移动银车轨迹上。
                    continue
                dt = t-a.seen_s
                distance = math.hypot(hit.x-a.x-a.vx*dt, hit.y-a.y-a.vy*dt)
                gate = (_barrier_gate(a, hit, cameras[key]) if hit.kind == 'barrier'
                        else min(3.8, 1.35+8*dt))
                if i in dormant:
                    if hit.kind != 'vehicle' or distance >= 1.5:
                        continue
                    distance += 1.  # 真实活跃轨迹优先
                elif hit.kind != a.kind:
                    gate = min(gate, 1.35 if a.moving else 2.15)
                    if a.kind == 'parked' and a.confirmed and hit.kind == 'vehicle':
                        # 仅近乎原位的无色轮廓可以补位，旁边驶出的银车独立跟踪。
                        gate = min(gate, .5*CAR_WIDTH)
                elif a.kind == 'parked' and not a.moving:
                    gate = _car_gate(a, hit, here)
                    # 稀疏观测横穿时，平滑车心的滞后量可能大过匹配距离。
                    # 仅未建立静止锚点时允许用最后一次独立测量补救。
                    anchor = self._paint.get(i)
                    if dt > .35 and anchor and anchor.center is None and anchor.recent and distance > gate:
                        distance = min(distance, math.dist((hit.x, hit.y), anchor.recent[-1][1])+.2)
                elif a.kind == 'vehicle' and not a.moving:
                    # 远景车底跳动一行可能比两帧实际位移更大，不能把上一帧丢在原地。
                    gate = max(gate, _car_gate(a, hit, here))
                elif a.kind == 'vehicle' and a.moving and dt > .25:
                    # 短暂遮挡后目标可能已刹停，预测位置不再可靠，优先匹配匀速解。
                    distance = min(distance, math.hypot(hit.x-a.x, hit.y-a.y)+.5)
                if distance <= gate:
                    pairs.append((distance + (1. if hit.kind != a.kind else 0.), j, i))
        assigned = {}
        for _, j, i in sorted(pairs):
            if j in assigned or i in assigned.values():
                continue
            hit, key = hits[j]
            _update(self._tracks[i], hit, cameras[key], self._paint.get(i))
            dormant.discard(i)
            assigned[j] = i
        # 同一镜头最后一次实测一直未变，且其他镜头也没接手，可按原处占用。
        # 交接之前的旧镜头不能重置后续运动，短时复用也不生成新速度样本。
        for i, captured in repeated.items():
            if i in self._tracks and t-captured > .6:
                h = self._tracks[i][-1]
                if h.kind == 'vehicle' and h.moving and h.seen_s == captured:
                    self._tracks[i][-1] = replace(h, seen_s=t, vx=0., vy=0.)
                    dormant.discard(i)
        for j, (h, cam) in enumerate(hits):
            if j not in assigned:
                # 视场重叠处的同一车只建一条轨迹。相邻锥桶不能互相吞并。
                if h.kind == 'barrier':
                    # 每台相机对同一轨迹最多贡献一个轮廓，重叠视场优先匹配最近的。
                    occupied = {i for k, i in assigned.items() if hits[k][1] == cam}
                    near = [(math.hypot(h.x-hits[k][0].x, h.y-hits[k][0].y), i)
                            for k, i in assigned.items() if i not in occupied and hits[k][0].kind == 'barrier']
                    nearby = min(((d, i) for d, i in near if d < .6), default=(None, None))[1]
                else:
                    nearby = next((i for k, i in assigned.items() if hits[k][1] != cam and
                                   hits[k][0].kind != 'barrier' and
                                   math.hypot(h.x-hits[k][0].x, h.y-hits[k][0].y) <
                                   _car_gate(h, hits[k][0], here)), None)
                if nearby is None:
                    nearby = self._next
                    self._next += 1
                    self._tracks[nearby] = [replace(h, track_id=nearby)]
                elif h.kind == 'parked':
                    # 两个视角的纵深误差往往方向不同。合并到同一次观测，不增加确认票数。
                    track = self._tracks[nearby]
                    a = track[-1]
                    if a.kind == 'parked' and not a.moving:
                        weight = .2 if len(track) > 1 else .5
                        track[-1] = replace(a, x=a.x+weight*(h.x-a.x), y=a.y+weight*(h.y-a.y))
                assigned[j] = nearby
            self._previous[cam][2].add(assigned[j])
        # 每条轨迹每个时间点只取一次真实车漆观测。银车、复用图像及地图补位均不参与。
        refined = set()
        for j, i in assigned.items():
            raw, key = hits[j]
            track = self._tracks[i]
            if i not in refined and raw.kind == track[-1].kind == 'parked':
                anchor = self._paint.setdefault(i, _PaintAnchor())
                # 重叠视场的深度偏差往往方向相反。对同一目标的实测值等权合并，
                # 避免把交替选中的相机偏差误当成速度，同时仍只计一次观测。
                views = [hits[k][0] for k, idx in assigned.items() if idx == i and hits[k][0].kind == 'parked']
                if len(views) > 1:
                    raw = replace(raw, x=sum(h.x for h in views)/len(views), y=sum(h.y for h in views)/len(views))
                estimate = anchor.refine(raw, track[-1], stationary, cameras[key])
                if _receding_jitter(estimate, cameras[key], stationary, ego_velocity):
                    # 保留本次实测占用，不把不足以判别起步的位移外推到新的路线。
                    estimate = replace(estimate, moving=False, vx=0., vy=0.)
                track[-1] = estimate
                refined.add(i)
        self.snapshot = tuple(track[-1] for i, track in self._tracks.items() if i not in dormant)
        return self.snapshot
