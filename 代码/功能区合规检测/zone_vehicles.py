"""功能区水平车载相机的车体、车号框和外观候选。仅使用本帧 BGR 图像。"""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def _appearance(patch, aspect):
    height, width = patch.shape[:2]
    if height < 12:
        return None, None
    hue, sat, val = cv2.split(patch[height//6:round(height*.78)])
    paint = (sat >= 150) & (val > 76)
    # 红漆受蓝色场地反光后偏紫，暗部饱和度也会降低。
    red = ((sat >= 80) & (val > 50) & ((hue < 10) | (hue >= 150))).mean()
    blue = (paint & (hue >= 96) & (hue < 133)).mean()
    green = (paint & (hue >= 42) & (hue < 92)).mean()
    yellow = (paint & (hue >= 14) & (hue < 40)).mean()
    # 训练场所见三轮车为黄顶、绿色下车体。远景抗锯齿会显著降低饱和度。
    # 还要检查颜色上下位置和车体比例，不能仅凭窄车身或黄色编号牌推断车型。
    u, s, v = cv2.split(patch[:, width//8:width-width//8])
    warm = ((u >= 12) & (u < 42) & (s >= 30) & (v > 70))[:height//3].mean()
    lower = ((u >= 42) & (u < 92) & (s >= 38) & (v > 40))[height//3:height*3//4].mean()
    # 背光时蓝色地面和阴影会占掉部分车身；同时核对暖色顶棚和暗绿车体。
    dark_green = ((u >= 42) & (u < 96) & (s >= 28) & (v > 14))[height//3:height*3//4].mean()
    canopy = warm > .24 and dark_green > .05 and blue < .43
    bright = warm > .07 and lower > .08 and blue < .26
    if (canopy or bright) and red < .16 and aspect < 2.8:
        return "三轮车", None
    if warm > .24 and blue < .43 and red < .16:
        return None, None
    if red > .18 and max(blue, yellow, green) < .34:
        return ("小轿车" if 1.05 <= aspect <= 5.2 else None), "红色"
    # 背光棕色车的门板较暗，直接按高饱和漆面筛选只会留下玻璃和地面反光。
    brown = ((hue <= 18) & (sat >= 55) & (val >= 25) & (val < 145)).mean()
    if (brown >= .055 and (val < 100).mean() >= .36 and max(blue, yellow, green) < .20
            and 1.45 <= aspect <= 4.):
        return "小轿车", "棕色"
    strength, color = max((blue, "蓝色"), (red, "红色"), (green, "绿色"), (yellow, "黄色"))
    if strength < .20:
        return None, None
    return ("小轿车" if 1.42 <= aspect <= 5.2 else None), color


def _trim_shadow(patch, gray):
    """只收紧连成一片的蓝色地面投影，保留带边缘细节的蓝色车漆、深色轮胎。"""
    hue, sat, val = cv2.split(patch)
    blue = (hue >= 96) & (hue < 129) & (val >= 74)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    solid = ((gray < 88) | (sat >= 163)) & (~blue | (contrast >= 61))
    neighbors = cv2.boxFilter(solid.astype(np.uint8), -1, (3, 3), normalize=False)
    a, b, w, h = cv2.boundingRect((solid & (neighbors >= 3)).astype(np.uint8))
    return a, w, b+h


def _short_body(y, h):
    """以地平线下方的车底位置估计车高是否足以单独定位。"""
    return h < 13 or h < .61*(y+h)


def _stacked_canopy(first: Box, second: Box, hsv: np.ndarray) -> bool:
    """黄篷与底盘断开时，不能把黄篷的下沿当成另一个接地点。"""
    (x, y, w, h), (a, b, c, d) = sorted((first, second), key=lambda box: box[1])
    if (_short_body(y, h) or not _short_body(b, d) or b+d <= y+h or b+d-y > 24
            or min(x+w, a+c)-max(x, a) < .5*min(w, c)
            or y+h-b < .3*min(h, d)):
        return False
    return _appearance(hsv[y:y+h, x:x+w], w/h)[0] == "三轮车"


def _join_canopy(parts: list[Box], hsv: np.ndarray) -> Iterator[Box]:
    """远景三轮车可能左右或上下断开，拼合后仍须符合整车外观。"""
    while parts:
        x, y, w, h = parts.pop()
        if 12 <= h <= 24:
            for i, (a, b, c, d) in enumerate(parts):
                if not 12 <= d <= 24:
                    continue
                dx = min(x+w, a+c) - max(x, a)
                dy = min(y+h, b+d) - max(y, b)
                if dx <= 0 or dy <= 0:
                    continue
                side_by_side = abs(y+h-b-d) <= .28*max(h, d) and dx*dy >= .23*min(w*h, c*d)
                if not side_by_side and not _stacked_canopy((x, y, w, h), (a, b, c, d), hsv):
                    continue
                left, top, right, bottom = min(x, a), min(y, b), max(x+w, a+c), max(y+h, b+d)
                patch = hsv[top:bottom, left:right]
                if _appearance(patch, (right-left)/(bottom-top))[0] == "三轮车":
                    parts.pop(i)
                    x, y, w, h = left, top, right-left, bottom-top
                    break
        yield x, y, w, h


def _roof(frame, box):
    """在相应车顶附近找黄底深字编号。黄底只作读号依据，不当作合规颜色。"""
    x, y, w, h = box
    top = max(0, frame.shape[0]//2 - round(.55*h))
    roi = frame[top:y+round(.30*h), x:x+w]
    yellow = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (11, 90, 65), (40, 255, 255))
    # 实采三轮车的顶棚与号牌同色，且上下相连。在地平线附近寻找突然变宽的顶棚。
    mid = frame.shape[0]//2 - top
    upper = np.flatnonzero(np.count_nonzero(yellow[max(0, mid-4):mid], axis=0) >= 2)
    if len(upper) >= 6:
        for row in range(mid, min(mid+9, yellow.shape[0])):
            indices = np.flatnonzero(yellow[row])
            if (len(indices) < .5*len(upper) or indices[0] < upper[0]-3
                    or indices[-1] > upper[-1]+3):
                yellow[row:] = 0
                break
    filled = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for a, b, tw, th, _ in cv2.connectedComponentsWithStats(filled)[2][1:].tolist():
        if (tw < 8 or th < 4 or not 1.15 <= tw/th <= 6.5 or th > .56*h
                or a == 0 or a+tw == w or b == 0 or top+b+th*.5 > y+h*.19):
            continue
        if cv2.countNonZero(yellow[b:b+th, a:a+tw]) < .44*tw*th:
            continue
        if roi[b:b+th, a:a+tw, 1].std() > 12:
            yield x+a, top+b, tw, th


def _door(patch, box, clipped):
    """车门上浅色字母和数字的紧框。只合并深色背景上的成组笔画。"""
    x, y, w, h = box
    if h < 23 or w < 26:
        return
    neutral = np.min(patch, axis=2)
    light = (neutral > 114).astype(np.uint8)
    letters = np.zeros_like(light)
    for a, b, tw, th, area in cv2.connectedComponentsWithStats(light)[2][1:].tolist():
        if (not .13*h < b+th/2 < .84*h or not 2 <= th <= .32*h or tw > .55*h
                or area < 3 or a == 0 or a+tw == w):
            continue
        letters[b:b+th, a:a+tw] |= light[b:b+th, a:a+tw]
    # 向四周扩张后取连通的行，最终位置仍以原始笔画为准。
    # 近景号字占车高比例变小，过度膨胀会把车门把手、轮毂反光并入文字行。
    # 画面边缘的车身水平拉伸，车轮可能出界，不能只用剩余车高估计字距。
    scale = max(h, .4*w) if clipped else h
    steps = min(3, max(1, round(.055*scale)))
    grouped = cv2.dilate(letters, np.ones((3, 5), np.uint8), iterations=steps)
    for a, b, tw, th, _ in cv2.connectedComponentsWithStats(grouped)[2][1:].tolist():
        u, v, ww, hh = cv2.boundingRect(letters[b:b+th, a:a+tw])
        if ww < 11 or hh < 4 or not 1.85 <= ww/hh <= 7:
            continue
        a, b = a+u, b+v
        ink = letters[b:b+hh, a:a+ww]
        if not .15 <= ink.mean() <= .78 or np.count_nonzero(ink.any(axis=0)) < .55*ww:
            continue
        if neutral[b:b+hh, a:a+ww].std() < 35:
            continue
        if hh > .32*scale:
            # 贴近画面边缘时车门字倾斜，外框高度包含了整行的纵向位移。
            # 只对宽且完整的斜字按拉平后的笔画高度复核，仍保留原图裁剪框。
            if not clipped or ww < 32 or a == 0 or a+ww == w:
                continue
            iy, ix = np.nonzero(ink)
            slope = float(np.polyfit(ix, iy, 1)[0])
            if not .15 <= abs(slope) <= .7 or np.ptp(iy-slope*ix)+1 > .32*scale:
                continue
        yield x+a-1, y+b-1, ww+2, hh+2


def _sticker(patch, body_color):
    """车门中段独立色块，排除大面积车漆、边缘车灯及车顶号牌。"""
    height, width = patch.shape[:2]
    if height < 30:
        return None
    hue, sat, val = cv2.split(patch)
    colors = set()
    for name, tone in (("红色", (hue < 10) | (hue >= 164)),
                       ("绿色", (hue >= 42) & (hue < 92)),
                       ("蓝色", (hue >= 96) & (hue < 133)),
                       ("黄色", (hue >= 14) & (hue < 40))):
        if name == body_color:
            continue
        mask = (tone & (sat > 154) & (val > 110)).astype(np.uint8)
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
            if (.20*width < x+w/2 < .80*width and .36*height < y+h/2 < .76*height
                    and .11*height <= h <= .35*height and .6 <= w/h <= 2.3
                    and area >= max(25, .72*w*h)):
                colors.add(name)
    return next(iter(colors)) if len(colors) == 1 else None


def _split_barriers(mask, hsv, contacts):
    """仅从车身掩码去掉已定位水马，保留相邻车窗、轮胎及车号原图。"""
    hue, sat, val = cv2.split(hsv)
    bright = (((hue <= 12) | (hue >= 168)) & (sat >= 90) & (val >= 180)).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    # 背光水马呈暗紫红色，和经过的银车车窗粘连后会把车底拉到水马位置。
    # 只拆已知接地点处的小矩形，底部允许两行暗边，再检查下方是否露出蓝色地面。
    shaded = cv2.inRange(hsv, (150, 81, 61), (179, 255, 154))
    shaded = cv2.morphologyEx(shaded, cv2.MORPH_CLOSE, kernel)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(shaded)[2][1:].tolist():
        if (not 6 <= h <= 18 or not 1.4*h <= w <= 3.7*h or area < .53*w*h
                or not .25 <= h/(y+h+2) <= .47
                or not any(x <= u <= x+w and abs(v-y-h) <= 4 for u, v in contacts)):
            continue
        below = hsv[y+h+2:y+h+6, x:x+w]
        if len(below) == 4 and cv2.inRange(below, (94, 40, 140), (138, 164, 255)).mean() > .65*255:
            mask[max(0, y-1):y+h+3, max(0, x-3):x+w+3] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        # 掩码从地平线下两行开始。斜视水马的中点接地位置可能高于最近端点。
        if (w < 6 or h < 6 or not .45*h <= w <= 4*h or area < .40*w*h
                or not .27 <= h/(y+h+2) <= .66
                or not any(x <= u <= x+w and abs(v-y-h) <= max(3., .4*h) for u, v in contacts)):
            continue
        # 红车恰好挡住水马时，车漆下方还有深色轮胎或底盘，不拆车身。
        below = val[y+h:y+h+max(4, round(.3*h)), x:x+w]
        if not below.size or (below < 105).mean() > .06:
            continue
        pad = max(1, round(.07*h))
        # 小水马两端的暗边会和后方车身连通。只扩展水平方向，保留上方的车轮。
        side = 3 if w <= 14 and h <= 10 else pad
        roi = np.s_[max(0, y-pad):y+h+pad, max(0, x-side):x+w+side]
        water = (labels[roi] == i).astype(np.uint8)
        border = np.ones((2*pad+1, 2*side+1), np.uint8)
        mask[roi][cv2.dilate(water, border) != 0] = 0


def detect_vehicles(frame: np.ndarray, water_pixels=(), *, positions_only=False) -> list[dict]:
    """返回全图 (x, y, w, h) 车身框及车号候选框。车身框下缘用于估算接地点。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 32):
        return []
    rows, cols = frame.shape[:2]
    # 入口牌高于地平线，主车引擎盖在底端。蓝色功能区的饱和度比车漆低。
    start, end = rows//2 + 2, round(rows*.85)
    strip = frame[start:end]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    blue = (hue > 96) & (hue < 132)
    paint = (sat >= 135) & (val >= 65) & (~blue | (sat >= 174))
    mask = ((gray < 88) | paint).astype(np.uint8)
    if water_pixels:
        _split_barriers(mask, hsv, [(u, v-start) for u, v in water_pixels])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    parts = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if (w < 8 or h < 6 or area < .27*w*h or h < .45*(y+h)
                or w < .45*h or w > 8*h):
            continue
        body = gray[y:y+h, x:x+w]
        if body.std() < 12 or (body < 100).mean() < .08:
            continue
        parts.append((x, y, w, h))
    found = []
    for x, y, w, h in _join_canopy(parts, hsv):
        clipped = x == 0 or x+w == cols
        if h >= 24:
            left, w, h = _trim_shadow(hsv[y:y+h, x:x+w], gray[y:y+h, x:x+w])
            x += left
            if w < 8 or h < 10 or y+h >= end-start:
                continue
        # 对宽视角相机边缘处水平拉伸做近似补偿。
        aspect = w/h / np.hypot(1., (x+w/2-cols/2)/(.29*cols))
        patch = hsv[y:y+h, x:x+w]
        coarse = _short_body(y, h) or aspect > 5.4 or clipped
        vehicle_type, color = (None, None) if coarse else _appearance(patch, aspect)
        box = x, y+start, w, h
        # 车心投影仍区分三轮车和轿车。控制帧不再重复寻找车号、贴纸和车顶文字。
        score = min(1., h/36) * (.4 if coarse else 1.)
        if positions_only:
            found.append(dict(box=box, vehicle_type=vehicle_type, coarse=bool(coarse), score=score))
            continue
        roof = list(_roof(frame, box)) if h >= 12 else []
        door = list(_door(strip[y:y+h, x:x+w], box, clipped))
        found.append(dict(box=box, vehicle_type=vehicle_type, color=color,
                          tags=roof+door, tag_kinds=["roof"]*len(roof)+["door"]*len(door),
                          sticker_color=None if coarse else _sticker(patch, color),
                          coarse=bool(coarse), clipped=bool(clipped),
                          score=score))
    return sorted(found, key=lambda r: -r["score"])
