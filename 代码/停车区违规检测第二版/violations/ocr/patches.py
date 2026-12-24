"""从本项目初版移植的车门白字、车顶黄牌定位及拉直。仅处理局部裁剪。"""
import math

import cv2
import numpy as np

MAX_OCCLUSION_ROW = .86


def _letters(gray, white, horizon):
    # 按字块到地平线的距离估计尺度，限制反光、白线和远处纹理。
    _, _, stats, _ = cv2.connectedComponentsWithStats(white)
    x, y, w, h, area = stats[1:].T
    dy = y+h/2-horizon[x+w//2]
    keep = ((area >= 4) & (h >= 2) & (w >= 1) & (w <= h*3.9) & (area >= w*h*0.25)
            & (h >= dy*0.075) & (h <= dy*0.42+1))
    for x, y, w, h, area in stats[1:][keep].tolist():
        around = gray[max(0, y-h):y+2*h, max(0, x-h):x+w+h]
        if (around < 100).mean() >= 0.55:
            yield (x, y, w, h)


def _same_line(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    gap = xx-x-w
    size = max(h, hh)
    if gap < -1 or gap > 2.0*size or min(h, hh) < 0.45*size:
        return False
    return abs(yy+hh/2-y-h/2) <= 0.4*size + 0.44*(xx+ww/2-x-w/2)


def find_doors(image, camera):
    """返回浅色编号紧框 [x,y,w,h] 和排序用 quality，坐标均为原图像素。"""
    if image is None or image.shape != (camera.h, camera.w, 3) or image.dtype != np.uint8:
        raise ValueError("车门定位需要相机分辨率一致的 uint8 BGR 图")
    a, b, c = np.linalg.inv(camera.world_to_uv)[2]
    if b <= 0:
        return []
    horizon = -(a*np.arange(camera.w)+c)/b
    top = max(0, math.floor(horizon.min()))
    bottom = int(camera.h*MAX_OCCLUSION_ROW)
    if top >= bottom:
        return []
    roi = image[top:bottom]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    white = ((gray >= 115) & (sat < 125)).astype(np.uint8)
    letters = sorted(_letters(gray, white, horizon-top))
    result = []
    while letters:
        line = [letters.pop(0)]
        for char in letters[:]:
            if _same_line(line[-1], char):
                line.append(char)
                letters.remove(char)
        if len(line) < 2:
            continue
        x = line[0][0]
        y = min(c[1] for c in line)
        w = line[-1][0]+line[-1][2]-x
        h = max(c[1]+c[3] for c in line)-y
        if w < 18 or not 1.25*h <= w <= 9*h:
            continue
        crop = gray[y:y+h, x:x+w]
        letters_mask = white[y:y+h, x:x+w].astype(bool)
        if not 0.16 <= letters_mask.mean() <= 0.86:
            continue
        contrast = float(crop[letters_mask].mean()-crop[~letters_mask].mean())
        if contrast < 65:
            continue

        # 黄网格和高饱和反光很容易在明暗交界处形成伪字块。
        ink = roi[y:y+h, x:x+w][letters_mask]
        blue, green, red = ink.mean(axis=0)
        dy = y+top+h/2-horizon[x+w//2]
        if min(blue, red) < 0.84*green or h > 0.44*dy or w > 1.55*dy:
            continue
        # 透视会使两端存在高度差。检查投影后的笔画宽度和紧凑性。
        vv, uu = np.nonzero(letters_mask)
        if np.count_nonzero(letters_mask.any(axis=0)) < 0.70*w:
            continue
        x0 = uu-uu.mean()
        slope = x0 @ vv / max(1., x0 @ x0)
        height = np.ptp(vv-slope*x0)+1
        if height > dy*0.28+1 or len(uu) < 0.26*w*height:
            continue
        quality = math.sqrt(letters_mask.sum())*contrast/200
        result.append(dict(box=[x, y+top, w, h], quality=quality))
    return sorted(result, key=lambda hit: hit["quality"], reverse=True)


def _yellow_boxes(image):
    # 与黄色网格颜色接近，先用连通域筛选矩形，再结合地平线和下方车身判断。
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (11, 105, 75), (40, 255, 255))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(closed, connectivity=8)[2]
    for x, y, w, h, area in stats[1:].tolist():
        if w < 18 or h < 5 or w > 7*h or area < 0.33*w*h:
            continue
        # 用原始黄色覆盖率剔除连到黄牌边缘的细线，避免误把背景纳入 OCR。
        patch = mask[y:y+h, x:x+w]
        cols = np.flatnonzero(np.count_nonzero(patch, axis=0) >= max(2, 0.29*h))
        rows = np.flatnonzero(np.count_nonzero(patch, axis=1) >= max(2, 0.16*w))
        if not len(cols) or not len(rows):
            continue
        x, y = x + int(cols[0]), y + int(rows[0])
        w, h = int(cols[-1]-cols[0]+1), int(rows[-1]-rows[0]+1)
        if w < 18 or h < 5 or not 0.95*h <= w <= 6*h:
            continue
        # 只要求牌面完整，车身可以部分出画。
        if x <= 0 or y <= 0 or x+w >= image.shape[1] or y+h >= image.shape[0]:
            continue
        fill = cv2.countNonZero(mask[y:y+h, x:x+w]) / (w*h)
        if fill >= 0.50:
            yield [x, y, w, h], fill


def find_roofs(image, camera):
    """按清晰度优先返回像素框 [x,y,w,h]。quality 在 (0,1]，只用于排序。"""
    if image is None or image.shape != (camera.h, camera.w, 3):
        raise ValueError("黄牌定位需要与相机分辨率一致的 BGR 图")
    a, b, c = np.linalg.inv(camera.world_to_uv)[2]
    if b <= 0:
        return []
    results = []
    # 车顶黄牌约等于相机高度。先截出地平线周边条带，避免分析远离地平线的黄网格。
    endpoints = [-(a*u+c)/b for u in (0,camera.w)]
    top = max(0, math.floor(min(endpoints)-camera.h*.15))
    bottom = min(camera.h, math.ceil(max(endpoints)+camera.h*.17))
    if top >= bottom:
        return []
    for box, fill in _yellow_boxes(image[top:bottom]):
        box[1] += top
        x, y, w, h = box
        # 地面逆投影的分母为零处是地平线。车顶接近相机高度，黄牌距此线较近。
        horizon = -(a*(x+w/2) + c) / b
        if abs(y+h/2 - horizon) > 1.6*h + 2:
            continue
        below = cv2.cvtColor(image[y+h:y+3*h, x:x+w], cv2.COLOR_BGR2GRAY)
        dark = cv2.countNonZero(cv2.inRange(below, 0, 97)) / below.size
        face = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        if dark < 0.31 or face.std() < 12:
            continue
        # 过小的远景黄牌仍可辅助定位。以原始采样尺寸排序，放大不提高质量。
        quality = min(1., w/44) * min(1., h/11) * min(1., dark/0.60) * min(1., fill/0.55)
        results.append(dict(box=box, quality=quality))
    return sorted(results, key=lambda hit: -hit["quality"])


def straighten(image, box):
    """将沿车身倾斜的笔画行拉直。使用最暗颜色通道抑制彩色车漆。"""
    x, y, w, h = box
    margin = max(2, round(w * .24))
    left, top = max(0, x-margin), max(0, y-margin)
    gray = image[top:y+h+margin, left:x+w+margin].min(axis=2)
    x, y = x-left, y-top
    core = gray[y:y+h, x:x+w]
    v, u = np.where(core >= max(88, np.percentile(core, 93)*.67))
    if len(u) < 8 or np.ptp(u) < 4:
        return None
    slope, bias = np.polyfit(u, v, 1)
    height = max(2.5, 3.25*float(np.std(v-u*slope)))
    if abs(slope) > .65:
        return None
    # 保留足够的边缘，让倾斜前后均不会截断首末笔画。
    dx = (np.arange(160, dtype=np.float32)+.5)/160-.5
    dy = (np.arange(48, dtype=np.float32)[:, None]+.5)/48-.5
    xx = np.tile((w-1)/2 + dx*w*1.25, (48, 1))
    yy = (slope*xx+bias+dy*height*2).astype(np.float32)
    row = cv2.remap(gray, xx+x, yy+y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.normalize(row, None, 0, 255, cv2.NORM_MINMAX)
