"""从车身深色底上提取成行的浅色笔画。允许车辆在画面边缘被截断。"""
import math

import cv2
import numpy as np

from .settings import MAX_OCCLUSION_ROW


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
    a, b, c = camera.inverse[2]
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
        if w < 7 or not 1.25*h <= w <= 9*h:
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
