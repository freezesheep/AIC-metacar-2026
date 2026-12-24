"""独立定位车顶黄牌。原图和背面镜像均试读，编号取舍由车辆关联模块负责。"""
import cv2
import numpy as np


def _yellow_boxes(image):
    # 与黄色网格颜色接近，先用连通域筛选矩形，再结合地平线和下方车身判断。
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (11, 105, 75), (40, 255, 255))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(closed, connectivity=8)[2]
    for x, y, w, h, area in stats[1:].tolist():
        if w < 7 or h < 4 or w > 7*h or area < 0.33*w*h:
            continue
        # 用原始黄色覆盖率剔除连到黄牌边缘的细线，避免误把背景纳入 OCR。
        patch = mask[y:y+h, x:x+w]
        cols = np.flatnonzero(np.count_nonzero(patch, axis=0) >= max(2, 0.29*h))
        rows = np.flatnonzero(np.count_nonzero(patch, axis=1) >= max(2, 0.16*w))
        if not len(cols) or not len(rows):
            continue
        x, y = x + int(cols[0]), y + int(rows[0])
        w, h = int(cols[-1]-cols[0]+1), int(rows[-1]-rows[0]+1)
        if w < 7 or h < 4 or not 0.95*h <= w <= 6*h:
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
    a, b, c = camera.inverse[2]
    if b <= 0:
        return []
    results = []
    for box, fill in _yellow_boxes(image):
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


def reco_roof(image, box, reader):
    """单行 OCR 试读原向和水平翻转两种牌面。同一张牌的两种读数不能重复计票。"""
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
        raise ValueError("车顶黄牌框超出图像")
    patch = image[y:y+h, x:x+w]
    # 近景细黑框常被识别为括号。远景每行像素都可能包含笔画，保留原框。
    if w >= 36 and h >= 10:
        patch = patch[1:-1, 1:-1]
    patch = cv2.resize(patch, (160, 48), interpolation=cv2.INTER_CUBIC)
    return [
        dict(text=text, score=float(score), mirrored=mirrored)
        for mirrored, view in ((False, patch), (True, cv2.flip(patch, 1)))
        for text, score in reader._text(view, False)
    ]
