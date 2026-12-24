"""单相机车辆后处理。只合并共享可见车身的检测，不靠地点或编号判断。"""
from itertools import combinations
from math import ceil

import cv2
import numpy as np


def _bounds(bgr, obj):
    h, w = bgr.shape[:2]
    x, y, r, b = obj["xyxy"]
    return max(0, int(x)), max(0, int(y)), min(w, ceil(r)), min(h, ceil(b))


def _roof_plate(bgr, obj):
    """低分、扁平、黄底占主体的车顶牌。靠近镜头、截断或证据不足时保留。"""
    if obj["confidence"] >= .45:
        return False
    h, w = bgr.shape[:2]
    x, y, r, b = _bounds(bgr, obj)
    if not (0 < x < r < w and 0 < y < b < h and 2.1 < (r-x)/(b-y) < 6):
        return False
    if b-y > .045*h or b > .64*h:
        return False
    hsv = cv2.cvtColor(bgr[y:b, x:r], cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (13, 90, 70), (36, 255, 255))
    # 保留车窗、车轮占显著面积的黄色车辆。
    return cv2.countNonZero(yellow) > .60*yellow.size and np.mean(yellow.mean(1) > 180) > .5


def _mask(obj, rect):
    x, y, r, b = rect
    pts = np.asarray(obj.get("polygon", ()), np.int32)
    if len(pts) < 3:
        return None
    mask = np.zeros((b-y, r-x), np.uint8)
    cv2.fillPoly(mask, [pts - np.array([x, y], np.int32)], 1)
    return mask


def _duplicate(frame, main, other):
    a, t, c, b = main["xyxy"]
    x, y, u, v = other["xyxy"]
    iw = min(c,u)-max(a,x)
    ih = min(b,v)-max(t,y)
    if iw <= 0 or ih <= 0:
        return False
    height = max(b-t,v-y)
    # 同一车身碎片的轮胎大致在同一行。近处大车框内可同时看到另一辆远车。
    if min(b-t,v-y) < .62*height or abs(b-v) > .28*height:
        return False
    extent = [min(a,x), min(t,y), max(c,u), max(b,v)]
    if extent[2]-extent[0] > 6.2*(extent[3]-extent[1]):
        return False
    rect = _bounds(frame, {"xyxy":extent})
    left, _, right, bottom = rect
    edge = left <= 1 or right >= frame.shape[1]-1 or bottom >= frame.shape[0]-1
    # 边界附近，网络可能把一辆截断车辆拆成左右两段。
    aligned_edge = edge and abs(b-v) < .16*height and min(b-t,v-y) > .8*height
    cover = iw*ih/min((c-a)*(b-t),(u-x)*(v-y))
    # 远处两辆车的可见轮廓往往只有十几行，几个像素即可改变大部分掩码。
    # 两端都在画面内部时，要求接近包含关系再去重。
    if not edge and height<.035*frame.shape[0] and cover<.87:
        return False
    if cover < (.40 if aligned_edge else .67):
        return False
    # 两个独立高分车框只在明显包含或整车从画面底部被截断时合并。
    if (min(main["confidence"],other["confidence"]) > .60 and cover < .85
            and not (min(b,v) >= frame.shape[0] - .02*height and aligned_edge)):
        return False
    m = _mask(main, rect)
    n = _mask(other, rect)
    if m is None or n is None:
        # 无轮廓时仅抑制几乎完全相同的框，避免把被遮挡车辆吞掉。
        return cover > .94 and min(c-a,u-x) > .85*max(c-a,u-x) and abs(b-v) < .09*height
    smaller = min(cv2.countNonZero(m), cv2.countNonZero(n))
    if smaller < 8:
        return False
    shared = cv2.countNonZero(cv2.bitwise_and(m,n))/smaller
    return shared >= (.38 if aligned_edge else .56)


def _independent_pair(main, fragments):
    """若两个互不覆盖、质量更高的车身都在低分大框中，优先保留两个独立观测。"""
    strong = [o for o in fragments if o["confidence"] > main["confidence"]]
    for one, two in combinations(strong, 2):
        x, _, r, _ = one["xyxy"]
        a, _, c, _ = two["xyxy"]
        if min(r,c)-max(x,a) < .1*min(r-x,c-a):
            return True
    return False


def _merge(frame, group):
    if len(group) == 1:
        return group[0]
    # 置信度不累加。合并可见范围以保留截断信息，避免把贴脸车辆当作远处小车。
    winner = max(group, key=lambda item: item["confidence"])
    xx, yy, rr, bb = zip(*(o["xyxy"] for o in group))
    result = {**winner, "xyxy":[min(xx), min(yy), max(rr), max(bb)]}
    rect = _bounds(frame, result)
    x,y,r,b = rect
    # 不让不可靠碎片拉宽高分完整框。遇边缘截断仍用并集，以免丢失截断标志。
    if (x > 1 and r < frame.shape[1]-1 and b < frame.shape[0]-1
            and all(o is winner or winner["confidence"]-o["confidence"] > .35 for o in group)):
        return winner
    joint = np.zeros((b-y,r-x),np.uint8)
    for o in group:
        mask = _mask(o, rect)
        if mask is not None:
            joint |= mask
    contours,_ = cv2.findContours(joint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), .65, True)
        result["polygon"] = (outline.reshape(-1,2)+[x,y]).tolist()
    return result


def filter_vehicles(bgr, objects):
    """输入 BGR 原图和单相机检测列表，保留所有非车辆对象和原有扩展字段。"""
    candidates = [i for i,o in enumerate(objects) if o["label"]=="vehicle" and not _roof_plate(bgr,o)]
    def area(i):
        x,y,r,b = objects[i]["xyxy"]
        return (r-x)*(b-y)
    # 先确定较完整的车身，再把碎片与原始主框逐一比较，避免链式合并相邻车。
    order = sorted(candidates, key=area, reverse=True)
    kept = {i:o for i,o in enumerate(objects) if o["label"]!="vehicle"}
    while order:
        i = order.pop(0)
        duplicates = [j for j in order if _duplicate(bgr,objects[i],objects[j])]
        if _independent_pair(objects[i], [objects[j] for j in duplicates]):
            continue
        members = [i] + duplicates
        kept[min(members)] = _merge(bgr,[objects[j] for j in members])
        order = [j for j in order if j not in members]
    return [kept[i] for i in sorted(kept)]
