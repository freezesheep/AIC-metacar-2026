"""地平线小锥桶二次确认。候选色块只能提出局部窗口，必须经过独立分类和位置回归。"""

from __future__ import annotations

import cv2
import numpy as np

import config
from perception.onnx_runner import session

SIDE = 24


def candidates(im):
    """输入规范化 640×480 相机图。漂移几个像素的窗口仍覆盖完整锥身。"""
    top = 242
    band = im[top:279]
    hue = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hot = cv2.inRange(hue, (3, 65, 75), (17, 255, 255))
    area = cv2.dilate(hot, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(area)
    result = []
    for x, y, w, h, n in sorted(stats[1:], key=lambda s: -int(s[4])):
        if n < 9 or w > 21 or h > 24:
            continue
        a = int(x + w // 2)
        b = int(y + top + h // 2)
        if any(abs(u - a) < 4 and abs(v - b) < 4 for u, v in result):
            continue
        result.append((a, b))
        if len(result) == 24:
            break
    # 微小锥桶的橙白条带可能在抗锯齿后只剩一条暗竖线，寻找短距离的局部对比峰。
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 9), np.uint8))
    response = cv2.boxFilter(contrast, cv2.CV_32F, (3, 5))
    response[:5] = response[26:] = 0
    peaks = (response >= cv2.dilate(response, np.ones((5, 7), np.uint8))) & (response > 18)
    yy, xx = np.nonzero(peaks)
    for i in np.argsort(-response[yy, xx]):
        x, y = int(xx[i]), int(yy[i]) + top
        if any(abs(u - x) < 4 and abs(v - y) < 4 for u, v in result):
            continue
        result.append((x, y))
        if len(result) >= 40:
            break
    return result


def crop(im, x, y):
    h, w = im.shape[:2]
    k = SIDE // 2
    roi = im[max(0, y - k):y + k, max(0, x - k):x + k]
    return cv2.copyMakeBorder(roi, max(0, k - y), max(0, y + k - h),
                              max(0, k - x), max(0, x + k - w), cv2.BORDER_REPLICATE)


class TinyCones:
    def __init__(self):
        self.session, self.input_name = session(
            config.TINY_CONE_MODEL, 1, config.TINY_CONE_SHA256
        )

    def propose(self, im):
        h, w = im.shape[:2]
        if h < 64 or w < 64:
            return []
        view = im if (w, h) == (640, 480) else cv2.resize(im, (640, 480))
        xy = candidates(view)
        if not xy:
            return []
        xy = [(x, y + delta) for x, y in xy for delta in (-2, 1)]
        batch = np.stack([crop(view, x, y) for x, y in xy])
        # 复核分数取正向、镜像的最小值。正向低于支持门限的图块不可能参与投票。
        tensor = batch.transpose(0, 3, 1, 2).astype(np.float32) / 255.
        left = self.session.run(None, {self.input_name: tensor})[0]
        valid = np.flatnonzero(left[:, 0] >= .74999)
        if not valid.size or left[valid, 0].max() < .95999:
            return []
        mirrored = np.ascontiguousarray(tensor[valid, :, :, ::-1])
        right = self.session.run(None, {self.input_name: mirrored})[0]
        result = []
        for index, b in zip(valid, right):
            (x, y), a = xy[index], left[index]
            cx = x + float(a[1] - b[1]) * 4
            cy = y + float(a[2] + b[2]) * 4
            width = float(a[3] + b[3]) * 8
            height = float(a[4] + b[4]) * 8
            err = np.linalg.norm([a[1] + b[1], a[2] - b[2]])
            score = float(min(a[0], b[0]))
            if not 4 <= width <= 15 or not 4 <= height <= 14 or err > .40 or abs(cx - x) > 6 or abs(cy - y) > 6:
                continue
            box = np.clip([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], 0, [640, 480, 640, 480])
            result.append(dict(label="cone", subtype="cone", source="tiny",
                               xyxy=(box * [w / 640, h / 480, w / 640, h / 480]).round(2).tolist(),
                               confidence=round(score, 5), polygon=[]))
        # 二次校验只负责补漏。多个偏心窗口需收敛到同一个目标。
        kept = []
        for p in sorted(result, key=lambda p: -p["confidence"]):
            if p["confidence"] < .96:
                break
            l, t, r, b = p["xyxy"]
            if any(abs(l + r - q["xyxy"][0] - q["xyxy"][2]) < .8 * (r - l) and
                   abs(t + b - q["xyxy"][1] - q["xyxy"][3]) < .8 * (b - t) for q in kept):
                continue
            support = []
            for q in result:
                if q is p or q["confidence"] < .75:
                    continue
                a, c, d, e = q["xyxy"]
                if abs(l + r - a - d) < .62 * (r - l) and abs(t + b - c - e) < .62 * (b - t):
                    support.append(q["xyxy"])
            if not support:
                continue
            p["xyxy"] = np.median([p["xyxy"], *support], axis=0).round(2).tolist()
            kept.append(p)
        return kept


def supplement(objects, extra):
    """车辆内部、车顶牌和同一锥桶的多个局部窗口不产生新轨迹。"""
    result = list(objects)
    for p in extra:
        x, y, r, b = p["xyxy"]
        u, v = (x + r) / 2, (y + b) / 2
        for other in result:
            l, t, right, bottom = other["xyxy"]
            pad = 0 if other["label"] == "vehicle" else .32 * min(r - x, b - y)
            if l - pad <= u <= right + pad and t - pad <= v <= bottom + pad:
                break
            if other["label"] == "vehicle" and l <= u <= right and abs(t - b) < .15 * (bottom - t):
                break
        else:
            result.append(p)
    return result
