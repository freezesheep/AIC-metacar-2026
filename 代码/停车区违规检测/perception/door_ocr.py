"""按原始白色笔画估计车门字样的倾角。只校正文字局部，不翻转车身。"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

import config


def readable_box(box):
    """快读、终读和复核都以原图文字框的像素尺寸为准。"""
    return box[2] >= 24 and box[3] >= 6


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


def _retry_separator(row, reads, reader):
    """小字连字符看起来像点时，只重读原图，不把标点替换成合法车号。"""
    if any(r["text"] in config.STICKER_IDS and r["variant"] != "尾部" for r in reads):
        return []
    broken = Counter()
    for r in reads:
        text = r["text"]
        if (r["variant"] != "尾部" and r["score"] >= .80 and len(text) == 4
                and text[1] != "-" and not text[1].isalnum()
                and any(text[0] == c[0] and text[2:] == c[2:] for c in config.STICKER_IDS)):
            broken[text] += 1
    if len(broken) != 1 or next(iter(broken.values())) < 2:
        return []
    # 统一拉直后的字行宽 160 像素。只延长横向笔画，过度膨胀会改变数字。
    bold = cv2.dilate(row, np.ones((1, 9), np.uint8))
    results = []
    for patch in (bold, 255-bold):
        words = reader._text(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), False)
        if len(words) != 1 or words[0][0] not in config.STICKER_IDS or words[0][1] < .90:
            return []
        results.append(words[0])
    code = results[0][0]
    original = next(iter(broken))
    if results[1][0] != code or original[0] != code[0] or original[2:] != code[2:]:
        return []
    return [dict(text=code, score=float(min(s for _, s in results)), variant="横向增强复读", mirrored=False)]


def reco_door(image, box, reader, *, retry=True):
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
        raise ValueError("车门文字框超出图像")
    row = straighten(image, box)
    if row is None:
        return []
    native = image[max(0,y-2):y+h+2, max(0,x-3):x+w+3]
    variants = [
        ("拉直", cv2.cvtColor(255-row, cv2.COLOR_GRAY2BGR)),
        ("原色", cv2.resize(native, (160, 48), interpolation=cv2.INTER_CUBIC)),
    ]
    if w < 50:
        variants.append(("亮字", cv2.cvtColor(row, cv2.COLOR_GRAY2BGR)))
        # 小字首字符易黏连，单读连字符和数字，只用于复核后缀。
        tail = cv2.resize(255-row[3:-3, 52:], (120, 48), interpolation=cv2.INTER_CUBIC)
        variants.append(("尾部", cv2.cvtColor(tail, cv2.COLOR_GRAY2BGR)))
    reads = [dict(text=t, score=float(s), variant=name, mirrored=False)
             for name, patch in variants for t, s in reader._text(patch, False)]
    # 广角画面边缘的字行被横向拉伸，容易丢连字符。已有清晰完整读数时不再试读。
    if w >= max(20, 3*h) and not any(
            r["score"] >= .80 and r["text"] in config.STICKER_IDS for r in reads):
        compact = cv2.resize(row[:, 6:-6], (96, 48), interpolation=cv2.INTER_CUBIC)
        reads.extend(dict(text=t, score=float(s), variant="压缩宽度", mirrored=False)
                     for t, s in reader._text(cv2.cvtColor(compact, cv2.COLOR_GRAY2BGR), False))
    if retry:
        reads.extend(_retry_separator(row, reads, reader))
    return reads


def _stackable(view):
    if view["source"] != "door" or view.get("clipped") or not readable_box(view["box"]):
        return False
    # 有时框离边界还剩几个像素，末位已出画。只有前缀、残行或数字时不能拉伸成整行。
    return any(r.get("variant") != "尾部" and len(r["text"]) >= 4 and not r["text"].isdigit()
               for r in view["reads"])


def stack_doors(records, load, reader, *, review=False):
    """常规合读用双帧和跨机位三至四帧。冲突复核另取两台相机各三帧。"""
    rows, seen = [], set()
    doors = [r for r in records if _stackable(r)]
    for r in sorted(doors, key=lambda v: (-v["box"][2], -v["quality"])):
        if r["time_s"] in seen:
            continue
        row = straighten(load(r["file"]), r["box"])
        if row is None:
            continue
        seen.add(r["time_s"])
        rows.append((r, row))

    by_camera = {}
    for item in rows:
        by_camera.setdefault(item[0]["camera"], []).append(item)
    if review:
        # rows 已按清晰度排序并按时刻去重。优先保留第三张仍最清晰的两个机位。
        triples = [g[:3] for g in by_camera.values() if len(g) >= 3]
        if len(triples) < 2:
            return []
        triples.sort(key=lambda g: -g[-1][0]["box"][2])
        first, second = triples[:2]
        groups = [first, second, first + second]
        # 广角边缘压缩后再单读。与原帧共用一个时刻，不能当作新票。
        for view, row in first + second:
            narrow = cv2.resize(255-row[:, 4:-4], (80, 48), interpolation=cv2.INTER_CUBIC)
            reads = reader._text(cv2.cvtColor(narrow, cv2.COLOR_GRAY2BGR), False)
            view["review_reads"] = [dict(text=t, score=round(float(s), 4), variant="窄行复读")
                                    for t, s in reads if t in config.STICKER_IDS]
    else:
        groups = [rows[:n] for n in (3, 4) if len(rows) >= n]
        groups.extend(g[:2] for g in by_camera.values() if len(g) >= 2)
    output = []
    for group in groups:
        mean = np.mean([row for _, row in group], axis=0).astype(np.uint8)
        variants = [
            ("反色", cv2.resize(255-mean, (96, 48), interpolation=cv2.INTER_CUBIC)),
            ("亮字", cv2.resize(mean[5:-5, 4:-4], (160, 48), interpolation=cv2.INTER_CUBIC)),
        ]
        reads = [dict(text=t, score=round(float(s), 4), variant=name)
                 for name, patch in variants
                 for t, s in reader._text(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), False)]
        output.append(dict(files=[r["file"] for r, _ in group], reads=reads))
    return output

