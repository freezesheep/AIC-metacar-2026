"""巡检时从单车的一帧中读取一个完整编号，多帧确认交给车辆跟踪模块。"""
from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from zone_board import BoardReader, Box

MIN_WIDTH, MIN_HEIGHT = 20, 6   # 原图像素。插值后的尺寸不参与清晰度判定
MIN_SCORE = .88
DOOR_SCORE = .87
SMALL_SCORE = .93
MIN_CHAR_SCORE = .80
_HYPHENS = str.maketrans("‐‑‒–—−", "------")


def _number(text: str) -> str | None:
    """保留连字符与前导零。只做排版归一化，不把残缺前缀、0/O 等猜成编号。"""
    value = "".join(unicodedata.normalize("NFKC", text).split()).translate(_HYPHENS)
    return value.upper() if re.fullmatch("[A-Za-z]-[0-9]{2}", value) else None


def _weakest_char(text, word):
    """按原字符串索引取首字母和两位数字。连字符仍须通过完整格式校验。"""
    confs = getattr(word, "confs", None)
    if not isinstance(confs, (list, tuple, np.ndarray)) or len(confs) != len(text):
        return None
    scores = [float(score) for c, score in zip(text, confs) if c.isalnum()]
    if len(scores) == 3 and all(0. <= score <= 1. for score in scores):
        return min(scores)
    return None


def _box(raw, shape, edge_frame=None) -> Box | None:
    if not isinstance(raw, (tuple, list)) or len(raw) != 4:
        return None
    if not all(isinstance(v, (int, np.integer)) for v in raw):
        return None
    x, y, w, h = map(int, raw)
    if w < MIN_WIDTH or h < MIN_HEIGHT or not 1.2 <= w/h <= 8.:
        return None
    if x < 0 or y <= 0 or x+w > shape[1] or y+h >= shape[0]:
        return None
    if x == 0 or x+w == shape[1]:
        # 车门字框比实际笔画左右各多一列。只允许完整大字的外扩留白
        # 接触边缘，若最外列仍有白色笔画，可能缺字，不能计票。
        if edge_frame is None or w < 32 or h < 9:
            return None
        for col in (x, x+w-1):
            if col in (0, shape[1]-1) and np.any(edge_frame[y:y+h, col].min(axis=1) > 114):
                return None
    return x, y, w, h


def _variants(patch: np.ndarray, kind: str | None, *, edge=False):
    h, w = patch.shape[:2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (11, 90, 70), (42, 255, 255))
    roof = kind == "roof" or (kind != "door" and cv2.countNonZero(yellow) > .34*w*h)
    # 车门白字在红、蓝色车漆上三个通道都亮。黄底黑字使用绿色通道。
    gray = patch[:, :, 1] if roof else patch.min(axis=2)
    if np.ptp(gray) < 35 or gray.std() < 10:
        return []
    if roof:
        # 斜拍时黄牌有横向拉伸。小字常贴到左右边缘，保留两端的首字母与末位数字。
        # 略去上、下沿的黑边及黄篷布，恢复较紧凑的字形宽高比。
        tiny = h < 9 and w >= 3*h
        compact = 9 <= h <= 12 and w >= 2.6*h
        if tiny:
            # 字高仅几像素时，顶底两行常混有天空和车漆。以牌面亮度补边，
            # 线性插值放大，避免三次插值加深模糊处的伪笔画。
            ink = np.asarray(gray[1:-1], dtype=np.uint8)
            if ink.std() < 10:
                return []
            ink = cv2.normalize(ink, None, 0, 255, cv2.NORM_MINMAX)
            pad = int(np.percentile(ink, 85))
            row = cv2.copyMakeBorder(ink, 1, 1, 0, 0, cv2.BORDER_CONSTANT, value=pad)
            crop = cv2.cvtColor(row, cv2.COLOR_GRAY2BGR)
        elif compact:
            crop = patch[1:-1, :]
        elif h >= 10 and w >= 32:
            crop = patch[1:-1, 1:-1]
        else:
            crop = patch
        if crop[:, :, 1].std() < 10:
            return []
        if tiny:
            direct = cv2.resize(crop, (140, 48), interpolation=cv2.INTER_LINEAR)
        else:
            direct = cv2.resize(crop, (125 if compact else 148, 48), interpolation=cv2.INTER_CUBIC)
        # 从背面看见的车顶牌可能水平镜像。两个方向仍然只算一帧。
        return [direct, cv2.flip(direct, 1)]
    # 按白色笔画拟合倾角。沿车身方向倾斜的文字先拉平，再补留白。
    rows, cols = np.where(gray > max(80., np.percentile(gray, 92)*.68))
    if len(rows) < 8 or np.ptp(cols) < .45*w:
        return []
    slope, mid = map(float, np.polyfit(cols, rows, 1))
    if abs(slope) > .7:
        return []
    # 短而倾斜的字行在原图上有效字高只有几像素，斜向边沿的插值容易把 0 误连成 9。
    # 适当缩小上下留白，并用双线性采样抑制过冲。
    spread = float(np.std(rows-slope*cols))
    yy, xx = np.mgrid[:48, :148].astype(np.float32)
    xx = (xx-73.5)*(1.15*w/148) + (w-1)/2

    def straighten(compact):
        height = max(5., spread*(4.5 if compact else 5.4))
        ymap = xx*slope + mid + (yy-23.5)*height/48
        interp = cv2.INTER_LINEAR if compact else cv2.INTER_CUBIC
        line = cv2.remap(gray, xx, ymap, interp, borderMode=cv2.BORDER_CONSTANT)
        line = cv2.normalize(line, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(255-line, cv2.COLOR_GRAY2BGR)

    center = (w-1)/2

    def compact_line(channel, width, tilt, height, interp, gamma):
        lo, hi = np.percentile(channel, [25, 88])
        if hi-lo >= 35:
            shift = (np.arange(width, dtype=np.float32)-(width-1)/2)*(1.08*w/width)
            dx = np.broadcast_to(shift, (48, width))
            ymap = (center+tilt*dx)*slope + mid
            ymap += (yy[:, :1]-23.5)*max(4., height*spread)/48
            line = cv2.remap(channel, center+dx, ymap, interp)
            values = np.clip((line.astype(float)-lo)/(hi-lo), 0, 1)
            ink = (255*(values**gamma)).astype(np.uint8)
            variants.append(cv2.cvtColor(255-ink, cv2.COLOR_GRAY2BGR))

    small_slant = w < 32 and h >= .4*w and abs(slope) >= .15
    variants = [straighten(small_slant), cv2.resize(patch, (148, 48), interpolation=cv2.INTER_CUBIC)]
    # 大框斜字在画面边缘也可能混叠。保留原两版用于冲突核对，同一帧最多一票。
    if w >= 32 and h >= .35*w and abs(slope) >= .15:
        variants.append(straighten(True))
        if edge and kind == "door":
            # 斜拍时最小外框含较多深色门板，沿笔画方向收紧留白、增强灰度对比。
            compact_line(gray, 148, 1., 4., cv2.INTER_CUBIC, 2)
    if edge and kind == "door" and w >= 3*h and abs(slope) >= .06:
        # 画面边缘横向拉长的浅色字，用蓝通道消除红漆串色。少量压缩
        # 倾角估计，避免两端仅数像素的笔画被过度校正。
        dx = (xx-center)*(1.08/1.15)
        # 暗色门板上的白字还可用未锐化的红通道核对。所有版本共用同帧冲突检查。
        for index in ((0, 2) if w >= 32 and h >= 9 else (0,)):
            channel = patch[:, :, index]
            lo, hi = np.percentile(channel, [25, 88])
            if hi-lo < 35:
                continue
            scale = .85 if index == 0 else 1.
            ymap = (center+scale*dx)*slope + mid + (yy-23.5)*max(4., 4.*spread)/48
            line = cv2.remap(channel, center+dx, ymap, cv2.INTER_LINEAR)
            if index == 0:
                line = cv2.addWeighted(line, 2.6, cv2.GaussianBlur(line, (0, 0), 3), -1.6, 0)
            ink = np.clip((line.astype(float)-lo)*255/(hi-lo), 0, 255).astype(np.uint8)
            variants.append(cv2.cvtColor(255-ink, cv2.COLOR_GRAY2BGR))

        # 大框用绿色通道保留暗部细节，小框提高灰度对比并减少横向拉伸。
        green = patch[:, :, 1]
        if h >= 9:
            if w < 32:
                compact_line(gray, 120, 1.35, 7., cv2.INTER_CUBIC, 2)
            else:
                compact_line(green, 148, 1., 6., cv2.INTER_CUBIC, 1)
        # 很扁的边缘车门字压缩横向拉伸，收紧上下留白。极矮字使用线性采样，
        # 避免过度锐化，字高足够时增强断笔对比。仍与原版本共用一票。
        if w >= 28 and 8 <= h <= 10:
            if h < 10:
                compact_line(green, 120, 1.35, 4., cv2.INTER_LINEAR, 1)
            else:
                compact_line(green, 120, 1.35, 4., cv2.INTER_CUBIC, 2)
    return variants


class NumberReader:
    """复用本轮规则牌识别器，不二次初始化模型。只处理车体检测器关联的贴纸框。"""

    def __init__(self, reader: BoardReader, *, allowed=None):
        self.recognizer = reader.recognizer
        self.allowed = allowed

    def read(self, frame: np.ndarray | None, vehicle: dict) -> dict:
        empty = dict(sticker_id=None, score=0., box=None, raw_text="")
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3):
            return empty
        batch, boxes, sources = [], [], []
        kinds = vehicle.get("tag_kinds") or []
        edge = vehicle.get("clipped", False)
        for i, raw in enumerate(vehicle.get("tags") or []):
            kind = kinds[i] if i < len(kinds) else None
            box = _box(raw, frame.shape, frame if edge and kind == "door" else None)
            if not box or box in boxes:
                continue
            x, y, w, h = box
            views = _variants(frame[y:y+h, x:x+w], kind, edge=edge)
            batch.extend(views)
            boxes.extend([box] * len(views))
            sources.extend([kind] * len(views))
        if not batch:
            return empty
        from rapidocr.ch_ppocr_rec import TextRecInput

        result = self.recognizer(TextRecInput(img=batch, return_word_box=True))
        words = getattr(result, "word_results", None) or ()
        reads, complete, candidates, excluded = [], [], {}, set()
        for i, (box, text, score) in enumerate(zip(boxes, result.txts or (), result.scores)):
            if text and 0 < score <= 1:
                code = _number(text)
                # 保留原始字符分数供复核，越界编号不参加同帧冲突判断或投票。
                char_min = _weakest_char(text, words[i]) if code and i < len(words) else None
                small = box[2] < 32 or box[3] < 9
                threshold = SMALL_SCORE if small else DOOR_SCORE if sources[i] == "door" else MIN_SCORE
                if code and self.allowed is not None and code not in self.allowed:
                    if score >= threshold:
                        excluded.add(code)
                    code = None
                if code and score >= threshold:
                    candidates[code] = max(candidates.get(code, 0.), float(score))
                # 斜拍车门小白字常只有最后一位混叠，整行平均分仍然很高。
                char_limit = SMALL_SCORE if small and sources[i] == "door" else MIN_CHAR_SCORE
                valid = score >= threshold and char_min is not None and char_min >= char_limit
                reads.append(dict(sticker_id=code if valid else None, char_min=char_min,
                                  score=float(score), box=box, raw_text=text))
                if code and char_min is not None:
                    complete.append(reads[-1])
        if not reads:
            return empty
        trusted = [r for r in reads if r["sticker_id"]]
        # 同号跨帧复核需保留范围内的完整原读数，分数不足时仍不计作有效票。
        def rank(r):
            return r["score"], r["char_min"] or 0.

        best = max(trusted or complete or reads, key=rank)
        # 同图的不同预处理只取一次。先过滤残字和越界号，再选整行分更高的有效读数。
        if len(candidates) > 1:
            best = dict(best, candidate_scores=candidates)
            if not trusted or any(r["sticker_id"] != best["sticker_id"] and rank(r) == rank(best)
                                  for r in trusted):
                best.update(sticker_id=None, conflicts=sorted(candidates))
        if excluded:
            best["out_of_range"] = sorted(excluded)
        return best
