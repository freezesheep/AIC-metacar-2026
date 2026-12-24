"""巡检近地面检查。允许驶过投影在停车区域内的网格和窄白线。"""
import cv2
import numpy as np
import shapely


# 用区域近边缘的双色纹理确认网格，投影区刚移出画面时只延续相连的纹理。
GRID_EDGE_M = .5
GRID_CONTINUATION_M = 1.


def grid_patch(frame, box):
    """开场的单帧暗色候选有时只是两条黄线围出的路面菱形。"""
    x, y, w, h = box
    hue, sat, value = cv2.split(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV))
    yellow = (hue >= 19) & (hue <= 36) & (sat >= 72) & (value >= 155)
    asphalt = (value >= 65) & (value < 137) & (sat < 80)
    return yellow.mean() > .15 and asphalt.mean() > .3 and (yellow | asphalt).mean() > .93


def _grid_mask(yellow, asphalt, seed, extent):
    """沿投影边缘延续同一片网格，孤立色块和缝隙不作为地面。"""
    kernel = np.ones((3, 3), np.uint8)
    pattern = ((yellow | asphalt) & extent).astype('uint8')
    # 闭运算只用于连接黄线边缘的抗锯齿像素，最终仍逐像素核对原色。
    count, labels = cv2.connectedComponents(cv2.morphologyEx(pattern, cv2.MORPH_CLOSE, kernel))
    lines = np.bincount(labels[yellow & seed], minlength=count)
    paving = np.bincount(labels[asphalt & seed], minlength=count)
    # 每种颜色至少有三行、每行八个像素的等效面积落在近边缘内。
    linked = extent & ((lines >= 24) & (paving >= 24))[labels]
    stripes = cv2.morphologyEx((yellow & linked).astype('uint8'), cv2.MORPH_CLOSE, kernel)
    runs = np.count_nonzero(stripes[:, 1:] > stripes[:, :-1], axis=1)
    if np.count_nonzero((runs >= 2) & ((asphalt & linked).sum(axis=1) >= 8)) < 3:
        return None
    # 只接纳附近有相反颜色的原始像素，整片黄色物体不能覆盖保护。
    near_dark = cv2.dilate((asphalt & linked).astype('uint8'), np.ones((15, 21), np.uint8))
    near_line = cv2.dilate((yellow & linked).astype('uint8'), np.ones((19, 27), np.uint8))
    return linked & ((yellow & (near_dark > 0)) | (asphalt & (near_line > 0)))


def inspection_ground(frame, camera, zones):
    """与短程直行相同的六段车前检查，返回最差路段的地面像素占比。"""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    ok = (s < 110) & (v > 45) & (v < 250) & ((s < 26) | (h < 41))
    bands = [np.s_[y:y+4, 80-(y-60):80+(y-60)] for y in range(72, 95, 4)]
    if zones is None or zones.is_empty or all(ok[b].all() and v[b].min() >= 65 for b in bands):
        return min(float(ok[b].mean()) for b in bands)

    # 纹理采样延伸到车头上方，保留驶出时最后几行黄线。六段通行检查范围不变。
    crop = np.s_[66:106, 16:144]
    y, x = np.mgrid[crop]
    uv = np.column_stack(((x.ravel()+.5)*camera.w/160-.5, (y.ravel()+.5)*camera.h/120-.5))
    ground = camera.ground(uv)
    inside = shapely.intersects_xy(zones, *ground.T).reshape(x.shape)
    # 正向驶出时区内投影可能先于网格消失，仍需核对边缘内的双色证据。
    seed = shapely.intersects_xy(zones.buffer(GRID_EDGE_M), *ground.T).reshape(x.shape)
    if seed.any():
        hue, sat, value = h[crop], s[crop], v[crop]
        # 阴影和轮胎也可能接近无彩色，网格区不能按灰色一概认作路面。
        ok[crop] &= ~inside | (value >= 65)
        # 暗色格底偏蓝，不能把中性灰色的轮胎、银色车身当作格底。
        yellow = (hue >= 19) & (hue <= 36) & (sat >= 72) & (value >= 155)
        dark = ((value >= 65) & (value < 125) & (sat >= 12) & (sat < 80)
                & (hue >= 95) & (hue <= 150))
        if yellow.any() and dark.any():
            extent = shapely.intersects_xy(zones.buffer(GRID_CONTINUATION_M), *ground.T).reshape(x.shape)
            grid = _grid_mask(yellow, dark, seed, extent)
            if grid is not None:
                ok[crop] &= ~extent | (value >= 65)
                ok[crop] |= grid
                # 远处格底缩小后饱和度较低。只排除已确认的纹理，其余大块灰色仍按遮挡处理。
                grey = ~grid & (sat < 20) & (value >= 65) & (value < 250)
                solid = cv2.morphologyEx(grey.astype('uint8'), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                flanked = np.maximum.accumulate(grid, axis=1) & np.maximum.accumulate(grid[:, ::-1], axis=1)[:, ::-1]
                ok[crop] &= ~(flanked & (solid > 0))
        # 纯白曝光的车位线只接纳薄条。大片白色物体及非地面颜色不予放行。
        white = inside & (sat < 32) & (value >= 250)
        if white.any():
            thick = cv2.morphologyEx(white.astype('uint8'), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            ok[crop] |= white & (thick == 0)
    return min(float(ok[b].mean()) for b in bands)
