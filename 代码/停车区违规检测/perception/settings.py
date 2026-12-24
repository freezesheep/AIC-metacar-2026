"""感知基线参数。除特殊说明外，距离用米，角度用度，HSV 使用 OpenCV 标度。"""

# 优先使用本题人工标定。格式为 camera_id → (fx/w, fy/h, cx/w, cy/h)。
CALIBRATION = {}
# 旧 VLA 样本的 K 把相同视场角分别套到宽、高，640×480 下垂直标称焦距
# 138.56 px、实拍渲染拟合 124 px。仅遇到同类元数据时作为初值，须用本题地标复核。
METACAR_FOCAL_SCALE = 124.0 / 138.564
VIEW_HALF_ANGLE = 56
MAX_VIEW_DEPTH = 12.0
MAX_OBJECT_RANGE = 17.0
MAX_OCCLUSION_ROW = 0.86  # 底部可能出现主车引擎盖

# 车辆尺寸只在被遮挡一面无法测量时用作几何先验，不是车位宽度。
CAR_LENGTH = 4.6
CAR_WIDTH = 1.85
SLOT_LENGTH_RANGE = (3.8, 7.2)
SLOT_WIDTH_RANGE = (1.9, 3.6)
LINE_MIN_M = 1.3
BEV_PIXELS_PER_M = 25
ROAD_COLOR_DELTA = 43
BOARD_HSV = ((14, 112, 90), (41, 255, 255))
STICKER_MIN_SCORE = 0.67
STICKER_MAX_PATCHES = 3
