"""采集参数。时间一律使用平台仿真秒，长度用米，速度用 m/s。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
LOGS = ROOT / "logs"
RUNS = ROOT / "runs"
DURATION_S = 5.0
INTERVAL_S = 0.5
MAX_PENDING = 3  # 后台 PNG 写盘积压时跳过中间样本，控制帧照常发送
PARK_SPEED_MPS = 0.05
QUIET_SPEED_MPS = 0.15  # 允许零速回显短时抖动，实际发 P 挡仍须满足 PARK_SPEED_MPS
HOLD_BRAKE = 0.02
PARK_SETTLE_S = 0.10
PARK_DRIFT_M = 0.005

# 同一任务由两个不同仿真时刻的完整读数确认，同一帧的多相机只算一票。
OCR_THREADS = 3
OCR_DET_MIN_SIDE = 224
OCR_MIN_LINE_SCORE = 0.80
OCR_CONFIRMATIONS = 2
OCR_WINDOW = 3
OPENING_CAMERA_WAIT_S = 4.0  # 仅静止读牌时允许等待相机初始化，行驶中缺帧立即制动
BOARD_TIMEOUT_S = 14.0  # 相机重试计入开场读牌总时限
OPENING_SETTLE_S = 0.25  # 带速重开后，在此时间内位置和航向须保持稳定
MAX_CONTROL_INTERVAL_S = 0.5  # 正常行驶超过此间隔仍锁定保护停车
START_RECOVERY_FRAMES = 3  # 仅首次起步前，长间隔后连续正常的控制帧数
START_DRIFT_M = 0.03  # 相对本轮起点的累计位移容差

# 楼门口导航。车身按定位点居中，运动学参数及门前偏移待训练端标定。
WHEELBASE_M = 2.70
MAX_WHEEL_ANGLE_RAD = 0.70
UNIT_OFFSET_M = 16.72  # 锦汇华庭，沿楼体长边相对楼心的偏移。面向楼体左一右二。
NAV_START_YAW_DEG = 5.0  # 正式导航按实测姿态接入路线，仅允许小幅起点偏角
DOOR_APPROACH_M = 5.0  # 剩余这段距离时进入低速段，包括刹停所需距离
DOOR_APPROACH_KMH = 4.5
DOOR_PREVIEW_S = 0.50  # 按实时车速补偿收油、刹车响应时间
DOOR_PREVIEW_DECEL_MPS2 = 1.0  # 根据剩余距离反推速度上限，保留末端制动力余量
UNIT_CONFIRMATIONS = 3  # 仅用于离线复查历史门牌画面
SIGN_DEPTH_M = 2.4  # 中央通道四处门牌相对楼体矩形前沿的平均纵向偏移
EFFECTIVE_FOCAL_PX = 124.0  # 实采 640×480、120° 相机多视图拟合
GRID_M = 0.25
TURN_RADIUS_M = 6.5 #6.5
TURN_SPEED_KMH = 11.0  # 45° 以内的普通弯
TURN_90_SPEED_KMH = 10.0  # 直角及更长的同向弯，45° 到 90° 之间平滑过渡
S_BEND_SPEED_KMH = 9.0  # 短距离内需要反打方向的连续弯
TURN_LATERAL_MPS2 = 1.5  # 用规划曲率估算的横向加速度目标上限
TURN_PREVIEW_DECEL_MPS2 = 0.85  # 提前收速，减小入弯后继续刹车的幅度
TURN_PREVIEW_S = 0.8  # 按巡航速度折算进弯前的响应距离
TURN_EXIT_HOLD_M = 1.5  # 出弯尚未回正时最多延后这段距离恢复巡航
MAX_LOOKAHEAD_M = 3.4  # 普通路线纯跟踪预瞄上限，过短会放大直道上的横偏和航向偏差
PASSAGE_MAX_LOOKAHEAD_M = 2.7  # 车间通道单独按低速调整预瞄
PARK_ENTRY_LOOKAHEAD_M = 2.2  # 入库最后 8 m 的预瞄上限
BODY_MARGIN_M = 0.5
DOOR_STANDOFF_M = 3.5
# 园区入口。None 根据相邻东西馆或南北馆估算；手动指定时填世界东向的数学角度。
# 0 表示东为 +X，-90 表示东为 -Y。不影响住宅单元、指定车位与空位任务。
CAMPUS_EAST_DEG = None
# 巡航目标速度（km/h），直接修改数值即可调整。有效上限取 min(设定值, 0.92 × 任务限速)；
# 弯道、门前、泊车入库和近障碍时仍有各自的更低限速。规则上限由任务牌决定（常见 30 km/h）。
# 注意：平台小油门在约 17.2 km/h 存在传动受限平台，未加满油门脉冲前实际速度可能卡在该值附近。
RESIDENTIAL_CRUISE_KMH = 25.0  # 住宅单元门口与泊车位任务（寻空位/指定车位）的巡航目标
CAMPUS_CRUISE_KMH = 20.0  # 园区方向入口任务的直道巡航目标
CAMPUS_ALIGN_KMH = 15.0  # 园区入口横偏 >0.3 m 或航向差 >6° 时的限速
CAMPUS_PURSUIT_OFFSET_M = 1.10  # 从车身中心向后移的跟踪参考点，单位 m
CAMPUS_STOP_DELAY_S = 0.15
CAMPUS_STOP_FLOOR_M = 0.07
FACE_WALL_CREEP_M = 1.5  # 园区入口最终低速段，按距停车点的剩余里程计算
FACE_WALL_CREEP_MPS = 0.6
FINAL_STRAIGHT_M = 4.0
TARGET_SIZE_M = 8.0
PATH_STEP_M = 0.125
MAX_EXPANSIONS = 350_000
# 二维占用地图与最优路径：栅格分辨率、可视化覆盖半径和 A* 净距代价。
MAP_RESOLUTION_M = 0.20
MAP_RADIUS_M = 30.0
PLANNER_CLEARANCE_WEIGHT = 0.55  # A* 每步净距附加代价权重，0 表示退化为最短路径
PLANNER_CLEARANCE_PREF_M = 1.8  # 期望距障碍边界的额外净距

# 实时避障。距离沿规划轨迹计算，按车身扫过的范围判断，单位 m 和仿真秒。
YOLO_MODEL = ROOT / "models" / "yolox_tiny.onnx"
YOLO_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
YOLO_CONFIDENCE = 0.35  # 目标概率与类别概率的乘积
YOLO_WEAK_CONFIDENCE = 0.20  # 仅允许多个高度重合且符合小车尺寸的弱候选进入复核
YOLO_ROAD_USER_SCORE = 0.35  # 摩托车、行人候选最低置信度，另按投影高度和宽度复核
YOLO_ZOOM_PERIOD_S = 0.30  # 各镜头共用的局部复核最短间隔，设为 0 可关闭
YOLO_ZOOM_BUDGET_MS = 80.0  # 全图推理过慢时不追加局部推理
YOLO_NMS_IOU = 0.45
YOLO_THREADS = 2  # 后台推理的 CPU 线程数，给转向控制、OCR 和路径搜索留出余量
YOLO_FRONT_PERIOD_S = 0.09
YOLO_MAX_AGE_S = 0.38  # 过期结果既不定位，也不作为路径已清空的证据
YOLO_TIMEOUT_S = 1.2  # 有新画面却无法获得有效前视推理时制动

# 多视角视觉后端（移植自停车区违规检测第二版）：
# 四路相机（前 0、右 1、左 -1、后 2）共享 YOLO11n 实例分割、专项路障和小锥桶模型。
PERCEPTION_BACKEND = "multiview"  # "multiview" 为升级后端；"yolox" 为旧版车辆链路，可回滚
MULTIVIEW_THREADS = 2  # 每个模型会话的 CPU 线程数（四路并发时共 2 个推理线程组）
MULTIVIEW_ROAD_USERS = True  # 前视并行启用旧 YOLOX 的摩托车/行人检测（parking.onnx 仅 vehicle/cone/barrier 三类）
SEG_MODEL = ROOT / "models" / "parking.onnx"
SEG_SHA256 = "8ea5b4774967d4d2bf646750f364653d06097d44c62b56003abf5017b693b90c"
SEG_NAMES = ("vehicle", "cone", "barrier")
SEG_CONFIDENCE = (0.25, 0.25, 0.30)
SEG_NMS_IOU = 0.52
SEG_INPUT_HW = (256, 512)  # 裁去画面上 1/3 后的网络输入（高、宽）
SEG_TOP_CROP_FRACTION = 1.0 / 3.0
OBSTACLE_MODEL = ROOT / "models" / "obstacles.onnx"
OBSTACLE_SHA256 = "a61122e516c525048aa6c15bcceb3cef01b3f6cc2d7a1393c9043082af77eaa5"
OBSTACLE_TYPES = ("cone", "water_barrier", "guardrail", "fence", "warning_board")
OBSTACLE_SCORES = (0.085, 0.37, 0.37, 0.37, 0.40)  # 对应 specialists 阈值，与停车区第二版一致
TINY_CONE_MODEL = ROOT / "models" / "tiny_cones.onnx"
TINY_CONE_SHA256 = "017f4c800690ea48cffabf9457f7a907819a51afbbf468b93325f4332459d3c2"
# 路障几何门控：投影深度、外形尺寸和不确定度。挡板类只在有效视距内采用。
BARRIER_MAX_DEPTH_M = 22.0
BARRIER_FOOTPRINT_M = {"water_barrier": (1.50, 0.46), "guardrail": (4.00, 0.22),
                       "fence": (2.51, 0.43), "warning_board": (1.09, 2.21),
                       "unspecified": (1.6, 0.55)}
BARRIER_SIZE_LIMIT_M = {"water_barrier": (2.8, 1.7), "guardrail": (7.5, 1.6),
                        "fence": (5.2, 2.3), "warning_board": (2.5, 3.3),
                        "unspecified": (3.5, 2.6)}  # (最大投影宽, 最大投影高)
BARRIER_MIN_SCORE = 0.30
BARRIER_WALL_CLEARANCE_M = 2.2  # 专项路障落地点距楼体轮廓小于该值：视为楼体附着物（店面栏杆/楼梯扶手）
VEHICLE_WALL_CLEARANCE_M = 2.2  # 分割模型车辆落地点距楼体小于该值：视为立面/店面误检（旧 YOLOX 链路不适用）
VEHICLE_MIN_HEIGHT_M = 0.70  # 分割模型车辆的物理尺寸下限与上限，滤掉细条状框
VEHICLE_MIN_WIDTH_M = 0.90
VEHICLE_TOP_CROP_MARGIN_PX = 2  # 车辆框顶距网络裁剪上沿不超过该像素数视为被立面截断；调大停用该门控（仅诊断）
CONE_MIN_SCORE = 0.15
VEHICLE_VIEW_M = 18.0  # 车轮接地点最大投影深度，远端只提供减速和选路依据
VEHICLE_MAX_HEIGHT_M = 4.8  # 含客车、货车及单目误差，拒绝整栋楼大小的框
VEHICLE_WALL_GAP_M = 0.95  # 车辆框底边到建筑外轮廓的复核距离，单独贴墙不会被过滤
VEHICLE_WALL_HITS = 3  # 贴墙且外观异常的框须多帧定位一致，普通车辆仍为两帧
VEHICLE_VOTE_GAP_S = 0.65  # 连续观测的最大间隔。超时只重计票数，不能清空盲区
VEHICLE_CLEAR_FRAMES = 3  # 同一相机的可见区域连续空检次数
VEHICLE_CLEAR_SPAN_S = 0.40  # 空检最短覆盖时长，重复或过期画面不累计
SIDE_VIEW_PERIOD_S = 0.20  # 直行时每路侧视采样间隔，单位为仿真秒
SIDE_FAST_PERIOD_S = 0.10  # 转弯、接近障碍
SIDE_BUSY_PERIOD_S = 0.35  # 前视推理积压时让出计算资源
SIDE_NEAR_M = 12.0
SIDE_RATE_HOLD_S = 0.60
STATIC_MEMORY_RANGE_M = 32.0  # 超出规划视距后逐步退出当前地图
STATIC_MEMORY_S = 15.0  # 规划视距以外失去观测时的保留期，近场盲区不能靠超时清空
STATIC_SIDE_CLEAR_S = 1.6  # 斜视、相机切换时要求更长的连续可见空检
FUSION_SYNC_S = 0.40  # 跨镜头保留互补轮廓的最长观测时差
PASSAGE_RADIUS_M = 6.5  # 受阻时尝试的低速绕行半径，常规规划沿用 TURN_RADIUS_M
GUARDRAIL_VIEW_M = 20.0  # 银色波形护栏，两端落地点都应在有效测距范围内
GUARDRAIL_RADIUS_M = 0.15  # 横梁半厚、柱脚和端部余量，另计测距误差和车身净距
OBSTACLE_LOOKAHEAD_M = 22.0
OBSTACLE_SPEED_KMH = 7.0  # 绕过附近目标时的车速上限
OBSTACLE_REACTION_S = 0.45
OBSTACLE_EXTRA_DELAY_S = 0.22  # 低帧率、异步感知的额外预留上限，秒
YIELD_MAX_DECEL_MPS2 = 4.0  # 动态让行制动的目标减速度上限（平台 |a|≤5，给踏板回显过冲留余量）
PARKED_MOTION_SHADOW_M = 3.0  # 附近存在同类静止轨迹时，不把停放车当作移动目标（抑制投影漂移误判）
VEHICLE_EDGE_SIGMA_SCALE = 1.6  # 车辆框贴画面左右边缘时纵向测距不确定度放大倍率
YIELD_CLEAR_S = 0.30  # 横穿冲突解除后连续无冲突的时间，秒
# 升档（平台约 17.2 km/h 小油门速度上限的突破）：目标明显更高且车速持续稳定在该平台时，
# 发一次约 0.10 s 的油门 1.0 脉冲；随后用恢复油门观察再交回速度闭环；减速回临界值以下后重新开放。
UPSHIFT_ENABLED = True
UPSHIFT_SPEED_BAND_KMH = (16.6, 17.8)  # 认定为 17 km/h 平台的持续速度区间
UPSHIFT_HOLD_S = 0.60  # 在区间内稳定保持多久才触发升档
UPSHIFT_TOLERANCE_KMH = 0.50  # 稳定窗口内允许的最大速度波动
UPSHIFT_TARGET_MARGIN_KMH = 1.8  # 目标速度至少高出实测多少才升档（约 0.5 m/s）
UPSHIFT_MAX_ACCEL_MPS2 = 0.50  # 单帧加速度超过该值视为仍在加速通过，不触发
UPSHIFT_PULSE_S = 0.10  # 油门 1.0 脉冲时长（约 3 帧）
UPSHIFT_PULSE_THROTTLE = 1.00
UPSHIFT_SETTLE_S = 0.60  # 脉冲后用恢复油门观察的时长
UPSHIFT_RESUME_THROTTLE = 0.008  # 观察段恢复油门下限
UPSHIFT_THROTTLE_LIMIT = 0.10  # 触发时允许的最大常规油门
UPSHIFT_REARM_KMH = 15.0  # 车速降到该值以下后重新允许下一次升档
UPSHIFT_MIN_REMAINING_M = 15.0  # 距终点/障碍太近时不升档
BLOCKED_REVIEW_S = 0.35  # 长时间受阻后恢复原路所需的连续复核时间，秒
BLOCKED_REPLAN_S = 1.5  # 等待时仅在障碍布局变化后再试算，最小间隔，秒
OBSTACLE_WAIT_S = 3.0  # 前视信号故障及短退试算的时限，不用于判定车辆候选消失
REPLAN_MAX_AGE_S = 1.2  # 运动中拒绝过时的候选路线
REPLAN_MAX_TRIES = 3  # 在同一路段连续失败的上限，通过后重新计数
RESUME_DISTANCE_M = 0.35  # 复用原轨迹时，车辆中心距最近轨迹点的上限
RESUME_HEADING_DEG = 15.0  # 停稳或低速时容许的航向误差，车速上升后收紧
IMPACT_DECEL_MPS2 = 7.5  # 速度同时明显突降才锁定，排除低速噪声
STALL_TIMEOUT_S = 1.4  # 已正常行驶后，持续给油而无有效位移
RETREAT_DISTANCE_M = 1.5  # 停稳重算无解后沿已走过的直线短退，设为 0 可关闭
RETREAT_SPEED_MPS = 0.55  # 短退目标上限，后视刷新较慢时按可核实的距离收紧
RETREAT_THROTTLE_MAX = 0.011  # 倒挡低速油门上限，仍受加速度、车速及反馈约束
RETREAT_TIMEOUT_S = 10.5  # 包括等待换挡与两端停稳，不含预先试算绕行路线

# 仿真空位泊车。沿车位长轴正向驶入，以下距离相对主车中心与车位中心。
PARK_ENTRY_KMH = 4.0
PARK_REVIEW_M = 10.0
PARK_WAIT_M = 6.0
PARK_REVIEW_TIMEOUT_S = 3.0
PARK_CLEAR_FRAMES = 3
PARK_YAW_DEG = 3.0
PARK_INSIDE_MARGIN_M = 0.015

# 不规则园区。匹配距离从车位边缘算到建筑物外轮廓，单位 m。
SLOT_MATCH_M = 0.15
OPEN_BUILDING_DISTANCE_M = 15.0
OPEN_PARK_LONG_M = 0.10
OPEN_PARK_CROSS_M = 0.10
OPEN_PARK_YAW_DEG = 2.0

# 低速采集专用于元动力 VLA 训练端，和静止采样分开保存。
SURVEYS = ROOT / "surveys"
SURVEY_SPEED_MPS = 3.0
SURVEY_MIN_SPEED_MPS = 0.8
SURVEY_MAX_SPEED_MPS = 3.5
SURVEY_ACCEL_MPS2 = 1.4  # 参考速度的爬升率和加速反馈目标上限，非实测峰值
SURVEY_BRAKE_MPS2 = 1.4  # 估算停车距离，留出制动响应时间
SURVEY_SPACING_M = 0.48
SURVEY_MAX_AUTO_INTERVAL_S = 0.33
SURVEY_MIN_INTERVAL_S = 0.12
SURVEY_TIMEOUT_S = 90.0
SURVEY_MAX_OFFSET_M = 0.85
SURVEY_MAX_YAW_DEG = 5.0


def check_survey_speed(speed: float) -> None:
    if not SURVEY_MIN_SPEED_MPS <= speed <= SURVEY_MAX_SPEED_MPS:
        raise ValueError(f"低速采集限 {SURVEY_MIN_SPEED_MPS} 至 {SURVEY_MAX_SPEED_MPS} m/s")


def survey_interval(speed: float, interval: float | None = None) -> float:
    """提速后按巡航车速缩短采样间隔，保留显式指定的采样周期。"""
    check_survey_speed(speed)
    if interval is None:
        return min(SURVEY_MAX_AUTO_INTERVAL_S, SURVEY_SPACING_M / speed)
    if not SURVEY_MIN_INTERVAL_S <= interval <= 1.0:
        raise ValueError(f"动态采集间隔限 {SURVEY_MIN_INTERVAL_S} 至 1.0 秒")
    return interval
