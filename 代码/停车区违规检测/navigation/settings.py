"""停车巡检几何与控制参数。距离 m，时间 s，配置车速 km/h，角度以弧度计算。"""

# 停车排相邻车位拼合，巡检通道距车位外沿，通行净空（均按主车中心定位）。
ROW_TOLERANCE_M = 0.6
ROW_GAP_M = 2.0
LANE_OFFSET_M = 3.0
END_OVERLAP_M = 1.5
PAIR_MAX_GAP_M = 9.0
MAX_SINGLE_DEPTH_M = 7.5
BODY_MARGIN_M = 0.50
TRACKING_MARGIN_M = 0.28  # 额外规划裕量，实时用实际姿态再核查
WHEELBASE_M = 2.70
MAX_WHEEL_ANGLE_RAD = 0.70
TURN_RADIUS_M = 5.5
PATH_STEP_M = 0.16
GRID_M = 0.50
MAX_EXPANSIONS = 48_000
MAX_CONNECTIONS = 16  # 一次接入时允许尝试的 A* 候选数上限

# 以下为仿真起始调参值。目标加减速度用于车速规划，实测值仍需从遥测复核。
PATROL_KMH = 10.0
TRANSIT_KMH = 16.0
SURVEY_KMH = 5.0
SLOW_KMH = 4.0
MAX_SPEED_KMH = 30.0
MAX_ACCEL_MPS2 = 5.0
ACCEL_MPS2 = 1.50
DECEL_MPS2 = 1.80
TURN_SPEED_KMH = 9.0
TURN_90_SPEED_KMH = 8.0
S_BEND_SPEED_KMH = 7.0
TURN_LATERAL_MPS2 = 1.35
TURN_PREVIEW_DECEL_MPS2 = 0.85
TURN_PREVIEW_S = 0.55
TURN_EXIT_HOLD_M = 1.5
MAX_LOOKAHEAD_M = 3.2
PURSUIT_OFFSET_M = 1.10
STOP_TOLERANCE_M = 0.65
SETTLE_S = 0.3
STALL_TIMEOUT_S = 4.0
MAX_CROSS_TRACK_M = 0.85
MAX_FOLLOW_ANGLE_DEG = 37.0

# 现场车辆引导。以下速度按 m/s，低于控制器的 3 m/s 保护阈值。
GUIDANCE_STEP_M = 1.6
CLEAR_MPS = 2.70
SHIFT_MPS = 2.30
BEND_MPS = 2.00
NEAR_MPS = 2.28
READ_MPS = 1.80
VIEW_WINDOW_M = 1.55
FOCUS_SPACING_M = .12

# 仅在正式模式尚未读清车号时使用。按短窗降速和进出窗响应估算补拍开销。
RETAKE_MPS = 1.10
RETAKE_RADIUS_M = 1.10
RETAKE_BUDGET_S = 13.
RETAKE_MARGIN_S = 4.  # 不占用 config.RESERVE_S，另给驻车和识别留时间

# 按常规读号速度无法在可用时间内跑完时，仅加快弯道、横移和观察段。
# 空段仍保持 CLEAR_MPS，补拍预算按预计额外用时计。
LONG_ROUTE_GAIN_MPS = .20
LONG_ROUTE_RETAKE_MPS = 1.45
LONG_ROUTE_RETAKE_BUDGET_S = 5.

# 相机避障。仿真时间以秒计，障碍物尺寸和间隔以米计。
HAZARD_INTERVAL_S = .12
PREDICTION_S = 3.0
CROSSING_LOOKAHEAD_S = 5.5  # 横穿车额外检查进入和驶离路口的时间，制动点留在交叉通道外
FORECAST_STEP_S = .10     # 同一时刻核对两车矩形，另加采样间隙保护
ESCAPE_RETRY_S = .30      # 只限制重复搜索曲线，每一帧都复查已选路径
ESCAPE_ACCEL_MPS2 = .90   # 起步/再加速的保守估计，另验较快到达的情况
ESCAPE_DELAY_S = .35      # 制动释放、踏板反馈和转向响应时间
ESCAPE_KEEP_S = .65       # 目标短时被裁切时保留已通过检查的驶离动作
ESCAPE_RADIUS_M = 4.9     # 短程转出半径，仍大于转向限幅下的最小半径
LANE_MEMORY_S = 45.       # 只在本次巡检内保留确认的行驶段，供路线排序
CLEAR_HOLD_S = .65         # 放行前要求连续观察到前路畅通
GROUND_HARD_MIN = .50     # 无目标时，低于此比例仍视为严重未知遮挡，锁定保护
FINISH_PREVIEW_M = 15.    # 预留制动、双圆弧侧移和回正距离，逐帧复核终点
PARK_OBSERVE_S = .45      # 低速准备挂 P 时继续观察，允许新入画的后车形成速度估计
PARK_STRAIGHT_M = 1.5    # 选择新的驻车点时，最后一段保持直行
VEHICLE_STATIC_S = 1.6    # 未确认运动的银车也先观察，避免从正在横穿的车前抢行
DETOUR_PREVIEW_M = 20.
DETOUR_MAX_EXTRA_M = 12.
DETOUR_RETRY_S = .75
DETOUR_WIDE_M = 23.       # 常规接回点被占用时最多向前再找的距离
DETOUR_CLEARANCE_M = 1.5  # 代价相近时偏好车身与障碍轮廓之间有足够余量的路径
WAIT_REPLAN_S = 1.6       # 持续让行时从停稳姿态重试更宽的接回范围
MOVING_STOP_S = 4.        # 曾经移动的车辆需连续静止更久才允许尝试绕行
YIELD_DECEL_MPS2 = 1.20
YIELD_RESPONSE_S = .35
YIELD_BUFFER_M = .65
REVISIT_MAX_S = 16.       # 只用停车、终读和提交预留之外的时间

# 覆盖规划。两区均可穿行，采样点衡量潜在车辆能否在近景中被观察。
COVERAGE_CELL_M = 3.5
COVERAGE_RANGE_M = 15.
PREFERRED_RANGE_M = 9.
SWEEP_PITCH_M = 21.
SWEEP_ALTERNATIVES = 4    # 通道图中每种道数保留的备选前缀和完整路线数
SWEEP_MAX_DETOURS = 4     # 单条开场路线可连续绕开的障碍组数
PARKED_RADIUS_M = 2.55
