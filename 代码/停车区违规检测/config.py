"""采集参数。时间一律使用平台仿真秒，长度用米，速度用 m/s。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
PROBES = ROOT / "probes"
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
STICKER_IDS = frozenset(f"B-{n:02d}" for n in range(1, 7))  # 六辆车的合法编号，不代表违停名单
OCR_THREADS = 3
OCR_DET_MIN_SIDE = 224
SURVEYS = ROOT / "surveys"
DRIVE_INTERVAL_S = 0.33
RESERVE_S = 5.0
VISION_INTERVAL_S = 0.18
MAX_VISION_AGE_S = 2.0
MAX_REPLANS = 3
REVIEW_PASSES = 1
BOARD_WINDOW_S = 3.0

# 第二阶段 · 元动力停车区短程直行。仅在仿真训练端使用。
SURVEY_DISTANCE_M = 3.50
SURVEY_SPEED_MPS = 1.00
SURVEY_SPACING_M = 0.35
SURVEY_IDLE_INTERVAL_S = 0.50  # 松刹、起步和停车时补拍
SURVEY_TIMEOUT_S = 18.0
SURVEY_MAX_SPEED_MPS = 1.65
SURVEY_MAX_CROSS_M = 0.20
SURVEY_MAX_YAW_DEG = 3.0
SURVEY_STOP_DECEL = 1.20
SURVEY_GROUND_MIN = 0.76
