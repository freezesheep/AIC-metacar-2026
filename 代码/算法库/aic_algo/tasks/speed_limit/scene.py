"""限速行驶（附件一 2.9）的平台数据解析：从障碍物中解析限速牌。"""

import re

DEFAULT_SIGN_KMH = 10.0


def _parse_speed_limit(obstacles, default_kmh: float = DEFAULT_SIGN_KMH) -> float | None:
    """从障碍物 extra_info 中解析限速值，格式 ``SpeedLimit|30`` km/h。

    平台把限速牌作为障碍物下发：``ObstacleType.SPEED_LIMIT_SIGN``（数值 26），
    限速值以 ``"SpeedLimit|30"`` 形式放在 ``ObstacleInfo.extra_info`` 里。
    同帧出现多个限速牌时取最严格值；看到限速牌但没有可解析数值时使用保守的
    ``default_kmh``；未看到限速牌时返回 None。
    """
    try:
        from metacar.models import ObstacleType
        sign_type = ObstacleType.SPEED_LIMIT_SIGN
    except ImportError:
        sign_type = None

    limits: list[float] = []
    for item in obstacles or ():
        text = getattr(item, "extra_info", None) or ""
        match = re.search(r"SpeedLimit\s*\|\s*([0-9]+(?:\.[0-9]+)?)",
                          text, re.IGNORECASE)
        if match:
            try:
                limits.append(float(match.group(1)))
            except ValueError:
                continue
        elif sign_type is not None and getattr(item, "type", None) == sign_type:
            limits.append(float(default_kmh))
    return min(limits) if limits else None
