"""平台数据解析辅助（由原 metacar_runner 抽出的算法部分）。"""

import math

from .controller import ObservedVehicle, PolylinePath

def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    vehicle_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        # 部分场景把脚本驱动的交通车标成 DYNAMIC；它同样需要按车辆避让。
        ObstacleType.DYNAMIC,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id or item.type not in vehicle_types:
            continue
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.length, item.width,  # 异常速度由分轨后的位置差分恢复，不能丢掉车身。
        )) or min(item.length, item.width) <= 0.0:
            continue
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x,
            vy_mps=item.vel_y,
            length_m=item.length,
            width_m=item.width,
        ))
    return tuple(result)

