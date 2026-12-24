"""车辆汇入场景解析：交通参与者（算法部分）。"""

import math

from .controller import Obstacle

NON_BLOCKING_TYPES = {12, 13, 15, 26, 30}

def _obstacles(message) -> tuple[Obstacle, ...]:
    return tuple(Obstacle(obj.id, obj.pos_x, obj.pos_y, -math.radians(obj.ori_z),
                          obj.vel_x, obj.vel_y, obj.length, obj.width)
                 for obj in message.obstacles
                 if obj.type.value not in NON_BLOCKING_TYPES and obj.id != message.main_vehicle.id
                 and min(obj.length, obj.width) > 0.0)

