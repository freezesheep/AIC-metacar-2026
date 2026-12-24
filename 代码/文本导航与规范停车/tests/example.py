"""纯离线的合成测试数据。绝不连接训练端，也不写入正式 captures。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import metacar
import numpy as np

from capture import record


def box(key, x, y, length, width, angle=0):
    return {
        "id": key,
        "pos_x": x,
        "pos_y": y,
        "pos_z": 0,
        "length": length,
        "width": width,
        "ori_x": 0,
        "ori_y": 0,
        "ori_z": angle,
    }


def static_data():
    buildings = [
        dict(box(f"B-{i}", x, y, a, b, angle), name=name, height=22)
        for i, (name, x, y, a, b, angle) in enumerate(
            [
                ("示例园区 A 栋", -28, 14, 24, 15, 0),
                ("示例园区 B 栋", 15, 20, 30, 12, 0),
                ("门诊楼", 35, -11, 15, 24, 12),
                ("综合楼", -30, -18, 19, 15, -15),
            ]
        )
    ]
    regions = [
        dict(box("P-01", -6, -19, 22, 7), type=0),
        dict(box("Z-01", 13, -19, 9, 7), type=1),
        dict(box("F-01", 37, 8, 10, 10), type=2),
    ]
    data = {
        "roads": [],
        "route": [],
        "sub_scenes": [
            {"name": "模拟场景 · 文本导航与规范停车", "start_point": None, "end_point": None}
        ],
        "vla_extension": {"buildings": buildings, "regions": regions},
    }
    return metacar.SceneStaticData.model_validate(data, by_name=True)


def message(t, *, speed=0.0, name="模拟场景 · 文本导航与规范停车", gear=None, x=-13):
    slots = [dict(box(100 + i, -15 + 3 * i, -19, 5.5, 2.65, 90), type=30) for i in range(7)]
    objects = slots + [
        dict(box(200, -9, -19, 4.8, 2.15, 90), type=6),
        dict(box(201, 4 + t, 1, 4.8, 2.15, 0), type=6),
    ]
    camera_info = [
        {
            "id": label,
            "position": {"x": 1.2, "y": 0, "z": 1.5},
            "orientation": {"ori_x": 0, "ori_y": 0, "ori_z": yaw},
            "fov": 90,
            "intrinsic_matrix": [480, 0, 480, 0, 480, 270, 0, 0, 1],
            "image_width": 960,
            "image_height": 540,
        }
        for label, yaw in [("前视 / CAM-01", 0), ("右视 / CAM-02", 90)]
    ]
    car = {
        "id": 1,
        "speed": speed,
        "gear": gear if gear is not None else (1 if t < 0.20 else 3),
        "throttle": 0,
        "brake": 0,
        "steering": 0,
        "length": 4.8,
        "width": 2.1,
        "height": 1.6,
        "left_blinker_on": False,
        "right_blinker_on": False,
        "hazard_lights_on": False,
        "brake_lights_on": False,
        "headlights_on": False,
    }
    return metacar.SimCarMsg.model_validate(
        {
            "trajectory": [],
            "main_vehicle": car,
            "traffic_light_groups": [],
            "scene_status": {
                "sub_scene_name": name,
                "used_time": t,
                "time_limit": 100,
                "end_point": None,
            },
            "pose_gnss": {
                "pos_x": x,
                "pos_y": -3,
                "pos_z": 0,
                "ori_x": 0,
                "ori_y": 0,
                "ori_z": -14,
                "vel_x": speed,
                "vel_y": 0,
                "vel_z": 0,
            },
            "sensor": {"ego_rgb_cams": camera_info, "v2x_cams": []},
            "obstacles": [
                dict(o, height=1, vel_x=0, vel_y=0, vel_z=0, extra_info=None) for o in objects
            ],
        },
        by_name=True,
    )


def images(msg):
    result = []
    for i, camera in enumerate(msg.sensor.ego_rgb_cams):
        img = np.full((540, 960, 3), [(63, 42, 15), (82, 60, 17)][i], np.uint8)
        for k, color in enumerate(
            [
                (188, 210, 220),
                (128, 191, 244),
                (126, 193, 80),
                (190, 118, 41),
                (178, 119, 133),
                (89, 112, 209),
                (107, 89, 74),
                (49, 42, 40),
            ]
        ):
            img[135:386, 48 + k * 108 : 48 + (k + 1) * 108] = color
        cv2.putText(
            img,
            "SYNTHETIC   /   " + ["FRONT", "RIGHT"][i],
            (48, 83),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (253, 251, 234),
            3,
            cv2.LINE_AA,
        )
        t = msg.scene_status.used_time
        cv2.putText(
            img,
            f"OFFLINE TEST     T + {t:05.2f} s",
            (48, 474),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (230, 216, 190),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(img, (50 + int(t * 160) % 858, 406), 7, (40, 176, 223), -1)
        result.append(metacar.CameraFrame(id=camera.id, frame=img))
    return result


class OfflineScene:
    def __init__(self, frames):
        self.frames = frames
        self.static = static_data()
        self.commands = []

    def get_scene_static_data(self):
        return self.static

    def main_loop(self):
        yield from self.frames

    def set_vehicle_control(self, command, vla_extension=None):
        assert vla_extension is None
        self.commands.append(command)


if __name__ == "__main__":
    import time

    sys.stdout.reconfigure(encoding="utf-8")

    def sequence():
        for i in range(51):
            msg = message(i / 10)
            yield msg, images(msg)
            time.sleep(0.01)

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("examples")
    print(record(OfflineScene(sequence()), output=folder, duration=5, interval=0.5)[0].resolve())
