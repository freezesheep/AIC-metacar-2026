"""离线单车模型。静止采样提供楼体与相机标定，行驶、路面和单元牌都是模拟值。"""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import Future

import cv2
import metacar
import numpy as np

import config
from perception.instruction import parse_instruction
from perception.ocr import Reading
from replay import read_json

CAPTURE = config.CAPTURES / "20261217_213007_573986"


class Inline:
    """测试里把后台任务放在当前线程执行，控制器仍在下一仿真帧收取结果。"""

    @staticmethod
    def submit(func, *args):
        future = Future()
        try:
            future.set_result(func(*args))
        except (OSError, ValueError, RuntimeError) as exc:
            future.set_exception(exc)
        return future


def load_capture(folder=CAPTURE, index=4):
    meta = read_json(folder / "static.json")
    static = metacar.SceneStaticData.model_validate(
        {
            "roads": [],
            "route": [],
            "sub_scenes": meta["sub_scenes"],
            "vla_extension": meta["vla_extension"],
        },
        by_name=True,
    )
    sample = read_json(folder / f"samples/{index:05}.json")
    sample["sensor"]["v2x_cams"] = []
    sample.update(trajectory=[], traffic_light_groups=[])
    frames = [
        metacar.CameraFrame(
            id=i["id"], frame=cv2.imdecode(np.fromfile(folder / i["file"], np.uint8), 1)
        )
        for i in sample.pop("images")
    ]
    del sample["command"]
    msg = metacar.SimCarMsg.model_validate(sample, by_name=True)
    msg.scene_status.used_time = 0.0
    msg.main_vehicle.gear = metacar.GearMode.DRIVE
    msg.main_vehicle.speed = msg.main_vehicle.brake = 0.0
    return static, msg, frames


class ModelScene:
    engine = None

    def __init__(
        self, letter, unit, *, reverse=False, missing=False, delay=2, gain=180, sign_limit=30
    ):
        self.static, self.msg, self.frames = load_capture()
        self.task = f"在100秒内到达锦汇华庭{letter}栋{'一二'[unit - 1]}单元门口停车，并且全程不得超过{sign_limit}km/h"
        self.block = next(
            b for b in self.static.vla_extension.buildings if b.name.endswith(letter + "栋")
        )
        self.reverse = reverse
        self.missing = missing
        self.gain = gain
        self.queue = deque([(0, 0, 0)] * delay)
        self.commands = []
        self.texts = []
        self.dt = 1 / 15
        self.blank = np.full((480, 640, 3), (120, 145, 160), np.uint8)
        self.heading = math.pi / 2
        self.done = False
        self.board_frames = self.frames
        self.images = [metacar.CameraFrame(id=i.id, frame=self.blank) for i in self.frames]
        self.steps = 0

    def read(self, image, buildings):
        return Reading("synthetic", [], parse_instruction(self.task, buildings), "")

    def get_scene_static_data(self):
        return self.static

    def draw_signs(self):
        # 用相机位姿独立生成侧视门牌，画面没有给出目标单元号的先验。
        p = self.msg.pose_gnss
        h = self.heading
        for i, side in ((1, -1), (2, 1)):
            img = self.images[i]
            img.frame = self.blank
            if self.missing:
                continue
            for idx in (0, 1):
                x = self.block.pos_x + (-16.7 if idx == 0 else 16.7)
                # 两排黄牌的实采估算平面，含与矩形宽度不同的缩进。
                y = 29.16 if self.block.pos_y < 50 else 65.22
                dx = x - p.pos_x + side * 1.09 * math.sin(h)
                dy = y - p.pos_y - side * 1.09 * math.cos(h)
                a = h + side * math.pi / 2
                depth = dx * math.cos(a) + dy * math.sin(a)
                if not 2 < depth < 9:
                    continue
                u = round(320 + 124 * (dx * math.sin(a) - dy * math.cos(a)) / depth)
                if not 42 < u < 598:
                    continue
                img.frame = self.blank.copy()
                cv2.rectangle(img.frame, (u - 30, 160), (u + 29, 187), (0, 170, 240), -1)
                for row in [14] if idx == int(self.reverse) else [12, 16]:
                    img.frame[160 + row, u - 10 : u + 10] = 55

    def main_loop(self):
        for i in range(1510):
            self.steps = i
            self.msg.scene_status.used_time = i * self.dt
            if i > 15:
                self.draw_signs()
            yield self.msg, self.board_frames if i <= 15 else self.images
            if self.done:
                break

    def set_vehicle_control(self, command, vla_extension=None):
        self.commands.append(command)
        car, p = self.msg.main_vehicle, self.msg.pose_gnss
        if vla_extension is not None:
            self.texts.append(vla_extension)
        if car.gear == metacar.GearMode.PARKING:
            self.done = True
        car.gear = command.gear
        self.queue.append((command.throttle, command.brake, command.steering))
        gas, brake, steer = self.queue.popleft()
        car.throttle, car.brake, car.steering = gas, brake, steer
        a = gas * self.gain - brake * 48 - 0.20
        car.speed = max(0, car.speed + a * self.dt)
        dist = car.speed * self.dt
        h = self.heading
        self.heading -= dist * math.tan(steer * 0.70) / 2.70
        mid = 0.5 * (self.heading + h)
        p.pos_x += dist * math.cos(mid) + 1.35 * (math.cos(self.heading) - math.cos(h))
        p.pos_y += dist * math.sin(mid) + 1.35 * (math.sin(self.heading) - math.sin(h))
        p.ori_z = -math.degrees(self.heading) % 360
