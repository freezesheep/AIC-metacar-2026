"""用合成场景、独立纵向模型和真实 SDK 数据结构测试，不连接训练端。"""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import metacar
import numpy as np

from .test_zone_capture import message
from zone_approach import Approach, Sight, approach_limit, clear_ground, ray_entry
from zone_board import BoardReader
from zone_data import read_json
from zone_reading import consensus
from zone_run import run_approach

AREA = dict(id="A35", type=2, pos_x=0, pos_y=0, pos_z=0, ori_x=0, ori_y=0,
            ori_z=0, length=50, width=50)
EXT = dict(regions=[AREA], buildings=[])
FRAME = np.full((480, 640, 3), 140, np.uint8)


def msg_at(t, distance=0., speed=0., gear=1):
    msg = message(t, speed=speed, x=34.6-distance, gear=gear)
    msg.pose_gnss.pos_y = -4.05
    msg.pose_gnss.ori_z = 180
    cam = msg.sensor.ego_rgb_cams[0]
    cam.image_width, cam.image_height = 640, 480
    msg.sensor.ego_rgb_cams = [cam]
    return msg


def sight_at(distance, depth=7.93):
    ratio = depth / (depth - distance)
    box = tuple(round(p) for p in (320-67*ratio, 240-70*ratio, 110*ratio, 47*ratio))
    return Sight(FRAME, box, True, "前视 / 0")


class Model:
    """直行估算，包含执行延迟、回显噪声和起步静摩擦。"""
    dt = 1/15

    def __init__(self, engine=350, brake=50, threshold=0, noise=0, delay=False):
        self.engine, self.brake, self.threshold = engine, brake, threshold
        self.noise, self.delay = noise, delay
        self.v = self.x = self.peak = self.t = 0.
        self.gear = 1
        self.last = metacar.VehicleControl()

    def message(self):
        return msg_at(self.t, self.x, self.v+self.noise*math.sin(self.t*62), self.gear)

    def advance(self, cmd):
        if cmd.throttle * cmd.brake or cmd.steering or (cmd.gear.value == 3 and self.v > .11):
            raise AssertionError("踏板冲突、转向或带速换 P")
        effective = self.last if self.delay else cmd
        self.last = cmd
        self.gear = effective.gear.value
        a = effective.throttle*self.engine - effective.brake*self.brake - .15
        v = max(0., self.v+self.dt*a)
        if self.gear == 3 or (not self.v and effective.throttle < self.threshold):
            v = 0.
        self.peak = max(self.peak, v)
        self.x += (self.v+v)*.5*self.dt
        self.v = v
        self.t += self.dt


class ApproachTests(unittest.TestCase):
    def test_rotated_entry_and_clearance(self):
        r = dict(AREA, ori_z=90, length=50, width=20)
        self.assertAlmostEqual(ray_entry((14, 0, 180), r), 4.)
        self.assertTrue(math.isinf(ray_entry((14, 0, 0), r)))
        car = msg_at(0).main_vehicle
        zone, d, limit = approach_limit(EXT, (34.6, -4, 180), car)
        self.assertEqual(zone, "A35")
        self.assertAlmostEqual(d, 9.6)
        self.assertLessEqual(limit, d - car.length/2 - 1.55)
        building = dict(AREA, pos_x=30, length=2, width=2)
        self.assertEqual(approach_limit(dict(EXT, buildings=[building]), (34.6, 0, 180), car)[2], 0)
        with self.assertRaises(ValueError):
            approach_limit(EXT, (34.6, 0, 0), car)
        with self.assertRaises(ValueError):
            approach_limit(dict(EXT, regions=[AREA, dict(AREA, pos_y=80)]), (34.6, 0, 180), car)

    def test_closed_loop_different_gains(self):
        for case in ((40,18,.005), (110,30,.006), (350,50,0), (1100,68,0),
                     (60,50,0,.065,True), (1000,68,0,.025,True)):
            with self.subTest(case=case):
                model = Model(*case)
                controller = Approach(EXT)
                for i in range(400):
                    cmd = controller.update(model.message(), sight_at(model.x) if i >= 6 else Sight())
                    if i < 8:
                        self.assertEqual(cmd.throttle, 0)
                    model.advance(cmd)
                    if controller.done:
                        break
                self.assertTrue(controller.done and not controller.failed, controller.reason)
                self.assertEqual(model.gear, 3)
                self.assertTrue(3.6 < model.x < 4.15)
                self.assertTrue(195 <= sight_at(model.x).box[2] <= 235)
                self.assertLess(model.peak, 1.05)

    def test_stops_on_bad_input_and_never_relaunches(self):
        for issue in ("遮挡", "丢牌", "超速", "无穷", "空值", "横偏", "变时", "回退", "停止"):
            with self.subTest(issue=issue):
                drive = Approach(EXT)
                for i in range(14):
                    drive.update(msg_at(i*.067), sight_at(0))
                msg, sight = msg_at(.95, .025, .4), sight_at(.025)
                if issue == "遮挡":
                    sight.clear = False
                elif issue == "丢牌":
                    sight.box = None
                elif issue in ("超速", "无穷", "空值"):
                    msg.main_vehicle.speed = {"超速":1.8, "无穷":math.inf, "空值":math.nan}[issue]
                elif issue == "横偏":
                    msg.pose_gnss.pos_y += .4
                elif issue in ("变时", "回退"):
                    msg.scene_status.used_time = 2 if issue == "变时" else .1
                cmd = drive.update(msg, sight, halt=issue == "停止")
                self.assertTrue(drive.failed)
                self.assertEqual(cmd.throttle, 0)
                self.assertGreater(cmd.brake, 0)
                for t in range(1, 20):
                    self.assertEqual(drive.update(msg_at(2+t*.067), sight_at(0)).throttle, 0)

    def test_no_launch_before_drive_or_ready(self):
        drive = Approach(EXT)
        for i in range(60):
            cmd = drive.update(msg_at(.1*i, gear=3), sight_at(0))
            self.assertEqual(cmd.throttle, 0)
        self.assertTrue(drive.failed)
        black = FRAME.copy()
        black[320:400, 310:330] = 0
        self.assertFalse(clear_ground(black))
        self.assertTrue(clear_ground(FRAME))
        drive = Approach(EXT)
        for i in range(40):
            cmd = drive.update(msg_at(.1*i), Sight())
            self.assertEqual(cmd.throttle, 0)
        self.assertTrue(drive.failed)

    def test_rule_confirmation(self):
        def view(t, text="R43 仅允许绿色标识", score=.9, h=16):
            return dict(time_s=t, lines=[dict(text=text, score=score, ink_height=h)])
        a, b = view(0), view(.25)
        self.assertEqual(consensus([a,b])[0][0]["rule_code"], "R43")
        for bad in (view(0), view(1, score=.62), view(1, h=7), view(1, text="R43禁止绿色标识")):
            self.assertEqual(consensus([a, bad])[0], [])
        self.assertEqual(consensus([a, b, view(1, text="R43禁止绿色标识")])[0], [])

    def test_switch_stops_without_cross_scene_ocr(self):
        reader = Mock()
        api = DemoApi()
        api.main_loop = lambda: ((msg_at(t), []) for t in [0, .1, .2, 0, .1])
        with tempfile.TemporaryDirectory() as tmp:
            folder = run_approach(api, reader, Path(tmp))
            self.assertIn("换场", read_json(folder/"recording.json")["reason"])
            self.assertFalse((folder/"rules.json").exists())
            self.assertEqual(len(api.commands), 5)
            self.assertFalse(any(c.throttle for c in api.commands))
        reader.read.assert_not_called()

    @unittest.skipUnless(Path("C:/Windows/Fonts/msyh.ttc").exists(), "中文测试牌需要微软雅黑")
    def test_rendered_sign_to_real_ocr(self):
        api = DemoApi()
        with tempfile.TemporaryDirectory() as tmp:
            folder = run_approach(api, BoardReader(), Path(tmp))
            self.assert_complete(folder)
            self.assertEqual(api.car.gear, 3)
            self.assertGreater(api.car.x, 3.6)
            self.assertTrue(any(c.throttle > 0 for c in api.commands))

    def assert_complete(self, folder):
        rec = read_json(folder/"recording.json")
        self.assertTrue(rec["approach"]["completed"], rec)
        result = read_json(folder/"rules.json")
        self.assertEqual(result["status"], "consistent", result["reason"])
        self.assertEqual([r["rule_code"] for r in result["rules"]], ["R09", "R03"])
        self.assertEqual(result["rules"][0]["color"], "红色")
        self.assertEqual(result["rules"][1]["vehicle_type"], "三轮车")
        self.assertFalse(read_json(folder/"summary.json")["warnings"])
        self.assertTrue((folder/"rules.html").exists())


class DemoApi:
    """绘制与起点相似的投影几何，不使用实景图像或本轮猜测的编号。"""
    def __init__(self):
        self.car = Model()
        self.commands = []

    @staticmethod
    def get_scene_static_data():
        return metacar.SceneStaticData.model_validate(dict(roads=[], route=[], sub_scenes=[],
                                                           vla_extension=EXT), by_name=True)

    def set_vehicle_control(self, command, vla_extension=None):
        if vla_extension is not None:
            raise AssertionError("禁止上报答案")
        self.commands.append(command)
        self.car.advance(command)

    def main_loop(self):
        from PIL import Image, ImageDraw, ImageFont
        panel = Image.new("RGB", (600, 255), (215, 183, 5))
        draw = ImageDraw.Draw(panel)
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 42)
        for i, text in enumerate(("R09 不允许红色小轿车", "R03 禁止三轮车")):
            draw.text((300, 36 + 58*i), text, fill=(20, 20, 20), font=font, anchor="mm")
        panel = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
        for i in range(220):
            msg = self.car.message()
            img = FRAME.copy()
            box = sight_at(self.car.x).box
            assert box is not None
            x, y, w, h = box
            if i >= 5:
                img[y:y+h, x:x+w] = cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA)
                # 模拟每次成像的轻微亮度变化，另有测试专门处理完全相同的帧。
                img[y:y+h, x:x+w, 2] += i % 17
            yield msg, [metacar.CameraFrame(id=msg.sensor.ego_rgb_cams[0].id, frame=img)]


if __name__ == "__main__":
    unittest.main()
