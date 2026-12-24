"""用带地平线、蓝色地面和两种车体的合成画面验证视觉候选，不依赖实采文件。"""
import json
import unittest

import cv2
import numpy as np

from zone_vehicles import detect_vehicles


def scene():
    frame = np.full((480, 640, 3), (210, 182, 127), np.uint8)
    frame[236:242] = (165, 92, 30)
    frame[242:] = (222, 169, 118)
    frame[315:358, 100:520] = (228, 140, 88)
    frame[400:] = (142, 148, 159)
    return frame


def sedan(frame, paint=(205, 48, 9), code="C-16"):
    frame[249:276, 240:359] = (44, 36, 35)
    frame[270:310, 212:425] = paint
    frame[298:321, 240:263] = (40, 37, 39)
    frame[298:321, 375:398] = (40, 37, 39)
    frame[233:247, 278:327] = (8, 180, 222)
    cv2.putText(frame, code, (281, 244), cv2.FONT_HERSHEY_SIMPLEX, .43, (10, 10, 10), 1)
    cv2.putText(frame, code, (283, 295), cv2.FONT_HERSHEY_SIMPLEX, .5, (249, 251, 251), 1)


class VehicleTests(unittest.TestCase):
    def test_shaded_water_requires_known_contact_and_clear_ground(self):
        frame = scene()
        frame[242:251, 280:330] = (73, 18, 3)
        frame[251:260, 278:332] = (92, 47, 30)
        frame[262:272, 301:326] = (72, 25, 90)
        frame[272:274, 301:326] = (75, 40, 79)
        original = detect_vehicles(frame)
        self.assertEqual(original[0]["box"], (278, 242, 54, 32))
        self.assertEqual(detect_vehicles(frame, [(364, 274)]), original)
        self.assertEqual(detect_vehicles(frame, [(312, 274)])[0]["box"], (278, 242, 54, 18))
        # 相同色块下方出现轮胎，应保留整车。
        frame[273:280, 305:315] = (30, 30, 30)
        self.assertEqual(detect_vehicles(frame, [(312, 274)]), detect_vehicles(frame))

    def test_bad_image_and_empty_zone(self):
        image = scene()
        image[110:211, 180:413] = (3, 161, 221)
        image[185:326, 461:466] = (55, 53, 55)
        for frame in (None, np.zeros((0, 1, 3), np.uint8), image.astype(float), image[:, :, 0], image):
            self.assertEqual(detect_vehicles(frame), [])

    def test_roof_is_not_color_sticker(self):
        frame = scene()
        sedan(frame)
        (car,) = detect_vehicles(frame)
        self.assertEqual(car["vehicle_type"], "小轿车")
        self.assertEqual(car["color"], "蓝色")
        self.assertIsNone(car["sticker_color"])
        self.assertFalse(car["coarse"])
        self.assertFalse(car["clipped"])
        left, top, width, height = car["box"]
        self.assertEqual((left, width, top+height), (212, 213, 321))
        self.assertEqual(car["tag_kinds"], ["roof", "door"])
        self.assertEqual(car["tags"][0], (278, 233, 49, 14))
        x, y, w, h = car["tags"][1]
        self.assertLessEqual(y, 285)
        self.assertTrue(x <= 285 < 318 <= x+w)
        self.assertGreaterEqual(y+h, 295)
        json.dumps(car, allow_nan=False)
        fast, = detect_vehicles(frame, positions_only=True)
        self.assertEqual(fast, {key: car[key] for key in ("box", "vehicle_type", "coarse", "score")})

    def test_distinct_sticker_and_body(self):
        frame = scene()
        sedan(frame, paint=(17, 24, 180))
        frame[278:291, 345:358] = (4, 201, 19)
        (car,) = detect_vehicles(frame)
        self.assertEqual((car["color"], car["sticker_color"]), ("红色", "绿色"))
        frame[278:291, 264:277] = (201, 46, 7)
        self.assertIsNone(detect_vehicles(frame)[0]["sticker_color"])

    def test_separate_tricycle_and_sedan(self):
        frame = scene()
        sedan(frame)
        frame[243:258, 127:181] = (5, 179, 201)
        frame[258:272, 128:180] = (33, 32, 33)
        frame[272:293, 130:178] = (20, 121, 7)
        frame[293:302, 150:158] = (34, 30, 35)
        cars = detect_vehicles(frame)
        self.assertCountEqual([c["vehicle_type"] for c in cars], ["三轮车", "小轿车"])
        frame[243:258, 127:181] = (33, 32, 33)
        self.assertNotIn("三轮车", [c["vehicle_type"] for c in detect_vehicles(frame)])

    def test_sticker_on_neutral_body(self):
        frame = scene()
        sedan(frame, paint=(65, 65, 65))
        frame[277:292, 343:358] = (201, 46, 7)
        (car,) = detect_vehicles(frame)
        self.assertIsNone(car["color"])
        self.assertEqual(car["sticker_color"], "蓝色")

    def test_sign_touching_yellow_canopy_and_rear_number(self):
        frame = scene()
        frame[232:243, 278:315] = (5, 176, 225)
        cv2.putText(frame, "L-17", (280, 240), cv2.FONT_HERSHEY_SIMPLEX, .35, (12, 12, 12), 1)
        frame[243:265, 237:351] = (5, 186, 227)
        frame[265:280, 237:351] = (35, 31, 29)
        frame[280:297, 237:351] = (17, 130, 10)
        frame[297:306, 256:267] = (30, 31, 33)
        frame[297:306, 324:335] = (30, 31, 33)
        frame[306:314, 224:357] = (180, 61, 3)
        frame[249:265, 250:301] = (35, 43, 50)
        cv2.putText(frame, "L-17", (253, 261), cv2.FONT_HERSHEY_SIMPLEX, .46, (236, 237, 244), 1)
        (car,) = detect_vehicles(frame)
        self.assertEqual(car["vehicle_type"], "三轮车")
        self.assertIsNone(car["sticker_color"])
        self.assertEqual(car["tag_kinds"], ["roof", "door"])
        self.assertEqual(car["tags"][0], (278, 232, 37, 11))
        left, top, width, height = car["tags"][1]
        self.assertTrue(left < 256 < 277 < left+width and top < 254 < 261 < top+height)

    def test_red_at_front_angle_and_shadow_on_blue_ground(self):
        frame = scene()
        frame[250:270, 258:337] = (35, 31, 29)
        frame[270:310, 251:338] = (100, 35, 190)
        frame[310:330, 245:342] = (184, 63, 1)
        (car,) = detect_vehicles(frame)
        self.assertEqual(car["vehicle_type"], "小轿车")
        self.assertEqual(car["color"], "红色")
        self.assertLessEqual(abs(car["box"][1] + car["box"][3] - 310), 1)

    def test_tiny_vehicle_only_guides_close_up(self):
        frame = scene()
        frame[243:247, 306:320] = (31, 33, 38)
        frame[247:252, 301:325] = (220, 33, 7)
        (car,) = detect_vehicles(frame)
        self.assertTrue(car["coarse"])
        self.assertFalse(car["clipped"])
        self.assertIsNone(car["vehicle_type"])
        self.assertEqual(car["tags"], [])

    def test_clipped_car_with_complete_tag(self):
        frame = scene()
        sedan(frame)
        frame[:, :400] = frame[:, 240:].copy()
        frame[:, 400:] = scene()[:, 400:]
        (car,) = detect_vehicles(frame)
        self.assertTrue(car["clipped"] and car["coarse"])
        self.assertIsNone(car["vehicle_type"])
        self.assertEqual(car["tags"][0], (38, 233, 49, 14))

    def test_close_door_ignores_handle_highlight(self):
        frame = scene()
        sedan(frame)
        before = detect_vehicles(frame)[0]["tags"]
        frame[290:293, 264:270] = 255
        self.assertEqual(detect_vehicles(frame)[0]["tags"], before)

    def test_slanted_letters_on_clipped_side_form_one_line(self):
        frame = scene()
        frame[260:278, :131] = (33, 31, 35)
        frame[278:296, :131] = (185, 60, 11)
        frame[288:296, 90:105] = (32, 29, 30)
        # 倾斜且横向拉伸的三个字符，行末还有一个孤立的反光点。
        for x, y, w, h in [(4, 286, 16, 8), (32, 282, 12, 7), (45, 280, 11, 7)]:
            cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (245, 245, 245), 1)
        frame[285, 64:67] = 255
        (car,) = detect_vehicles(frame)
        self.assertTrue(car["clipped"])
        self.assertEqual(car["tags"], [(3, 279, 54, 16)])

    def test_shadowed_tricycle_on_blue_ground(self):
        frame = scene()
        frame[242:249, 300:336] = (5, 186, 227)
        frame[249:254, 300:336] = (10, 33, 6)
        frame[254:259, 300:336] = (175, 55, 5)
        frame[259:264, 300:336] = (33, 31, 35)
        (car,) = detect_vehicles(frame)
        self.assertEqual(car["vehicle_type"], "三轮车")
        self.assertIsNone(car["color"])

    def test_overlapping_fragments_require_canopy_to_merge(self):
        frame = scene()
        frame[242:249, 300:332] = (5, 186, 227)
        frame[249:260, 300:318] = (10, 85, 6)
        frame[260:263, 300:318] = (33, 31, 35)
        frame[243:255, 336:341] = (5, 186, 227)
        frame[253:261, 322:341] = (10, 85, 6)
        frame[261:265, 322:341] = (33, 31, 35)
        (car,) = detect_vehicles(frame)
        self.assertEqual(car["box"], (300, 242, 41, 23))
        self.assertEqual(car["vehicle_type"], "三轮车")
        frame[242:249, 300:332] = (185, 60, 11)
        self.assertEqual(len(detect_vehicles(frame)), 2)

    @staticmethod
    def split_tricycle(left=308, top=252):
        frame = scene()
        # 中间的空隙把黄篷和底盘分成上下两个连通域，轮胎仍在下框。
        frame[242:247, 300:317] = (5, 186, 227)
        frame[247:257, 300:306] = (10, 85, 6)
        frame[top:260, left+14:left+23] = (10, 85, 6)
        frame[260:265, left:left+23] = (33, 31, 35)
        return frame

    def test_split_tricycle_uses_bottom_of_chassis(self):
        for mirrored in (False, True):
            frame = self.split_tricycle()
            if mirrored:
                frame = cv2.flip(frame, 1)
            car, = detect_vehicles(frame)
            self.assertEqual(car["box"], (309 if mirrored else 300, 242, 31, 23))
            self.assertEqual(car["vehicle_type"], "三轮车")
            self.assertFalse(car["coarse"])

    def test_distinct_bodies_and_small_overlap_are_not_joined(self):
        independent = self.split_tricycle(top=250)
        weak_overlap = self.split_tricycle(left=312)
        no_canopy = self.split_tricycle()
        no_canopy[242:247, 300:317] = (185, 60, 11)
        for frame in (independent, weak_overlap, no_canopy):
            self.assertEqual(len(detect_vehicles(frame)), 2)
        self.assertTrue(all(not c["coarse"] for c in detect_vehicles(independent)))


if __name__ == "__main__":
    unittest.main()
