"""离线编号关联、冲突和独立票数验证。示例编号与实采结果无关。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from capture import record
from detect import detect
from detection.identification import associate
from detection.votes import resolve, check_duplicates
from main import main
from replay import build_report, read_json, read_samples
from test_capture import FakeApi, images, message


def obs(time, text, score=.94):
    return dict(time_s=time, reads=[dict(text=text, score=score)])


# 这些合成用例专门覆盖不同字母和近似编号。正式任务的六个编号另有实测范围用例。
@patch("config.STICKER_IDS", {"Q-07", "K-28", "K-26", "R-28", "C-09", "Q-80", "V-19"})
class IdentificationTest(unittest.TestCase):
    def test_text_ray_and_ambiguous_neighbours(self):
        view = dict(origin=[0, 0, 1.8], ray=[1, 0, -.1], source="door")
        car = dict(center=[10, .2])
        self.assertEqual(associate(view, [car]), 0)
        self.assertIsNone(associate(view, [car, dict(center=[10, -.25])]))
        self.assertIsNone(associate(view, [dict(center=[-10, 0])]))
        self.assertIsNone(associate(dict(view, source="roof"), [car]))

    def test_time_and_mirror(self):
        first = obs(1, "Q-07")
        first["reads"].extend([dict(text="70-O", score=.99, mirrored=True),
                               dict(text="Q-07", score=.91)])
        item = resolve([first, obs(1, "Q-07"), obs(2, "Q07"), obs(3, "0-07")], [])
        self.assertEqual(item["votes"], {"Q-07": 1})
        self.assertIsNone(item["sticker"])
        self.assertEqual(item["candidate"], "Q-07")
        self.assertEqual(resolve([first, obs(2, "Q-07")], [])["sticker"], "Q-07")

    def test_similar_numbers_and_blurred_letters(self):
        photos = [obs(10, "K-28"), obs(12, "K-26")]
        self.assertIsNone(resolve(photos, [])["sticker"])
        self.assertEqual(resolve(photos+[obs(15, "K-26")], [])["sticker"], "K-26")
        self.assertIsNone(resolve(photos+[obs(15, "K-26"), obs(18, "K-28")], [])["sticker"])
        photos = [obs(10, "K-28"), obs(11, "R-28")]
        result = resolve(photos, [obs(0, "K-28", .98)])
        self.assertEqual(result["sticker"], "K-28")
        self.assertEqual(result["votes"], {"K-28": 1, "R-28": 1})
        self.assertIsNone(resolve(photos, [obs(0, "K-28"), obs(0, "R-28")])["sticker"])

    def test_parts_alone_never_invent_a_number(self):
        photos = [obs(1, "C-"), obs(2, "C-0"), obs(3, "-09"), obs(4, "1-09")]
        combined = [obs(0, "C-09", .85)]
        self.assertIsNone(resolve(photos, combined)["candidate"])
        for view in photos[2:]:
            view["reads"].append(dict(text="-09", score=.97, variant="尾部"))
        self.assertIsNone(resolve(photos, [])["candidate"])
        result = resolve(photos, combined)
        self.assertEqual(result["suffix_votes"], {"-09": 2})
        self.assertEqual(result["candidate"], "C-09")
        self.assertFalse(result["votes"])
        self.assertIsNone(result["sticker"])
        self.assertIsNone(resolve(photos[1:], combined)["candidate"])

    def test_suffix_crop_never_casts_full_vote(self):
        photos = [obs(t, "Q-80") for t in range(3)]
        for item in photos:
            item["reads"][0]["variant"] = "尾部"
        result = resolve(photos, [])
        self.assertFalse(result["votes"])
        self.assertFalse(result["suffix_votes"])

    def test_same_code_two_cars(self):
        cars = [resolve([obs(2, "V-19"), obs(3, "V-19")], []) for _ in range(2)]
        check_duplicates(cars)
        self.assertTrue(all(c["conflict"] and not c["sticker"] for c in cars))
        self.assertFalse(resolve([], [])["candidate"])


class OfflineEntryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        stream = [message(t) for t in (0., .2, .5, 1., 1.5)]
        frames = images(stream[0])
        api = FakeApi((msg, frames) for msg in stream)
        self.folder, = record(api, output=Path(temp.name), duration=1, interval=.5)

    def test_offline_rebuild_and_missing_photo(self):
        f = self.folder
        with (f/"plan.json").open("w") as output:
            output.write("invalid prior plan")
        with patch("metacar.SceneAPI", side_effect=AssertionError), patch("webbrowser.open") as browser:
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["detect", "--input", str(f), "--no-open"]), 0)
            browser.assert_not_called()
        self.assertEqual((f/"plan.json").read_text(), "invalid prior plan")
        (f/"plan.json").unlink()
        result = read_json(f/"detect.json")
        self.assertEqual(result["stats"]["images"], 12)
        self.assertEqual(result["stats"]["unique_images"], 4)
        self.assertEqual(result["markers"], [])
        self.assertTrue(result["map_warnings"])
        self.assertNotIn("/*DATA*/", (f/"detect.html").read_text(encoding="utf8"))
        ElementTree.parse(f/"detect.svg")
        self.assertFalse(any("detect 输入" in s for s in build_report(f)["warnings"]))
        photo = next((f/"frames").glob("*.png"))
        photo.write_bytes(b"broken")
        self.assertTrue(any("detect 输入" in s for s in build_report(f)["warnings"]))
        self.assertEqual(detect(f)["stats"]["bad_images"], 1)

    def test_no_valid_picture(self):
        for frame in (self.folder/"frames").glob("*.png"):
            frame.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "没有通过校验"):
            detect(self.folder)
        with self.assertRaises(ValueError):
            list(read_samples(self.folder, verify=False, on_image=lambda *args: None))

