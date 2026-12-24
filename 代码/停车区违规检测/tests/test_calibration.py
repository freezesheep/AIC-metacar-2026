"""标定复核页只写到临时目录，不触碰训练端采集。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from calibration import build_calibration


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "frames").mkdir()
        self.png = self.folder / "frames/test.png"
        self.png.write_bytes(cv2.imencode(".png", np.zeros((480, 640, 3), np.uint8))[1].tobytes())
        self.region = dict(id="abc</script>", type=0, pos_x=10, pos_y=0, ori_z=90, length=6, width=2)
        self.meta = {"vla_extension": {"regions": [self.region]}}
        self.cam = dict(id="0", position=dict(x=0, y=0, z=2), orientation=dict(ori_z=0),
                        intrinsic_matrix=[180, 0, 320, 0, 135, 240, 0, 0, 1],
                        image_width=640, image_height=480)
        self.sample = dict(pose_gnss=dict(pos_x=0, pos_y=0, ori_z=0),
                           sensor=dict(ego_rgb_cams=[self.cam]), scene_status=dict(used_time=0.5),
                           images=[dict(id="0", width=640, height=480, file="frames/test.png")])

    def test_nominal_pixel_and_preservation(self):
        raw = self.png.read_bytes()
        left = dict(self.cam, id="2", orientation=dict(ori_z=270))
        self.sample["sensor"]["ego_rgb_cams"].append(left)
        self.sample["images"].append(dict(self.sample["images"][0], id="2"))
        second = dict(self.sample, scene_status=dict(used_time=0.8), images=self.sample["images"][1:])
        info = build_calibration(self.folder, self.meta, [self.sample, second])
        self.assertEqual(info, dict(page="calibration.html", frames=2, images=3, cameras=["0", "2"]))
        html = (self.folder / info["page"]).read_text(encoding="utf8")
        self.assertNotIn("abc</script>", html)
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(data["regions"][0]["points"][0], [9, 3])
        rows = data["rows"][0]["images"]
        for i, point in enumerate(([10, -1, 1], [1, 10, 1])):
            p = np.array(rows[i]["sdk"]) @ point
            np.testing.assert_allclose(p[:2]/p[2], [338, 267])
            q = np.array(rows[i]["prior"]) @ point
            self.assertFalse(np.allclose(q, p))
        self.assertEqual(self.png.read_bytes(), raw)

    def test_invalid_images_and_calibration_skip(self):
        self.assertEqual(build_calibration(self.folder, self.meta, []), {})
        for filename in (None, "frames/unknown.png", "../test.png"):
            self.sample["images"][0]["file"] = filename
            self.assertEqual(build_calibration(self.folder, self.meta, [self.sample]), {})
        self.sample["images"][0]["file"] = "frames/test.png"
        self.cam["intrinsic_matrix"] = []
        self.assertEqual(build_calibration(self.folder, self.meta, [self.sample]), {})
        self.assertFalse((self.folder / "calibration.html").exists())


if __name__ == "__main__":
    unittest.main()
