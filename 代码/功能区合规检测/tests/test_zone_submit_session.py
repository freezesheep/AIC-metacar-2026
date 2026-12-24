"""同一模拟连接内读牌、巡检、驻车和回传。所有原图和报告都在临时目录。"""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import metacar

import zone_patrol
import zone_run
from .test_zone_approach import AREA
from .test_zone_patrol import Session, SyncWriter
from zone_board import BoardReader
from zone_data import read_json
from zone_inventory import Inventory


class SubmitSession(Session):
    """截获完整的 SDK 回包，沿用模拟车辆执行其中的控制指令。"""
    def __init__(self):
        super().__init__()
        self.current = None
        self.frames_seen = 0
        self.replies = []

    def main_loop(self):
        for msg, images in super().main_loop():
            self.current = msg
            self.frames_seen += 1
            yield msg, images
            if self.count != self.frames_seen:
                raise AssertionError("每个输入帧必须回复一次控制")
            self.current = None

    def set_vehicle_control(self, command, vla_extension=None):
        if self.current is None or self.count >= self.frames_seen:
            raise AssertionError("收到脱离当前帧或重复的控制")
        msg = self.current
        self.replies.append((msg.scene_status.used_time, msg.main_vehicle, command, vla_extension))
        super().set_vehicle_control(command)


def vehicle(track, code, kind, color, pair):
    """编号与外观为合成值，证据使用本轮模拟采样的时间、原图路径和哈希。"""
    x = 3 if track == 1 else 33
    attrs = dict(sticker_id=code, vehicle_type=kind, color=color, sticker_color=None,
                 xy=[-4. if track % 2 else 4., 2.+5*((track-1)//2)])
    rows = [dict(**attrs, file=img["file"], sha256=img["sha256"], camera_id=img["id"],
                 time_s=t, box=[x, 10, 27, 18], number_box=[x+2, 15, 22, 7], distance_m=7.,
                 ray=[1., 0.], tags=[], raw_text=code, score=.99, char_min=.98) for t, img in pair]
    return dict(**attrs, track_id=track, number_votes=2, status="confirmed", issues=[],
                region_id=AREA["id"], observations=rows)


@unittest.skipUnless(Path("C:/Windows/Fonts/msyh.ttc").exists(), "合成中文牌需要微软雅黑")
class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = BoardReader()

    def exercise(self, *, with_cars, submit=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        api = SubmitSession()
        samples, cars, parked = [], [], []

        def scan(inventory, sample, images):
            inventory.frames += len(images)
            now, front = sample["scene_status"]["used_time"], images[0][0]
            if sample["patrol"]["completed"]:
                parked.append(now)
                if with_cars:
                    # 最后一组驻车图才读出完整编号。提前截取巡检结果会丢失本轮车号。
                    previous = next((t, img) for t, img in reversed(samples)
                                    if now-t >= .25 and img["sha256"] != front["sha256"])
                    pair = [previous, (now, front)]
                    cars.extend([vehicle(1, "C-01", "小轿车", "红色", pair),
                                 vehicle(2, "C-02", "三轮车", "蓝色", pair)])
                    cars.extend(vehicle(i, f"C-{i:02d}", "小轿车", "蓝色", pair) for i in range(3, 7))
            samples.append((now, front))

        with (patch.object(zone_run, ThreadPoolExecutor.__name__, SyncWriter),
              patch.object(zone_patrol, ThreadPoolExecutor.__name__, SyncWriter),
              patch.object(Inventory, "scan", scan),
              patch.object(Inventory, "results", lambda _: list(cars))):
            kwargs = {"submit": True} if submit else {}
            folder = zone_patrol.run_patrol(api, self.reader, Path(tmp.name), **kwargs)

        self.assertTrue(read_json(folder/"rules.json")["approach_completed"])
        self.assertTrue(read_json(folder/"patrol.json")["completed"])
        self.assertEqual(len(parked), 1)
        self.assertEqual(parked[0], read_json(folder/"survey/recording.json")["park_echo_s"])
        self.assertEqual(api.frames_seen, api.count)
        sdk = read_json(folder/"obstacles.json")
        self.assertTrue(sdk["final"])
        self.assertEqual(sdk["frames"], api.frames_seen)
        self.assertEqual(sdk["empty_frames"], api.frames_seen)
        self.assertEqual(set(sdk["stages"]), {"approach", "reading", "patrol"})
        self.assertTrue((folder/"obstacles.html").is_file())
        self.assertEqual(api.sim.gear, metacar.GearMode.PARKING.value)
        return folder, api.replies, parked[0]

    def test_one_answer_includes_last_scan_and_holds_parking(self):
        folder, replies, parked = self.exercise(with_cars=True)
        self.assertEqual(read_json(folder/"verdict.json")["delivery"], "sent")
        index, = [i for i, reply in enumerate(replies) if reply[-1] is not None]
        t, car, _, extension = replies[index]
        self.assertGreater(t, parked)
        self.assertEqual(car.gear, metacar.GearMode.PARKING)
        self.assertLessEqual(abs(car.speed), .1)
        self.assertIsInstance(extension, metacar.VLAExtensionOutput)
        violations = extension.function_zone_result.violations
        self.assertCountEqual([(v.rule_code, v.sticker_ids) for v in violations],
                              [("R09", ["C-01"]), ("R03", ["C-02"])])
        self.assertGreater(len(replies)-index, 10)
        for _, _, cmd, _ in replies[index:]:
            self.assertEqual(cmd.gear, metacar.GearMode.PARKING)
            self.assertEqual((cmd.throttle, cmd.steering), (0., 0.))

    def test_no_vehicle_evidence_skips_delivery(self):
        folder, replies, _ = self.exercise(with_cars=False)
        self.assertEqual(read_json(folder/"verdict.json")["delivery"], "skipped")
        self.assertTrue(all(reply[-1] is None for reply in replies))

    def test_patrol_default_keeps_confirmed_results_local(self):
        folder, replies, _ = self.exercise(with_cars=True, submit=False)
        self.assertEqual(read_json(folder/"patrol.json")["stats"]["confirmed"], 6)
        self.assertTrue(all(reply[-1] is None for reply in replies))


if __name__ == "__main__":
    unittest.main()
