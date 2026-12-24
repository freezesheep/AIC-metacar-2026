"""使用真实 SDK 数据模型和本地假套接字，验证发送时机和保护条件。"""
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from metacar import GearMode, SceneAPI, VehicleControl

from .test_zone_capture import message
from .test_zone_verdict import records
from zone_data import ROOT, read_json
from zone_submit import Submission


EARLY = ROOT/"submissions/20261219_013015_002500"
SECOND = ROOT/"submissions/20261219_112647_499711"
THIRD = ROOT/"submissions/20261219_113713_448994"
FOURTH = ROOT/"submissions/20261219_120905_245033"
BLUE_SCENE = ROOT/"submissions/20261219_122528_733710"
RED_SCENE = ROOT/"submissions/20261219_122907_845764"
RED_SENT = ROOT/"submissions/20261219_123926_679156"
TRAFFIC_SCENE = ROOT/"submissions/20261219_141639_499731"
TRAFFIC_RERUN = ROOT/"submissions/20261219_144725_162847"
TRAFFIC_OVERLAP = ROOT/"submissions/20261219_155650_365467"
CAMERA_HANDOFF = ROOT/"submissions/20261219_163904_000134"
WAIT_SENT = ROOT/"submissions/20261219_165206_282831"
WAIT_SPLIT = ROOT/"submissions/20261219_165419_136811"
SILVER_OVERLAP = ROOT/"submissions/20261219_171528_126539"
TRIKE_OVERLAP = ROOT/"submissions/20261219_180932_577131"
SILVER_HANDOFF = ROOT/"submissions/20261219_183746_961307"
TRIKE_SYNC = ROOT/"submissions/20261219_185533_356834"
TRIKE_SPLIT = ROOT/"submissions/20261219_185750_071090"


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"round"
        self.folder.mkdir()
        self.entry, self.patrol = records()
        self.sender = Submission(self.folder, self.entry)
        self.car = message(11., gear=GearMode.PARKING.value)
        self.command = VehicleControl(gear=GearMode.PARKING)
        self.rec = SimpleNamespace(
            detail=dict(completed=True, failed=False), failed=False, park_echo=10., bad_images=False,
            scanned=Event(), check=Mock(), region_id="east",
            inventory=SimpleNamespace(results=Mock(return_value=self.patrol["vehicles"]),
                                      rules=self.patrol["rules"], regions=self.patrol["regions"]))
        self.rec.scanned.set()
        # 绕过会创建本地套接字的构造器，只运行 SDK 的控制包序列化。
        self.api = object.__new__(SceneAPI)
        self.socket = Mock()
        vars(self.api).update(_model_socket=self.socket, _move_to_start=0, _move_to_end=0)

    def send(self):
        self.sender.reply(self.api, self.car, self.command, self.rec)

    def packets(self):
        return [call.args[0].model_dump(mode="json", by_alias=True)["SimCarMsg"]
                for call in self.socket.send.call_args_list]

    def check_recording(self, source, sedans, trike, *, original_delivery="skipped",
                        unread_colors=(), clear_read=None):
        """原始记录只读。用同轮原图重建车辆，将驻车后的控制包交给模拟套接字。"""
        from .test_zone_field import replay

        entry = read_json(source/"rules.json")
        info = read_json(source/"survey/recording.json")
        self.assertEqual(read_json(source/"verdict.json")["delivery"], original_delivery)
        self.assertTrue(info["patrol"]["completed"])
        _, inventory = replay(source)
        self.assertEqual(inventory.frames+inventory.duplicates, 4*info["queued"])
        self.assertEqual(len(inventory.results()), 6)
        self.rec.inventory = inventory
        self.rec.detail = info["patrol"]
        self.rec.park_echo = info["park_echo_s"]
        self.rec.region_id = entry["region_id"]
        self.sender = Submission(self.folder.parent/source.name, entry)
        for dt in (.1, .2, .3):
            self.car = message(self.rec.park_echo+dt, name=entry["scene"], gear=GearMode.PARKING.value)
            self.send()
        packets = self.packets()
        self.assertEqual([bool(p["VLAExtension"]) for p in packets], [True, False, False])
        payload = packets[0]["VLAExtension"]
        self.assertEqual(payload["FunctionZoneResult"]["violations"],
                         [dict(ruleCode="R01", stickerIds=sedans), dict(ruleCode="R02", stickerIds=[trike])])
        cars = self.sender.result["vehicles"]
        self.assertCountEqual([c["color"] for c in cars if not c["sticker_id"]], unread_colors)
        known = [c["sticker_id"] for c in cars if c["sticker_id"]]
        self.assertEqual(len(known), len(set(known)))
        self.assertTrue(set(known) <= {f"C-{i:02d}" for i in range(1, 7)})
        self.assertEqual([c["sticker_id"] for c in cars if c["vehicle_type"] == "三轮车"], [trike])
        for car in cars:
            self.assertEqual(car["status"], "confirmed")
            if car["sticker_id"] is None:
                self.assertEqual(car["number_source"], "not_required")
                self.assertEqual(car["violations"], [])
            elif car["number_source"] == "cross_view":
                self.assertEqual(car["number_votes"], 1)
                other, = [r for r in car["observations"] if r["file"] == car["cross_view_file"]]
                self.assertEqual(other["raw_text"], car["sticker_id"])
                self.assertIsNone(other["sticker_id"])
            elif car["number_source"] == "clear_read":
                self.assertEqual(car["number_votes"], 1)
                self.assertGreaterEqual(car["number_scores"][car["sticker_id"]], .95)
            elif car["number_source"] == "confidence":
                scores = car["number_scores"]
                self.assertEqual(scores[car["sticker_id"]], max(scores.values()))
            else:
                self.assertEqual(car["number_source"], "ocr")
                self.assertGreaterEqual(car["number_votes"], 2)
        if clear_read:
            self.assertIn(clear_read, [c["sticker_id"] for c in cars if c["number_source"] == "clear_read"])
        return {c["sticker_id"]: c for c in cars if c["sticker_id"]}

    @unittest.skipUnless((WAIT_SENT/"verdict.json").is_file(), "需要场景三本次已发送轮次的原图")
    def test_waiting_keeps_sent_answer_with_two_compliant_cars_unnumbered(self):
        self.check_recording(WAIT_SENT, ["C-01", "C-02", "C-05"], "C-04",
                             original_delivery="sent", unread_colors=("红色", "棕色"))
        self.assertEqual(self.packets()[0]["VLAExtension"], read_json(WAIT_SENT/"payload.json"))

    @unittest.skipUnless((WAIT_SPLIT/"verdict.json").is_file(), "需要场景三让行时重复检测的原图")
    def test_waiting_and_moving_camera_fragments_attach_to_their_own_cars(self):
        cars = self.check_recording(WAIT_SPLIT, ["C-02", "C-03", "C-06"], "C-05",
                                    unread_colors=("红色", "棕色"))
        brown, = [c for c in self.sender.result["vehicles"] if c["color"] == "棕色"]
        for car, reason in ((cars["C-02"], "连续车身框"), (brown, "多视角交会")):
            matched = [r for r in car["observations"] if r.get("projected_match") == reason]
            self.assertGreater(len(matched), 2)
            self.assertTrue(all(r["number_only"] and not r["sticker_id"] for r in matched))
        self.assertGreaterEqual(cars["C-03"]["number_votes"], 3)
        self.assertTrue(all(c["number_source"] == "ocr" for c in cars.values()))

    @unittest.skipUnless((TRAFFIC_SCENE/"verdict.json").is_file(), "需要本机场景三完整巡检原图")
    def test_traffic_scene_recovers_six_parked_cars(self):
        cars = self.check_recording(TRAFFIC_SCENE, ["C-01", "C-03", "C-05"], "C-04",
                                    clear_read="C-02")
        self.assertEqual(cars["C-06"]["color"], "棕色")
        self.assertEqual(cars["C-02"]["color"], "红色")
        for code in ("C-03", "C-05"):
            self.assertEqual(len(cars[code]["merged_tracks"]), 2)
        self.assertTrue(any(r.get("late_match") for r in cars["C-05"]["observations"]))
        self.assertTrue(any(r["reason"] == "连续运动" for r in self.rec.inventory.moving_excluded))
        self.assertTrue(self.rec.inventory.parking_excluded)

    @unittest.skipUnless((TRAFFIC_OVERLAP/"verdict.json").is_file(), "需要场景三银车与水马重叠的原图")
    def test_synchronized_tricycle_and_silver_behind_barrier(self):
        cars = self.check_recording(TRAFFIC_OVERLAP, ["C-01", "C-02", "C-06"], "C-03",
                                    unread_colors=("红色",))
        self.assertEqual(cars["C-04"]["color"], "棕色")
        self.assertNotIn("C-05", cars)
        self.assertEqual(cars["C-04"]["number_source"], "ocr")
        self.assertTrue(all(cars[k]["number_source"] == "ocr" for k in ("C-01", "C-02", "C-03", "C-06")))
        self.assertEqual(len(cars["C-03"]["merged_tracks"]), 2)
        silver = {r["file"] for r in self.rec.inventory.moving_excluded}
        self.assertTrue({f"frames/{i:05}_03.png" for i in (176, 177, 179, 181, 183)} <= silver)

    @unittest.skipUnless((CAMERA_HANDOFF/"verdict.json").is_file(), "需要场景三两辆轿车拆轨的原图")
    def test_brown_and_blue_camera_handoffs_keep_four_violators(self):
        cars = self.check_recording(CAMERA_HANDOFF, ["C-02", "C-03", "C-06"], "C-05",
                                    clear_read="C-04")
        self.assertEqual(cars["C-01"]["color"], "棕色")
        self.assertEqual(cars["C-04"]["color"], "红色")
        self.assertEqual(cars["C-06"]["color"], "蓝色")
        self.assertTrue(all(c["number_source"] == "ocr" for c in cars.values() if c["violations"]))
        brown = {o["file"] for o in cars["C-01"]["observations"]}
        self.assertTrue({"frames/00466_02.png", "frames/00466_03.png"} <= brown)
        blue = {o["file"] for o in cars["C-06"]["observations"]}
        self.assertTrue({"frames/00290_01.png", "frames/00291_00.png", "frames/00292_00.png"} <= blue)

    @unittest.skipUnless((TRAFFIC_RERUN/"verdict.json").is_file(), "需要场景三第二轮完整巡检原图")
    def test_far_and_near_brown_car_are_one_with_two_independent_numbers(self):
        cars = self.check_recording(TRAFFIC_RERUN, ["C-01", "C-03", "C-05"], "C-06")
        brown = cars["C-02"]
        self.assertEqual(brown["color"], "棕色")
        self.assertEqual(brown["number_source"], "ocr")
        self.assertCountEqual(brown["merged_tracks"], [2, 29])
        votes = [r for r in brown["observations"] if r.get("sticker_id") == "C-02"]
        self.assertCountEqual([r["file"] for r in votes], ["frames/00358_00.png", "frames/00428_03.png"])
        self.assertEqual(len({r["sha256"] for r in votes}), 2)
        self.assertEqual(brown["number_votes"], 2)
        self.assertEqual(cars["C-04"]["color"], "红色")

    @unittest.skipUnless((BLUE_SCENE/"verdict.json").is_file(), "需要本机场景一实跑原图")
    def test_blue_scene_keeps_original_submission(self):
        cars = self.check_recording(BLUE_SCENE, ["C-02", "C-03", "C-04", "C-05"], "C-06",
                                    original_delivery="sent", clear_read="C-04")
        self.assertEqual(cars["C-01"]["color"], "红色")
        self.assertEqual(cars["C-04"]["color"], "蓝色")
        self.assertEqual([o["file"] for o in cars["C-04"]["observations"] if o["sticker_id"]],
                         ["frames/00228_03.png"])

    @unittest.skipUnless((RED_SENT/"verdict.json").is_file(), "需要场景二成功发送那轮的原图")
    def test_red_scene_keeps_original_submission(self):
        cars = self.check_recording(RED_SENT, ["C-05"], "C-03", original_delivery="sent")
        self.assertEqual(cars["C-05"]["color"], "红色")
        self.assertTrue(all(car["number_source"] == "ocr" for car in cars.values()))

    @unittest.skipUnless((RED_SCENE/"verdict.json").is_file(), "需要本机场景二实跑原图")
    def test_red_scene_distant_tricycle_fragment_does_not_block_submission(self):
        cars = self.check_recording(RED_SCENE, ["C-04"], "C-06", clear_read="C-02")
        self.assertEqual(cars["C-04"]["color"], "红色")
        self.assertEqual(cars["C-02"]["color"], "蓝色")
        self.assertEqual([o["file"] for o in cars["C-02"]["observations"] if o["sticker_id"]],
                         ["frames/00157_00.png"])
        # 远景车身分裂前后仍属于同一辆三轮车。
        frames = {o["file"] for o in cars["C-06"]["observations"]}
        self.assertTrue({"frames/00006_00.png", "frames/00008_00.png", "frames/00009_00.png"} <= frames)
        merged, = [o for o in cars["C-06"]["observations"] if o["file"] == "frames/00008_00.png"]
        self.assertEqual(merged["vehicle_type"], "三轮车")
        self.assertEqual(merged["box"][1]+merged["box"][3], 265)  # 原图轮胎下沿

    @unittest.skipUnless((FOURTH/"verdict.json").is_file(), "需要本机第四次上报模式原图")
    def test_six_unique_ids_with_misreads_and_yellow_canopy(self):
        cars = self.check_recording(FOURTH, ["C-01", "C-02", "C-04", "C-05"], "C-06")
        self.assertEqual(cars["C-03"]["color"], "红色")
        self.assertEqual(cars["C-06"]["vehicle_type"], "三轮车")
        self.assertEqual(cars["C-05"]["number_counts"]["C-06"], 1)
        self.assertNotIn("C-08", cars["C-06"]["number_counts"])
        self.assertTrue(any("C-08" in o.get("out_of_range", []) for o in cars["C-06"]["observations"]))
        self.assertEqual(cars["C-02"]["number_source"], "ocr")
        frames = [o["file"] for o in cars["C-02"]["observations"] if o["sticker_id"]]
        for name in ("00172_00", "00173_00"):
            self.assertIn(f"frames/{name}.png", frames)

    @unittest.skipUnless((THIRD/"verdict.json").is_file(), "需要本机第三次上报模式原图")
    def test_all_cameras_locate_before_edge_number_and_keep_receding_tricycle(self):
        cars = self.check_recording(THIRD, ["C-01", "C-03", "C-04", "C-06"], "C-05")
        self.assertEqual(cars["C-02"]["color"], "红色")
        trike = cars["C-05"]["observations"]
        for name in ("00052_01", "00053_01"):
            row, = [o for o in trike if o["file"] == f"frames/{name}.png"]
            self.assertEqual(row["vehicle_type"], "三轮车")
        partial, = [o for o in trike if o["file"] == "frames/00331_03.png"]
        self.assertEqual(partial["position_prior"], "三轮车")
        self.assertIsNone(partial["vehicle_type"])
        self.assertTrue(any(o["file"] == "frames/00335_03.png" for o in trike))
        blue = {o["file"]: o for o in cars["C-06"]["observations"]}
        for name in ("00185_00", "00187_00", "00234_03"):
            row = blue[f"frames/{name}.png"]
            self.assertTrue(row["number_only"])
            self.assertEqual(row["sticker_id"], "C-06")
        self.assertIsNone(blue["frames/00236_03.png"]["sticker_id"])

    @unittest.skipUnless((SECOND/"verdict.json").is_file(), "需要本机第二次上报模式原图")
    def test_nested_canopy_does_not_block_submission(self):
        cars = self.check_recording(SECOND, ["C-01", "C-02", "C-03", "C-06"], "C-05")
        self.assertEqual(cars["C-04"]["color"], "红色")
        self.assertEqual(cars["C-05"]["vehicle_type"], "三轮车")
        self.assertEqual([o["vehicle_type"] for o in cars["C-05"]["observations"]
                          if o["file"] == "frames/00056_01.png"], ["三轮车"])

    @unittest.skipUnless((EARLY/"verdict.json").is_file(), "需要本机首次上报模式原图")
    def test_edge_number_recovered_from_separate_cameras(self):
        cars = self.check_recording(EARLY, ["C-01", "C-02", "C-05", "C-06"], "C-04")
        self.assertEqual(cars["C-03"]["color"], "红色")
        frames = [o["file"] for o in cars["C-01"]["observations"] if o["sticker_id"]]
        self.assertIn("frames/00162_00.png", frames)
        self.assertIn("frames/00211_03.png", frames)

    @unittest.skipUnless((SILVER_OVERLAP/"verdict.json").is_file(), "需要场景三银车遮挡的原图")
    def test_passing_silver_and_brown_car_conflicts_keep_four_violators(self):
        cars = self.check_recording(SILVER_OVERLAP, ["C-01", "C-04", "C-05"], "C-03",
                                    unread_colors=("红色",))
        brown = cars["C-02"]
        self.assertEqual((brown["vehicle_type"], brown["color"]), ("小轿车", "棕色"))
        self.assertCountEqual(brown["merged_tracks"], [2, 37])
        self.assertTrue(any(o.get("projected_match") == "多视角交会与同步多机位"
                            for o in brown["observations"]))
        dropped = {r["file"] for r in self.rec.inventory.moving_excluded if r["track_id"] == 14}
        self.assertTrue({"frames/00112_02.png", "frames/00114_00.png"} <= dropped)
        self.assertEqual({c["sticker_id"]: c["number_votes"] for c in cars.values() if c["violations"]},
                         {"C-01": 7, "C-03": 12, "C-04": 8, "C-05": 6})

    @unittest.skipUnless((TRIKE_OVERLAP/"verdict.json").is_file(), "需要场景三银车经过三轮车的原图")
    def test_tricycle_with_silver_overlap_keeps_one_number_and_both_distant_passes(self):
        cars = self.check_recording(TRIKE_OVERLAP, ["C-04", "C-05", "C-06"], "C-03",
                                    unread_colors=("红色", "棕色"))
        trike = cars["C-03"]
        self.assertCountEqual(trike["merged_tracks"], [1, 20])
        self.assertEqual(trike["number_votes"], 12)
        far = {o["file"] for o in trike["observations"] if o.get("distant_match")}
        self.assertTrue({"frames/00238_03.png", "frames/00481_03.png"} <= far)
        inv = self.rec.inventory
        mixed, = [o for o in inv.moving_excluded if o["file"] == "frames/00159_01.png"]
        self.assertEqual(mixed["silver_file"], "frames/00159_03.png")
        self.assertFalse(any(o["file"] == mixed["file"] for o in trike["observations"]))
        # 假如另一机位缺失，仍可用三轮车自身的两段证据复核，不能把轿车一起归入。
        for omitted in (set(), {"frames/00238_03.png", "frames/00246_03.png"}):
            tracks = [[o for o in rows if o["file"] not in omitted] for rows in inv.tracks]
            with patch("zone_inventory._silver_overlaps", return_value={}), patch.object(inv, "tracks", tracks):
                again = inv.results()
            self.assertEqual(len(again), 6)
            recovered, = [c for c in again if c["vehicle_type"] == "三轮车"]
            self.assertCountEqual(recovered["merged_tracks"], [1, 20])
            self.assertFalse(any(o["file"] == mixed["file"] for o in recovered["observations"]))

    @unittest.skipUnless((SILVER_HANDOFF/"verdict.json").is_file(), "需要场景三银车断轨原图")
    def test_silver_handoff_does_not_create_another_blue_car(self):
        self.check_recording(SILVER_HANDOFF, ["C-01", "C-03", "C-04"], "C-02",
                             unread_colors=("红色", "棕色"))
        rows = [r for r in self.rec.inventory.moving_excluded if r["track_id"] == 16]
        anchors = {r["file"] for r in rows if r["reason"] == "同图重合"}
        matched = {r["file"]: r["silver_file"] for r in rows if r["reason"] == "银车断轨衔接"}
        self.assertEqual(len(anchors), 4)
        self.assertEqual(len(matched), 6)
        self.assertLessEqual(set(matched.values()), anchors)
        self.assertIn("frames/00122_00.png", matched)
        self.assertNotIn(16, {c["track_id"] for c in self.sender.result["vehicles"]})

    @unittest.skipUnless((TRIKE_SYNC/"verdict.json").is_file(), "需要场景三三轮车短间隔原图")
    def test_scene_three_close_synchronized_times_need_other_views(self):
        self.check_recording(TRIKE_SYNC, ["C-02", "C-03", "C-05"], "C-04",
                             original_delivery="sent", unread_colors=("红色",))
        inv = self.rec.inventory

        def keep(rows):
            return [r for r in rows if int(Path(r["file"]).stem.split("_")[0]) % 8 != 2]

        # 仅剩两次间隔 0.1 秒的同步画面。必须由其他独立视角确认同一车位。
        with patch.object(inv, "tracks", [keep(rows) for rows in inv.tracks]), \
                patch.object(inv, "supplements", {i: keep(rows) for i, rows in inv.supplements.items()}), \
                patch.object(inv, "pending_numbers", keep(inv.pending_numbers)):
            result = inv.results()
            self.assertEqual(len(result), 6)
            trike, = [c for c in result if c["vehicle_type"] == "三轮车"]
            self.assertEqual(trike["sticker_id"], "C-04")
            self.assertCountEqual(trike["merged_tracks"], [1, 17])

    @unittest.skipUnless((TRIKE_SPLIT/"verdict.json").is_file(), "需要场景二三轮车分段原图")
    def test_scene_two_joins_numbered_and_receding_tricycle(self):
        from zone_verdict import judge_recording

        cars = self.check_recording(TRIKE_SPLIT, ["C-01"], "C-02")
        trike = cars["C-02"]
        self.assertCountEqual(trike["merged_tracks"], [1, 7, 8])
        self.assertEqual(trike["number_votes"], 13)
        matches = {r["file"]: r.get("projected_match") for r in trike["observations"]}
        self.assertEqual(matches["frames/00218_02.png"], "三轮车同号近景")
        self.assertEqual(matches["frames/00268_03.png"], "三轮车连续车框")
        original = judge_recording(TRIKE_SPLIT, self.folder/"rechecked")
        self.assertTrue(original["ready"], original["issues"])
        self.assertEqual(original["rules"], self.sender.result["rules"])
        self.assertEqual(len(original["vehicles"]), 6)

    def test_multiple_tracks_of_one_violator_send_one_label_one_time(self):
        from .test_zone_roster import update

        # 分散的轨迹不靠位置合并。用两个不同编号核对去重后仍保留整份名单。
        self.patrol["vehicles"][:] = [dict(self.patrol["vehicles"][0], track_id=i, xy=[4.*i, 3.])
                                      for i in range(1, 9)]
        for item in self.patrol["vehicles"]:
            code = "C-01" if item["track_id"] % 2 else "C-02"
            update(item, code, code)
        for _ in range(3):
            self.send()
        first, second, third = self.packets()
        self.assertEqual(first["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01", "C-02"]}])
        self.assertIsNone(second["VLAExtension"])
        self.assertIsNone(third["VLAExtension"])

    def test_partial_packet_keeps_all_tracks_and_lists_each_number_once(self):
        from .test_zone_roster import update

        b, missing = self.patrol["vehicles"][1:3]
        for car in (b, missing):
            car.update(vehicle_type="小轿车", color="蓝色")
        update(b, "C-01", "C-01")
        update(missing, None, None)
        self.send()
        self.send()
        sent, idle = self.packets()
        self.assertEqual(sent["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01"]}])
        self.assertIsNone(idle["VLAExtension"])
        result = self.sender.result
        self.assertTrue(result["ready"])
        self.assertEqual(len(result["vehicles"]), 6)
        self.assertEqual([r.get("duplicate_id") for r in result["vehicles"][:2]], ["C-01", "C-01"])
        self.assertEqual(result["vehicles"][2]["number_source"], "unread")
        self.assertEqual(result["vehicles"][2]["violations"], ["R07"])
        self.assertTrue(any("跟踪 3" in msg and "R07" in msg for msg in result["warnings"]))

    def test_tracking_notices_do_not_cancel_packet(self):
        from zone_inventory import DRIFT_ISSUE, SHORT_TRACK_ISSUE, number_issue

        a, b = self.patrol["vehicles"][:2]
        del self.patrol["vehicles"][2:]
        a.update(status="review", issues=[DRIFT_ISSUE, SHORT_TRACK_ISSUE])
        b.update(status="review", sticker_id=None)
        for row in b["observations"]:
            row["sticker_id"] = None
        b["issues"] = [number_issue(b), DRIFT_ISSUE]
        self.send()
        self.send()
        sent, idle = self.packets()
        self.assertEqual(sent["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01"]}])
        self.assertIsNone(idle["VLAExtension"])
        self.assertEqual(self.sender.result["vehicles"][0]["tracking_warnings"], a["issues"])

    def test_identified_violators_at_the_same_position_send_once(self):
        a, b = self.patrol["vehicles"][:2]
        b.update(vehicle_type="小轿车", color="蓝色", xy=a["xy"])
        del self.patrol["vehicles"][2:]
        self.send()
        self.send()
        sent, idle = self.packets()
        self.assertEqual(sent["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01", "C-02"]}])
        self.assertIsNone(idle["VLAExtension"])

    def test_missing_compliant_cars_still_send_once_after_parking(self):
        del self.patrol["vehicles"][1:]
        self.send()
        self.send()
        sent, idle = self.packets()
        self.assertEqual(sent["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01"]}])
        self.assertIsNone(idle["VLAExtension"])

    def test_send_only_identified_violators_with_unread_compliant_cars(self):
        from .test_zone_roster import update

        for car in self.patrol["vehicles"][1:]:
            update(car, None, None)
        self.send()
        self.send()
        sent, idle = self.packets()
        self.assertIsNone(idle["VLAExtension"])
        self.assertEqual(sent["VLAExtension"]["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R07", "stickerIds": ["C-01"]}])
        self.assertTrue(all(car["sticker_id"] is None for car in self.sender.result["vehicles"][1:]))
        self.sender = Submission(self.folder, self.entry)
        update(self.patrol["vehicles"][0], None, None)
        self.send()
        self.assertEqual(self.sender.delivery, "skipped")
        self.assertIsNone(self.packets()[-1]["VLAExtension"])

    def test_packet_once_after_last_scan(self):
        self.rec.scanned.clear()
        self.send()
        self.rec.inventory.results.assert_not_called()
        self.rec.scanned.set()
        self.send()
        self.send()
        before, answer, after = self.packets()
        self.assertIsNone(before["VLAExtension"])
        self.assertIsNone(after["VLAExtension"])
        self.assertEqual(answer["VLAExtension"]["FunctionZoneResult"],
                         {"violations": [{"ruleCode": "R07", "stickerIds": ["C-01"]}]})
        self.sender.publish(self.patrol)
        self.assertEqual(read_json(self.folder/"payload.json"), answer["VLAExtension"])
        self.assertEqual(read_json(self.folder/"verdict.json")["delivery"], "sent")

    def test_block_incomplete_or_failed_survey(self):
        for change in [dict(failed=True), dict(bad_images=True), dict(park_echo=None),
                       dict(detail=dict(completed=False)), dict(detail=dict(completed=True, failed=True))]:
            with self.subTest(change=change):
                self.sender = Submission(self.folder, self.entry)
                self.sender.reply(self.api, self.car, self.command, SimpleNamespace(**(vars(self.rec)|change)))
                self.send()
                self.assertEqual(self.sender.delivery, "skipped")
        self.assertTrue(all(p["VLAExtension"] is None for p in self.packets()))

    def test_lost_park_speed_scene_and_deadline(self):
        for msg in [message(11.), message(11., gear=3, speed=-.15), message(11., gear=3, speed=float("nan")),
                    message(11., gear=3, name="新场景"), message(120., gear=3), message(9., gear=3)]:
            with self.subTest(status=msg.scene_status):
                self.sender = Submission(self.folder, self.entry)
                self.sender.reply(self.api, msg, self.command, self.rec)
                self.send()
                self.assertEqual(self.sender.delivery, "skipped")
        self.assertTrue(all(p["VLAExtension"] is None for p in self.packets()))

    def test_stop_during_ocr_stays_cancelled(self):
        self.rec.scanned.clear()
        stop = self.folder/"STOP"
        stop.touch()
        self.send()
        stop.unlink()
        self.rec.scanned.set()
        self.send()
        self.assertEqual(self.sender.delivery, "skipped")
        self.assertTrue(all(p["VLAExtension"] is None for p in self.packets()))

    def test_late_save_error(self):
        self.rec.check.side_effect = lambda: setattr(self.rec, "failed", True)
        self.send()
        self.assertEqual(self.sender.delivery, "skipped")
        self.assertIsNone(self.packets()[0]["VLAExtension"])

    def test_uncertain_socket_never_retries(self):
        self.socket.send.side_effect = ConnectionError("模拟断线")
        with self.assertRaises(ConnectionError):
            self.send()
        self.socket.send.side_effect = None
        self.send()
        self.sender.publish(self.patrol)
        self.assertEqual(read_json(self.folder/"verdict.json")["delivery"], "unknown")
        self.assertEqual([bool(p["VLAExtension"]) for p in self.packets()], [True, False])
