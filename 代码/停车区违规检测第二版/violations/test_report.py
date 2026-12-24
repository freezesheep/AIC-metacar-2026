"""真实 SDK 消息模型，发送对象为本地 Mock。任何测试均不创建 SceneAPI。"""
from copy import deepcopy
from itertools import permutations
import json
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from .report import build_report, DEFAULT_IDS, Submission, _match

try:
    from metacar import GearMode, VehicleControl
except ImportError:
    VehicleControl = None


def car(i, code=None, votes=None, violation=True):
    return dict(mark=f"T{i}", center=[i*5., 3.], violation=violation, report_id=code,
                votes=votes or {})


class ReportTest(unittest.TestCase):
    def test_count_and_strict_exclusion(self):
        cars = [car(1, "B-01"), car(2, "B-02", violation=False), car(3), car(4, "B-04"),
                car(5), car(6, "B-06", violation=False)]
        snapshot = deepcopy(cars)
        result = build_report(cars)
        self.assertTrue(result["ready"])
        self.assertEqual(result["direct_ids"], ["B-01", "B-04"])
        self.assertEqual(result["inferred_ids"], ["B-03", "B-05"])
        self.assertEqual(result["guessed_ids"], [])
        self.assertEqual(result["pending_marks"], ["T3", "T5"])
        self.assertTrue(result["assignments"][2]["mapping_uncertain"])
        self.assertEqual(result["violation_count"], len(result["ids"]))
        self.assertEqual(cars, snapshot)
        cars[1]["violation"] = None
        self.assertFalse(build_report(cars)["inferred_ids"])

    def test_unique_remainder_independent_of_parking_boundary(self):
        cars = [car(i, c, violation=False if i % 2 else None)
                for i, c in enumerate(DEFAULT_IDS[:-1], 1)]
        for state in (True, False, None):
            missing = car(6, votes={"B-02": .2}, violation=state)
            result = build_report(cars+[missing])
            last = result["assignments"][-1]
            self.assertEqual((last["source"], last["code"]), ("exclusion", "B-06"))
            self.assertIsNone(last["report_id"])
            self.assertIs(last["violation"], state)
            self.assertEqual(result["ids"], ["B-06"] if state else [])
            self.assertEqual(result["inferred_ids"], result["ids"])
            self.assertFalse(result["guessed_ids"])
        for change in ({"conflict": True}, {"report_id": "B-02"}, {"report_id": "B-99"}):
            altered = [dict(cars[0], **change), *cars[1:], car(6)]
            self.assertFalse(build_report(altered)["inferred_ids"])
        self.assertFalse(build_report(cars[:-1]+[car(6)])["inferred_ids"])

    def test_global_vote_optimum_and_reserved_normal(self):
        cars = [car(1, votes={"B-04": .8, "B-02": .75}),
                car(2, votes={"B-04": .79, "B-06": .1}),
                car(3, votes={"B-03": .6, "B-01": .4}),
                car(4, votes={"B-03": .91}, violation=False),
                car(5, "B-06", violation=False)]
        result = build_report(cars)
        self.assertEqual(result["ids"], ["B-01", "B-02", "B-04"])
        self.assertEqual(result, build_report(reversed(cars)))
        self.assertFalse(result["guessed_ids"])
        self.assertEqual(result["assignments"][0]["source"], "matched")

    def test_direct_priority_illegal_reads_and_equal_optima(self):
        cars = [car(1, "B-05"), car(2, votes={"B-05": 10000., "B-04": .9, "B-03": .9}),
                car(3, "B-09", {"B-01": float("nan"), "B-02": -1, "B-08": 99})]
        result = build_report(cars)
        self.assertEqual(result["direct_ids"], ["B-05"])
        self.assertEqual(len(result["guessed_ids"]), 2)
        self.assertEqual(result["assignments"][2]["votes"], {})
        self.assertEqual(len(set(result["ids"])), 3)
        self.assertTrue(set(result["ids"]).issubset(DEFAULT_IDS))
        json.dumps(result, allow_nan=False)

    def test_duplicate_claims_never_duplicate_answer(self):
        result = build_report([car(1, "B-02", {"B-02": 3}),
                               car(2, "B-02", {"B-02": 1, "B-04": .4})])
        self.assertEqual(result["ids"], ["B-02", "B-04"])
        self.assertEqual(result["duplicate_ids"], ["B-02"])
        self.assertEqual(result["pending_marks"], ["T1", "T2"])
        self.assertFalse(result["direct_ids"])
        self.assertTrue(all(r["conflict"] for r in result["assignments"]))

    def test_custom_number_space_and_extra_nonviolators(self):
        pool = ["A-01", "A-02", "A-03"]
        cars = [car(1, "A-01"), car(2), car(3, "A-03", violation=False), car(4, violation=None)]
        result = build_report(cars, pool=pool)
        self.assertEqual(result["ids"], ["A-01", "A-02"])
        self.assertEqual(result["guessed_ids"], ["A-02"])
        self.assertFalse(build_report([car(i) for i in range(4)], pool=pool)["ready"])
        with self.assertRaises(ValueError):
            build_report(cars, pool=["B-02", "B-02"])

    def test_empty_and_invalid_evidence(self):
        self.assertFalse(build_report([])["ready"])
        self.assertTrue(build_report([], allow_empty=True)["empty_confirmed"])
        self.assertFalse(build_report([car(1, violation=None)], allow_empty=True)["ready"])
        self.assertFalse(build_report([car(1, "B-01", violation=None)], identified=True)["ready"])
        self.assertFalse(build_report([], identified=True)["ready"])
        self.assertTrue(build_report([car(2, violation=False)], allow_empty=True)["ready"])
        for bad in ([car(1), car(1)], [dict(car(1), center=[float("inf"), 2])],
                    [dict(car(1), violation="False")], [dict(mark="bad")]):
            self.assertFalse(build_report(bad, allow_empty=True)["ready"])

    def test_small_assignment_matches_exhaustive_oracle(self):
        rng = Random(701)
        for n in range(1, 6):
            for m in range(n, 7):
                for _ in range(4):
                    weights = [[rng.randint(0, 8) for _ in range(m)] for _ in range(n)]
                    for blocked in (None, (rng.randrange(n), rng.randrange(m))):
                        answers = [sum(weights[i][j] for i, j in enumerate(p))
                                   for p in permutations(range(m), n)
                                   if blocked not in enumerate(p)]
                        total, cols = _match(weights, blocked)
                        self.assertEqual(total, max(answers, default=None))
                        self.assertEqual(len(cols), len(set(cols)))
                        self.assertNotIn(blocked, enumerate(cols))


@unittest.skipIf(VehicleControl is None, "请在带 metacar 的项目解释器复核")
class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.sender = Submission()
        self.api = Mock()
        self.msg = SimpleNamespace(
            scene_status=SimpleNamespace(sub_scene_name="sub-vla_IllegalParkingDetection_03-1",
                                         time_limit=120., used_time=82.),
            main_vehicle=SimpleNamespace(id=5, speed=-.01, gear=GearMode.PARKING))
        self.cmd = VehicleControl(gear=GearMode.PARKING, brake=.02)
        self.report = build_report([car(1, "B-03"), car(2, "B-01")])

    def send(self, parked=True):
        return self.sender.send(self.api, self.msg, self.cmd, self.report, parked=parked)

    def test_valid_pair_once_snapshot(self):
        self.assertFalse(self.send(False))
        self.msg.main_vehicle.gear = GearMode.DRIVE
        self.assertFalse(self.send())
        self.msg.main_vehicle.gear = GearMode.PARKING
        self.assertTrue(self.send())
        self.report["ids"].clear()
        self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_called_once()
        args, kwargs = self.api.set_vehicle_control.call_args
        self.assertEqual(args, (self.cmd,))
        self.assertEqual(kwargs["vla_extension"].model_dump(
            mode="json", by_alias=True, exclude_none=True),
            {"ParkingResult": {"violatingStickerIds": ["B-01", "B-03"]}})
        self.assertEqual(self.sender.record["state"], "sent")
        self.assertEqual(self.sender.record["report"]["ids"], ["B-01", "B-03"])
        json.dumps(self.sender.record, allow_nan=False)

    def test_timeout_unrelated_scene_rollback_and_stale_car(self):
        for name, value in (("time_limit", None), ("time_limit", 0), ("used_time", float("nan")),
                            ("time_limit", float("inf")), ("used_time", 120.), ("used_time", 81.),
                            ("sub_scene_name", "sub-vla_TextNavigation"),
                            ("sub_scene_name", "sub-vla_IllegalParkingDetection_04-1")):
            self.sender = Submission()
            self.assertFalse(self.send(False))
            original = self.msg.scene_status
            self.msg.scene_status = deepcopy(original)
            setattr(self.msg.scene_status, name, value)
            self.assertFalse(self.send())
            self.msg.scene_status = original
        self.sender = Submission()
        self.assertFalse(self.send(False))
        self.msg.main_vehicle.id = 6
        self.assertFalse(self.send())
        self.msg.main_vehicle.id = 5
        self.assertFalse(self.send())
        del self.msg.scene_status.time_limit
        self.sender = Submission()
        self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_not_called()

    def test_unsafe_command_or_result(self):
        for speed in (.11, -.09, float("nan")):
            self.msg.main_vehicle.speed = speed
            self.assertFalse(self.send())
        self.msg.main_vehicle.speed = 0.
        self.cmd = VehicleControl(gear=GearMode.DRIVE)
        self.assertFalse(self.send())
        self.cmd = VehicleControl(gear=GearMode.PARKING)
        for ids in (["B-01", "B-01"], [], ["B-00", "B-01"], ["B-01", "B-02"], None):
            self.report["ids"] = ids
            self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_not_called()

    def test_no_retry_after_transport_exception(self):
        self.api.set_vehicle_control.side_effect = TimeoutError("reply unknown")
        self.assertTrue(self.send())
        self.assertTrue(self.sender.attempted)
        self.assertEqual(self.sender.record["state"], "delivery_unknown")
        self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_called_once()

    def test_verified_empty_is_explicit_sdk_result(self):
        self.report = build_report([])
        self.assertFalse(self.send())
        self.report = build_report([], allow_empty=True)
        self.assertTrue(self.send())
        self.assertEqual(self.sender.record["payload"],
                         {"ParkingResult": {"violatingStickerIds": []}})


if __name__ == "__main__":
    unittest.main()
