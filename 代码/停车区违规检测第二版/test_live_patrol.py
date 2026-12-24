"""仅用内存流与 SDK 数据模型，绝不创建 SceneAPI 或连接平台。"""
import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import live_patrol

try:
    import metacar
except ImportError:
    metacar = None


def message(t=0., *, scene="parking", gear=1, speed=.3):
    cams = [dict(Id=str(i), Position=dict(x=0, y=0, z=1),
                 Angle=dict(orix=0, oriy=0, oriz=0), Fov=100,
                 IntrinsicMatrix=[1, 0, 2, 0, 1, 1, 0, 0, 1], ImageW=4, ImageH=2)
            for i in range(4)]
    car = dict(mainVehicleId=77, speed=speed, gear=gear, throttle=0, brake=0, steering=0,
               length=4.8, width=2.1, height=1.9, Signal_Light_LeftBlinker=False,
               Signal_Light_RightBlinker=False, Signal_Light_DoubleFlash=False,
               Signal_Light_BrakeLight=False, Signal_Light_FrontLight=False)
    msg = metacar.SimCarMsg(
        Trajectory=[], DataMainVehicle=car, ObstacleEntryList=[], TrafficLightStateLists=[],
        Sensor=dict(egoRGBCams=cams, v2xCams=[]),
        PoseGnss=dict(posX=1, posY=2, posZ=0, velX=0, velY=0, velZ=0, oriX=0, oriY=0, oriZ=0),
        SceneStatus=dict(SubSceneName=scene, UsedTime=t, TimeLimit=120, EndPoint=None))
    images = [metacar.CameraFrame(str(i), np.full((2, 4, 3), i, np.uint8)) for i in reversed(range(4))]
    return msg, images


class FakeAPI:
    def __init__(self, *messages):
        self.messages = messages
        self.sent = []
        self.closed = False
        self.regions = [metacar.RegionInfo(id="A", type=0, posX=1, posY=2, posZ=0,
                                           oriX=0, oriY=0, oriZ=0, length=8, width=3)]

    def get_scene_static_data(self):
        return SimpleNamespace(vla_extension=SimpleNamespace(regions=self.regions))

    def main_loop(self):
        try:
            yield from self.messages
        finally:
            self.closed = True

    def set_vehicle_control(self, command):
        self.sent.append(command)


class FakeEngine:
    def __init__(self, regions, device):
        self.regions, self.device = regions, device
        self.steps = []
        self.closed = False

    def step(self, sample, frames):
        self.steps.append((sample, frames))
        parked = sample["main_vehicle"]["gear"] == 3
        command = dict(gear=3 if parked else 1, throttle=0 if parked else .1, brake=0., steering=-.2)
        return dict(command=command, parked=parked, phase="park" if parked else "drive",
                    plan={"points": [[0, 0]]}, route={"remaining": 2}, accel_mps2=None,
                    target_mps=3., target_accel_mps2=.5)

    def close(self):
        self.closed = True


class EntryTests(unittest.TestCase):
    def test_echo_estimate_requires_unique_recent_command(self):
        history = [(0., .2), (3., .22), (3.06, .2298), (3.12, .22)]
        self.assertIsNone(live_patrol._steering_lag(history, 3.2, .2))
        self.assertIsNone(live_patrol._steering_lag(history, 3.2, .22))
        self.assertAlmostEqual(live_patrol._steering_lag(history, 3.2, .23), .14)

    def test_help_without_live(self):
        with patch("sys.argv", ["live_patrol.py"]), redirect_stdout(io.StringIO()) as out:
            live_patrol.main()
        self.assertIn("--live", out.getvalue())


@unittest.skipIf(metacar is None, "需项目 .venv 中的 metacar SDK")
class DriveTests(unittest.TestCase):
    def drive(self, api):
        log = io.StringIO()
        self.engine = None

        def create(regions, device):
            self.engine = FakeEngine(regions, device)
            return self.engine

        with redirect_stdout(io.StringIO()):
            live_patrol.run(api, create, log)
        self.rows = [json.loads(s) for s in log.getvalue().splitlines()]
        self.assertEqual(self.rows[-1]["event"], "stream_end")
        self.assertTrue(api.closed)
        self.assertEqual(len(api.sent), len(api.messages))
        if self.engine:
            self.assertTrue(self.engine.closed)

    def test_sdk_data_control_and_logs(self):
        api = FakeAPI(message())
        self.drive(api)
        sample, frames = self.engine.steps[0]
        self.assertEqual(self.engine.device, "cpu")
        self.assertEqual(self.engine.regions[0]["pos_x"], 1)
        self.assertEqual(self.engine.regions[0]["type"], 0)
        self.assertEqual(sample["main_vehicle"]["gear"], 1)
        self.assertNotIn("obstacles", sample)
        self.assertEqual(sample["sensor"]["ego_rgb_cams"][0]["image_height"], 2)
        self.assertEqual(frames["2"][0, 0, 0], 2)
        self.assertEqual(api.sent[0].gear, metacar.GearMode.DRIVE)
        self.assertEqual(api.sent[0].steering, -.2)
        self.assertNotIn("points", self.rows[0]["plan"])
        self.assertNotIn("images", self.rows[0])

    def test_missing_bad_frame_recovery_and_time_gap(self):
        missing = message(.1)
        missing[1].pop()
        bad = message(.2)
        bad[1][0].frame = None
        api = FakeAPI(message(), missing, bad, message(.3), message(.3), message(1.))
        self.drive(api)
        self.assertEqual([v.throttle for v in api.sent], [.1, 0, 0, .1, 0, 0])
        self.assertEqual(len(self.engine.steps), 2)
        self.assertGreater(api.sent[1].brake, 0)
        self.assertEqual(self.rows[1]["phase"], "missing_frame")
        self.assertEqual(self.rows[5]["phase"], "time_gap")

    def test_no_relaunch_after_scene_change(self):
        for transition in (message(.2, scene="other"), message(.05)):
            with self.subTest(change=transition[0].scene_status):
                api = FakeAPI(message(.1), transition, message(.3))
                self.drive(api)
                self.assertEqual([v.throttle for v in api.sent], [.1, 0, 0])
                self.assertEqual(api.sent[1].gear, transition[0].main_vehicle.gear)

    def test_duplicate_timestamp_does_not_cancel_async_work(self):
        broken = message(.3)
        broken[1].pop()
        api = FakeAPI(message(.1), message(.1), message(.2), message(.2), broken)
        with patch.object(FakeEngine, "invalidate", create=True) as invalidate:
            self.drive(api)
        invalidate.assert_called_once()
        self.assertEqual(len(self.engine.steps), 2)
        self.assertEqual(self.rows[1]["phase"], "waiting_timestamp")
        self.assertTrue(self.rows[3]["duplicate_time"])
        self.assertEqual(self.rows[4]["phase"], "missing_frame")

    def test_parked_still_observes_and_can_reposition(self):
        original = FakeEngine.step

        def approach(engine, sample, frames):
            result = original(engine, sample, frames)
            if sample["scene_status"]["used_time"] == .2:
                result.update(phase="shift_d", parked=False)
                result["command"].update(gear=1, brake=.02)
            return result

        api = FakeAPI(message(.1, gear=3, speed=0), message(.2, gear=3, speed=0), message(.3))
        with patch.object(FakeEngine, "step", approach):
            self.drive(api)
        self.assertEqual(len(self.engine.steps), 3)
        self.assertEqual([v.gear.value for v in api.sent], [3, 1, 1])
        self.assertEqual([v.throttle for v in api.sent], [0, 0, .1])

    def test_initial_parked_failure_keeps_gear(self):
        missing = message(gear=3, speed=0)
        missing[1].clear()
        api = FakeAPI(missing, message(.1, gear=3, speed=0), message(.2, gear=3, speed=0))
        with patch.object(FakeEngine, "step", side_effect=RuntimeError("sensor failure")):
            self.drive(api)
        self.assertTrue(all(v.gear == metacar.GearMode.PARKING and v.throttle == 0 for v in api.sent))
        self.assertEqual([r["phase"] for r in self.rows[:-1]], ["missing_frame", "fault", "fault"])

    def test_fault_latched_and_no_map(self):
        with patch.object(FakeEngine, "step", side_effect=RuntimeError("failure")) as step:
            api = FakeAPI(message(), message(.1))
            self.drive(api)
            step.assert_called_once()
            self.assertEqual(self.rows[0]["phase"], "fault")
            self.assertTrue(all(v.throttle == 0 and v.brake > 0 for v in api.sent))
        api = FakeAPI(message())
        api.regions.clear()
        self.drive(api)
        self.assertIsNone(self.engine)
        self.assertEqual(api.sent[0].throttle, 0)

    def test_reject_invalid_commands(self):
        for values in ({"brake": -1.}, {"steering": float("nan")}, {"brake": .3, "throttle": .1},
                       {"gear": 2}, {"gear": 3, "throttle": .1}):
            with self.assertRaises(ValueError):
                live_patrol._command(dict(gear=1, brake=0, throttle=0, steering=0) | values)
        with self.assertRaises(ValueError):
            live_patrol._command({})

    def test_frozen_front_while_moving_and_recovery(self):
        frozen, fresh = message(.6), message(.7)
        frozen[0].pose_gnss.pos_x = fresh[0].pose_gnss.pos_x = 2.
        fresh[1][-1].frame.fill(11)
        api = FakeAPI(message(), message(.3), message(.5), frozen, fresh)
        self.drive(api)
        self.assertEqual([v.throttle for v in api.sent], [.1, .1, .1, 0, .1])
        self.assertEqual(self.rows[3]["phase"], "stale_front")

    def test_nonfinite_state(self):
        api = FakeAPI(message(speed=float("nan")))
        self.drive(api)
        self.assertIsNone(self.rows[0]["speed_mps"])
        self.assertEqual(self.rows[0]["phase"], "invalid_state")
        self.assertIsNone(self.engine)

    def test_disconnect_during_send(self):
        api = FakeAPI(message())
        log = io.StringIO()
        engine = FakeEngine([], "cpu")
        with patch.object(api, "set_vehicle_control", side_effect=ConnectionError("断开")):
            with self.assertRaises(ConnectionError):
                live_patrol.run(api, lambda *args, **kwargs: engine, log)
        self.assertTrue(engine.closed and api.closed)
        self.assertIn("stream_error", log.getvalue())


if __name__ == "__main__":
    unittest.main()
