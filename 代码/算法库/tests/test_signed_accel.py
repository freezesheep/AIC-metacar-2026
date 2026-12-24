"""用离线 SDK 帧检查日志中的有向纵向加速度。"""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from . import test_library as fixtures
from aic_algo.core import runner


def _frame(t, vx, *, name="车辆直行", gear="DRIVE", yaw=0., x=0., vy=0.):
    msg = fixtures._message(name, t)
    msg.pose_gnss = SimpleNamespace(pos_x=x, pos_y=0., pos_z=0., ori_z=-yaw,
                                    vel_x=vx, vel_y=vy, vel_z=0.)
    msg.main_vehicle = SimpleNamespace(id=1, gear=gear, speed=vx, length=4.81, width=2.18)
    return msg


class SignedAccelerationTest(unittest.TestCase):
    def _run(self, *frames, interval=0.):
        static = fixtures._static(("车辆直行", "车辆停止"))
        sent = []
        api = SimpleNamespace(connect=lambda: None, get_scene_static_data=lambda: static,
                              main_loop=lambda: ((msg, ()) for msg in frames),
                              set_vehicle_control=sent.append)
        gears = SimpleNamespace(DRIVE="DRIVE", REVERSE="REVERSE", PARKING="PARKING", NEUTRAL="NEUTRAL")
        sdk = SimpleNamespace(GearMode=gears, SceneAPI=lambda: api, VehicleControl=SimpleNamespace)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"metacar": sdk}), \
                mock.patch.object(runner, "LOG_DIR", Path(directory)):
            self.assertEqual(runner.run_metacar(log_interval_s=interval), 0)
            lines = next(Path(directory).glob("*.log")).read_text("utf-8").splitlines()
        self.assertEqual(len(sent), len(frames))
        return [line for line in lines if "区间|a|" in line], lines[-1]

    def test_rollback_and_reversal_while_in_drive(self):
        # 14:21 场次坡后换挡的三帧 GNSS 纵速，按 30 Hz 回放。
        rows, summary = self._run(_frame(0., .075), _frame(1/30, -.214),
                                  _frame(2/30, .10), _frame(3/30, -.10))
        self.assertIn("速率变化 —", rows[0])
        self.assertIn("（首帧）", rows[0])
        self.assertIn("速率变化 -8.67", rows[1])
        self.assertIn("差分间隔 0.033333 s", rows[1])
        self.assertIn("速率变化 +9.42", rows[2])
        # 补一帧等速反向，速率相同仍有非零加速度。
        self.assertIn("速率变化 -6.00", rows[3])
        self.assertIn("全程 |a| 峰值 9.42", summary)

    def test_raw_speed_including_zero_precedes_gnss_fallback(self):
        first = _frame(0., .3)
        first.main_vehicle.speed = -.2
        stopped = _frame(.1, .4)
        stopped.main_vehicle.speed = 0.
        fallback = _frame(.2, -.15)
        del fallback.main_vehicle.speed
        self.assertEqual(runner._state(first).longitudinal_speed_mps, -.2)
        self.assertEqual(runner._state(stopped).speed_mps, .4)
        self.assertEqual(runner._state(stopped).longitudinal_speed_mps, 0.)
        self.assertEqual(runner._state(fallback).longitudinal_speed_mps, -.15)
        rows, summary = self._run(first, stopped, fallback)
        self.assertIn("速率变化 +2.00", rows[1])
        self.assertIn("速率变化 -1.50", rows[2])
        self.assertIn("全程 |a| 峰值 2.00", summary)

    def test_body_axis_is_independent_of_heading_and_gear(self):
        rows, summary = self._run(_frame(0., -1., gear="REVERSE", yaw=90., vy=.3),
                                  _frame(.1, -1.2, gear="REVERSE", yaw=90., vy=-.3),
                                  _frame(.2, -1.2, gear="DRIVE", yaw=91.))
        self.assertIn("纵向速度 -1.2000 m/s", rows[1])
        self.assertIn("速率变化 -2.00", rows[1])
        self.assertIn("速率变化 +0.00", rows[2])
        self.assertIn("全程 |a| 峰值 2.00", summary)

    def test_switch_restart_and_clock_reset_begin_new_intervals(self):
        rows, summary = self._run(_frame(1., 1.), _frame(1.1, 1.3, x=5.),
                                  _frame(1.2, 5., x=0.),  # 同名元素跳回起点
                                  _frame(1.3, -1., name="车辆停止"),
                                  _frame(0., 4., name="车辆停止"), interval=.5)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertIn("速率变化 —", row)
            self.assertIn("区间|a| 0.00", row)
        self.assertIn("重启 1 次", summary)
        self.assertIn("全程 |a| 峰值 3.00", summary)

    def test_invalid_frames_duplicate_timestamps_and_time_gaps(self):
        rows, summary = self._run(_frame(0., 1.), _frame(0., 6.),
                                  _frame(.1, 1.2), _frame(.2, math.nan), _frame(.3, -2.),
                                  _frame(math.nan, 0.), _frame(.4, 2.), _frame(.65, -5.),
                                  _frame(.75, -4.9))
        self.assertEqual(len(rows), 7)
        for i in (1, 3, 4, 5):
            self.assertIn("速率变化 —", rows[i])
            self.assertIn("（中断）", rows[i])
        self.assertIn("速率变化 +2.00", rows[2])
        self.assertIn("速率变化 +1.00", rows[-1])
        self.assertIn("全程 |a| 峰值 2.00", summary)

    def test_sparse_logging_still_tracks_every_simulation_frame(self):
        rows, summary = self._run(_frame(0., .1), _frame(.05, -.15), _frame(.20, -.30),
                                  interval=.2)
        self.assertEqual(len(rows), 2)
        self.assertIn("区间|a| 5.00", rows[1])
        self.assertIn("速率变化 -1.00", rows[1])
        self.assertIn("全程 |a| 峰值 5.00", summary)


if __name__ == "__main__":
    unittest.main()
