import unittest

from controller import Car, MergeController, Settings
from demo import CAR_LENGTH, CAR_WIDTH, example_map, simulate
from planning import build_plan, touches_border


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.roads, self.start, self.end = example_map()
        self.plan = build_plan(self.roads, (), (), self.start, self.end, CAR_LENGTH, CAR_WIDTH)

    def test_merge_changes_lanes_and_reaches_scenario_endpoint(self):
        self.assertEqual(self.plan.path.points[0], self.start)
        self.assertEqual(self.plan.path.points[-1], self.end)
        self.assertNotEqual(self.plan.start_lane, self.plan.end_lane)
        self.assertTrue(self.plan.left)
        self.assertGreater(self.plan.merge_end_m, self.plan.merge_start_m)

    def test_solid_approach_border_rejects_crossing(self):
        side = self.roads[0].lanes[0].left_border
        side.type = self.roads[0].lanes[0].right_border.type
        with self.assertRaisesRegex(ValueError, "避开实线"):
            build_plan(self.roads, (self.start, self.end), (), self.start,
                       self.end, CAR_LENGTH, CAR_WIDTH)

    def test_short_trajectory_cannot_complete_missing_route(self):
        side = self.roads[0].lanes[0].left_border
        side.type = self.roads[0].lanes[0].right_border.type
        with self.assertRaisesRegex(ValueError, "覆盖终点"):
            build_plan(self.roads, (), (self.start, (16.0, 2.0)), self.start,
                       self.end, CAR_LENGTH, CAR_WIDTH)

    def test_borders_check_front_corners(self):
        border = (((2.0, 1.0), (3.0, 1.0)),)
        self.assertTrue(touches_border(0.0, 0.0, 0.0, CAR_LENGTH, CAR_WIDTH, border))
        self.assertFalse(touches_border(-0.6, 0.0, 0.0, CAR_LENGTH, CAR_WIDTH, border))

    def test_aligns_with_main_lane_before_narrowing_even_if_goal_is_offset(self):
        goal = (self.end[0], self.end[1] - 0.48)
        plan = build_plan(self.roads, (), (), self.start, goal, CAR_LENGTH, CAR_WIDTH)
        self.assertEqual(plan.goal, goal)
        self.assertAlmostEqual(plan.path.points[-1][1], self.end[1])
        x, y, yaw = plan.path.point_at(plan.merge_end_m + 0.3)
        self.assertLess(x + CAR_LENGTH / 2, 24.0)
        self.assertAlmostEqual(y, self.end[1])
        self.assertAlmostEqual(yaw, 0.0)

    def test_gear_feedback_prevents_starting_under_brake(self):
        controller = MergeController(self.plan, Settings())
        car = Car(*self.start, 0.0, 0.0, CAR_LENGTH, CAR_WIDTH, drive_confirmed=False)
        command = controller.update(car, (), 0.0, 0.05)
        self.assertEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.05)

    def test_no_finish_when_parallel_to_goal_in_another_lane(self):
        controller = MergeController(self.plan, Settings())
        car = Car(self.end[0], self.end[1] - 3.5, 0.0, 1.0, CAR_LENGTH, CAR_WIDTH)
        controller.update(car, (), 15.0, 0.05)
        self.assertFalse(controller.finished)

    def test_closed_loop_yields_and_resumes_without_line_contact(self):
        result = simulate(self.plan, Settings(), (*self.start, 0.0), temporarily_blocked=True)
        self.assertTrue(result.yielded)
        self.assertIsNotNone(result.finish_s)
        self.assertTrue(result.ended_stationary)
        self.assertFalse(result.touched or result.collision)
        self.assertLessEqual(result.peak_accel, 5.0)


if __name__ == "__main__":
    unittest.main()
