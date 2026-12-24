"""用合成的多视角目标验证排除法。车号、区域和分布均可变。"""
from copy import deepcopy
from unittest import TestCase

from detection.result import exclusion


def tracks():
    return [dict(mark=f"T{i}", center=[i*4., 0.], zone="禁停区" if i > 2 else "停车区",
                 status="violation" if i > 2 else "uncertain", footprint_source="silhouettes",
                 votes={}, stack_scores={}, report_id=code)
            for i, code in enumerate(["B-05", "B-01", None, None, None, None], 1)]


class ExclusionTest(TestCase):
    def setUp(self):
        self.stats = dict(bad_images=0, cameras={str(i): 25 for i in range(4)})

    def test_unordered_group_keeps_individuals_unassigned(self):
        cars = tracks()
        before = deepcopy(cars)
        proof = exclusion(cars[::-1], self.stats)
        self.assertEqual(proof["inferred_ids"], ["B-02", "B-03", "B-04", "B-06"])
        self.assertEqual(proof["direct_ids"], [])
        self.assertEqual(cars, before)

    def test_arbitrary_split_and_direct_violation(self):
        cars = tracks()
        cars[2].update(zone="停车区", status="normal", report_id="B-02")
        cars[3].update(report_id="B-03")
        proof = exclusion(cars, self.stats)
        self.assertEqual(proof["direct_ids"], ["B-03"])
        self.assertEqual(proof["inferred_ids"], ["B-04", "B-06"])
        cars[4].update(report_id="B-06")
        self.assertEqual(exclusion(cars, self.stats)["inferred_ids"], ["B-04"])
        cars[5].update(report_id="B-04")
        self.assertIsNone(exclusion(cars, self.stats))

    def test_insufficient_or_contradictory_evidence(self):
        cars = tracks()
        for group in (cars[:-1], cars+[cars[-1]], [dict(c, report_id=None) for c in cars]):
            self.assertIsNone(exclusion(group, self.stats))
        for changes in (dict(report_id="B-01"), dict(report_id="B-08"), dict(status="normal"),
                        dict(status="uncertain"), dict(footprint_source="prior"), dict(coarse=True),
                        dict(zone="待确认"), dict(center=[20.1, 0]), dict(votes={"B-01": 1}),
                        dict(stack_scores={"B-05": .95})):
            with self.subTest(changes=changes):
                self.assertIsNone(exclusion(cars[:-1]+[dict(cars[-1], **changes)], self.stats))
        self.assertIsNone(exclusion(cars, dict(self.stats, bad_images=1)))
        self.assertIsNone(exclusion(cars, dict(self.stats, cameras={"0": 1})))
