"""CPU-only synthetic tests, without images or third-party execution."""

import math
import random
import unittest

import numpy as np
import torch

torch.set_num_threads(2)

from ballplus.ensemble import fuse, fuse_rows
from ballplus.ensemble_heatmaps import resample
from ballplus.metrics import average_precision, intervals, pooled, score_clip
from bench.ball_report import json_safe, predictions


class MetricTests(unittest.TestCase):
    def test_ap_hand_cases(self):
        cases = [([], [], 0, 0.), ([.9, .8], [1, 1], 2, 1.),
                 ([.9, .8, .7], [1, 0, 1], 2, (1 + 2/3)/2),
                 ([.7, .9, .8], [1, 0, 1], 3, (.5 + 2/3)/3),
                 ([.9, .8], [0, 0], 1, 0.),
                 ([.9, .8], [1, 0], 2, .5)]
        for scores, ys, denominator, expected in cases:
            with self.subTest(scores=scores, ys=ys):
                self.assertAlmostEqual(average_precision(scores, ys, denominator), expected)

    def test_ap_reference_rank_integration_and_ties(self):
        rng = np.random.default_rng(42)
        for n in (1, 5, 100):
            scores = rng.choice([.3, .5, .9], size=n)
            ys = rng.integers(0, 2, size=n)
            denominator = int(ys.sum()) + 3
            tp, r2p = 0, {}
            for i, ind in enumerate(np.argsort(-scores), 1):
                tp += ys[ind]
                recall, precision = tp/denominator, tp/i
                r2p[recall] = max(r2p.get(recall, 0), precision)
            previous, expected = 0., 0.
            for recall, precision in r2p.items():
                expected += (recall-previous)*precision
                previous = recall
            self.assertAlmostEqual(average_precision(scores, ys, denominator), expected)

    def test_protocol_fp1_rmse_strict_threshold(self):
        truth = {0: (True, (0, 0)), 1: (True, (0, 0)), 2: (True, (0, 0)),
                 3: (False, None), 4: (False, None)}
        stats = score_clip(truth, {0: (0, 0, .9), 1: (4, 0, .8), 3: (0, 0, .7)})
        row = pooled([stats])
        self.assertEqual([row[k] for k in ("tp", "fp1", "fp2", "fn", "tn")], [1, 1, 1, 1, 1])
        self.assertAlmostEqual(row["precision"], 1/3)
        self.assertEqual(row["recall"], .5)
        self.assertEqual(row["accuracy"], .4)
        self.assertAlmostEqual(row["rmse"], math.sqrt(8))
        self.assertEqual(row["ap"], .5)

    def test_undefined(self):
        self.assertTrue(math.isnan(average_precision([.9], [0], 0)))
        stats = score_clip({0: (True, (0, 0))}, {})
        self.assertEqual(pooled([stats])["rmse"], -math.inf)
        self.assertEqual(json_safe({"x": [-math.inf, float("nan")]}), {"x": [None, None]})
        self.assertTrue(math.isnan(intervals([stats], 40)["rmse"][0]))

    def test_bootstrap_hand_counts_and_seed(self):
        a = score_clip({0: (True, (0, 0))}, {0: (0, 0, .9)})
        b = score_clip({0: (True, (0, 0))}, {})
        actual = intervals([a, b], 80, 11)
        rng = random.Random(11)
        # Precision of each replicate is 1 iff it draws at least one a.
        values = sorted(float(any(c is a for c in [rng.choice([a, b]) for _ in range(2)])) for _ in range(80))
        self.assertEqual(actual["precision"], [values[2], values[77]])
        self.assertEqual(actual["recall"], [0., 1.])
        self.assertEqual(actual["ap"], [0., 1.])
        self.assertEqual(intervals([a], 40, 9)["rmse"], [0., 0.])
        self.assertEqual(actual["f1"], intervals([a, b], 80, 11)["f1"])
        with self.assertRaises(ValueError):
            intervals([], 80)

    def test_tracked_own_score_and_no_synthetic_points(self):
        clip = {"frames": [0, 1, 2], "peaks": [[[0, 0, .9, 1]],
                [[100, 100, .4, 1], [1, 0, .31, 1]], [[2, 0, .8, 1]]]}
        self.assertEqual(predictions(clip, True)[1], (1, 0, .31))
        self.assertNotIn(1, predictions(clip, False))
        clip["peaks"][1] = []
        self.assertNotIn(1, predictions(clip, True))

    def test_intervals_all_metrics_and_pooled_rmse(self):
        a = score_clip({0: (True, (0, 0))}, {0: (1, 0, .9)})
        b = score_clip({0: (True, (0, 0)), 1: (True, (0, 0))}, {0: (4, 0, .8)})
        mixed = pooled([a, b])
        for key in ("precision", "recall", "f1", "ap"):
            self.assertEqual(mixed[key], .5)
        self.assertAlmostEqual(mixed["accuracy"], 1/3)
        self.assertAlmostEqual(mixed["rmse"], math.sqrt(8.5))
        bounds = intervals([a, b], 80, 11)
        for key in ("precision", "recall", "f1", "accuracy", "ap"):
            self.assertEqual(bounds[key], [0., 1.])
        self.assertEqual(bounds["rmse"], [1., 4.])


class FusionTests(unittest.TestCase):
    def test_weighted_position_mean_score_missing_support(self):
        result = fuse_rows([[[0, 0, .8, 5]], [[2, 0, .4, 9]], []])
        np.testing.assert_allclose(result, [[2/3, 0, .4, 0]])

    def test_cross_run_complete_link_and_order(self):
        rows = [[[0, 0, .9, 1], [1, 0, .7, 1]], [[3, 0, .8, 1]], [[6, 0, .6, 1]]]
        result = fuse_rows(rows)
        self.assertEqual(len(result), 3)  # no same-run merge or 0->3->6 chaining
        self.assertAlmostEqual(result[0][2], 1.7/3)
        self.assertEqual(result, fuse_rows(rows))
        self.assertEqual(fuse_rows([[], []]), [])

    def test_radius_boundary(self):
        self.assertEqual(len(fuse_rows([[[0, 0, 1., 1]], [[4, 0, 1., 1]]])), 1)
        self.assertEqual(len(fuse_rows([[[0, 0, 1., 1]], [[4.01, 0, 1., 1]]])), 2)

    def test_format_and_mismatch(self):
        doc = {"label_size": [1280, 720], "clips": {"game8/Clip1":
               {"game": 8, "frames": [0], "peaks": [[[2, 3, .8, 4]]]}}}
        result = fuse([doc, doc])
        np.testing.assert_allclose(result["clips"]["game8/Clip1"]["peaks"], [[[2., 3., .8, 0]]])
        self.assertEqual(doc["clips"]["game8/Clip1"]["peaks"][0][0][3], 4)
        with self.assertRaises(ValueError):
            fuse([doc, {"label_size": [1280, 720], "clips": {}}])
        with self.assertRaises(ValueError):
            fuse_rows([[[0, 0, float("nan"), 1]]])

    def test_pixel_centres(self):
        p = torch.tensor([[[0., 1., 2., 3.], [0., 1., 2., 3.]]])
        np.testing.assert_allclose(resample(p, (2, 1)).numpy(), [[[.5, 2.5]]])
        torch.testing.assert_close(resample(p, (4, 2)), p)
        torch.testing.assert_close(resample(torch.ones(1, 2, 4), (8, 4)), torch.ones(1, 4, 8))


if __name__ == "__main__":
    unittest.main()
