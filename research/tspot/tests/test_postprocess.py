import unittest

from tspot.postprocess import soft_non_maximum_suppression


def video(events):
    return [dict(video='v', fps=30., events=[dict(frame=f, label=l, score=s) for f, l, s in events])]


class SoftNmsTest(unittest.TestCase):
    def test_neighbours_decay_quadratically(self):
        out = soft_non_maximum_suppression(video([(10, 'a', .9), (11, 'a', .8), (12, 'a', .6), (20, 'a', .5)]), window=2)[0]
        scores = {e['frame']: e['score'] for e in out['events']}
        self.assertAlmostEqual(scores[10], .9)
        self.assertAlmostEqual(scores[20], .5)            # outside the window: untouched
        self.assertAlmostEqual(scores[12], .6 * 4 / 9)    # distance 2 from the peak at 10
        self.assertNotIn(11, scores)                      # .8 / 9 by the peak at 10, / 9 again by 12: below .01

    def test_classes_do_not_interact_and_threshold_drops(self):
        out = soft_non_maximum_suppression(video([(5, 'a', .9), (6, 'b', .8), (6, 'a', .05)]), window=1)[0]
        self.assertEqual({(e['frame'], e['label']) for e in out['events']}, {(5, 'a'), (6, 'b'), (6, 'a')})
        out = soft_non_maximum_suppression(video([(5, 'a', .9), (6, 'a', .03)]), window=1)[0]
        self.assertEqual([e['frame'] for e in out['events']], [5])   # .03 / 4 < .01

    def test_window_zero_keeps_everything(self):
        events = [(1, 'a', .5), (2, 'a', .4)]
        out = soft_non_maximum_suppression(video(events), window=0)[0]
        self.assertEqual(len(out['events']), 2)


if __name__ == '__main__':
    unittest.main()
