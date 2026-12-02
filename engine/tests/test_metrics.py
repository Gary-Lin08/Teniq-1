import pytest

from tennis_engine.metrics import (
    BounceCounts, ClipEvaluation, Counts, evaluate_clips, frame_outcomes, match_bounces, tracking_scores,
)


def test_tracknet_counts_and_visible_recall():
    truth = [(0, 0), (5, 5), (2, 2), None, None]
    predictions = [(3, 4), (11, 5), None, (1, 1), None]
    sample = frame_outcomes(truth, predictions, tolerance=5)
    counts, scores = tracking_scores([sample])
    assert counts == Counts(tp=1, fp=2, fn=1, tn=1, fp_visible=1)
    assert scores.precision == pytest.approx(1 / 3)
    assert scores.recall == pytest.approx(1 / 3)
    assert scores.f1 == pytest.approx(1 / 3)
    assert scores.accuracy == .4
    assert scores.mean_error_px == scores.median_error_px == 5


def test_bounce_matching_is_one_to_one_and_inclusive():
    assert match_bounces([10, 13, 30], [8, 11, 12, 27]) == BounceCounts(2, 2, 1)
    assert match_bounces([10], [9, 11]) == BounceCounts(1, 1, 0)


def test_cluster_intervals_and_undefined_metrics():
    clips = [
        ClipEvaluation("game9/Clip1", [(0, 0)] * 12, [(0, 0)] * 12, [5], [7]),
        ClipEvaluation("game9/Clip2", [(0, 0)], [None], [2], []),
    ]
    report = evaluate_clips(clips, bootstrap_replicates=128, seed=17)
    assert report == evaluate_clips(clips, bootstrap_replicates=128, seed=17)
    assert report["tracking"]["5"]["recall"] == 12 / 13
    # Resampling intact clips permits only 0, 12/13 and 1 here.
    assert report["tracking"]["5"]["ci95"]["recall"]["interval"] == [0.0, 1.0]
    assert report["bounce"]["ci95"]["precision"]["valid_replicates"] < 128
    single = evaluate_clips(clips[1:], bootstrap_replicates=100)
    row = single["tracking"]["4"]
    assert row["precision"] is None and row["mean_error_px"] is None
    assert row["f1"] == 0.0
    assert row["ci95"]["recall"] == {"interval": None, "valid_replicates": 0}
    assert single["bootstrap"]["replicates"] == 0


def test_exact_tolerance_sweep_and_true_positive_errors():
    report = evaluate_clips([ClipEvaluation("clip", [(0, 0)] * 3, [(4, 0), (5, 0), (9, 0)])])
    assert [report["tracking"][str(px)]["counts"]["tp"] for px in (4, 5, 10)] == [1, 2, 3]
    assert report["tracking"]["10"]["mean_error_px"] == 6.0
    assert report["tracking"]["10"]["median_error_px"] == 5.0
