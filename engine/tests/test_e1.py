import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import tennis_engine.analysis as pipeline
from tennis_engine.analysis import AnalysisConfig
from tennis_engine.ball import BallPoint
from tennis_engine.court import (
    COURT_KEYPOINTS, COURT_LINE_ENDPOINTS, calibrate, court_lines, project_points, sidelines,
)
from tennis_engine.court_dataset import warp_image_and_points
from tennis_engine.court_keypoints import WORLD, CourtFit, fit_keypoints
from tennis_engine.court_track import CameraCuts, CourtTrack, smooth_segment
from tennis_engine.e1_benchmarks import event_metrics
from tennis_engine.events import Event, pick_events, trajectory_features
from tennis_engine.schema import Analysis

CORNERS = np.asarray([[380, 200], [890, 205], [1090, 580], [180, 570]], dtype=float)
SIZE = (1280, 720)


def test_template_keypoints_and_partial_fit():
    assert len(set(COURT_KEYPOINTS)) == 14
    np.testing.assert_allclose(court_lines(), np.asarray(COURT_KEYPOINTS)[np.asarray(COURT_LINE_ENDPOINTS)])
    assert tuple(WORLD[4:6, 0]) == pytest.approx(sidelines("singles"))
    expected = calibrate(CORNERS)
    points = project_points(WORLD, expected.court_to_image)
    confidence = np.ones(len(WORLD))
    confidence[:4] = 0
    points[5] += (40, -45)
    fitted = fit_keypoints(points, confidence, SIZE)
    assert fitted is not None and fitted.inliers == 9
    assert np.asarray(fitted.calibration.corners_px) == pytest.approx(CORNERS, abs=.01)
    assert fitted.calibration.project((640, 390)) == pytest.approx(expected.project((640, 390)))
    confidence[4:] = 0
    confidence[[4, 7, 8, 11]] = 1  # all on the same singles sideline
    assert fit_keypoints(points, confidence, SIZE) is None


def test_warp_image_and_labels_share_pixel_coordinates():
    image = np.zeros((64, 100, 3), np.uint8)
    points = np.array([[20., 24.], [96., 30.]])
    for x, y in points.astype(int):
        cv2.circle(image, (x, y), 2, (255, 255, 255), -1)
    matrix = np.array([[1.1, .03, 10], [.06, .95, 4], [.0004, 0, 1]])
    warped, result, visible = warp_image_and_points(image, points, matrix)
    x, y = np.round(result[0]).astype(int)
    assert warped[y, x, 0] > 200
    assert visible.tolist() == [True, False]
    assert project_points(result, np.linalg.inv(matrix)) == pytest.approx(points)


def test_corner_smoothing_rejects_outlier_and_respects_camera_gap():
    def fit(x):
        return CourtFit(calibrate(CORNERS + (x, 0), source="learned"), 12, 14, 1.2)

    observations = [(i, fit(i * 3 + (130 if i == 4 else 0))) for i in range(10)]
    observations.extend([(20, fit(100)), (21, fit(103))])
    segments = smooth_segment(0, 22, observations, SIZE)
    track = CourtTrack(segments)
    assert segments[0].accepted_fits == 9
    np.testing.assert_allclose(track.calibration_at(4).corners_px, CORNERS + (12, 0), atol=.01)
    assert track.homography_at(15) is None and track.homography_at(22) is None
    assert track.homography_at(20) is not None
    cuts = CameraCuts()
    assert not cuts.update(np.zeros((48, 64, 3), np.uint8))
    assert cuts.update(np.full((48, 64, 3), 255, np.uint8))
    assert not cuts.update(np.full((48, 64, 3), 253, np.uint8))


def test_event_peak_picking_and_matching():
    scores = np.zeros((15, 3))
    scores[2:4, 1] = .79
    scores[4, 2] = .71
    scores[9, 2] = .84
    scores[13, 1] = .77
    eligible = np.arange(15) != 13
    assert pick_events(scores, eligible=eligible) == [Event(2, "hit", .79), Event(9, "bounce", .84)]
    clips = {"a": ([3, 6], [4]), "b": ([10], [6, 14])}
    tight = event_metrics(clips, 2, np.array([[0, 0], [1, 1]]))
    wide = event_metrics(clips, 4, np.array([[0, 1]]))
    assert tight["counts"] == {"tp": 1, "fp": 2, "fn": 2}
    assert wide["counts"] == {"tp": 2, "fp": 1, "fn": 1}
    assert wide["f1"] == pytest.approx(2 / 3)
    assert tight["ci95"]["f1"]["valid_replicates"] == 2


def test_trajectory_features_preserve_missing_and_court_masks():
    points = [BallPoint((10, 15), .9), None, BallPoint((14, 19), .8), *([None] * 4)]
    features = trajectory_features(points, (100, 100), lambda i: np.eye(3) if i == 0 else None)
    np.testing.assert_allclose(features[1, :5], [.12, .17, 1, 0, 0])
    assert features[:, 12].tolist() == [1., 0., 0., 0., 0., 0., 0.]
    assert not features[3:, :-1].any()


def test_v1_reader_migrates_static_court_and_event_method():
    court = pipeline._court_info(calibrate(CORNERS)).model_dump(mode="json")
    old = {
        "schema_version": "tennis-engine.analysis.v1",
        "video": {"filename": "test.mp4", "width_px": 1280, "height_px": 720, "frames": 10,
                  "fps": 30, "duration_s": 1 / 3},
        "court": court, "court_kind": "singles", "line_uncertainty_m": .2,
        "ball_model": None, "player_detector": None, "ball": None, "players": None,
        "shots": [{"frame": 2, "time_s": 2 / 30, "player_id": 1, "position_px": [640, 400],
                   "reversal_deg": 95}],
        "bounces": None, "rallies": None, "rally_stats": None, "player_stats": None,
    }
    report = Analysis.model_validate_json(json.dumps(old))
    assert report.schema_version == "tennis-engine.analysis.v3"
    assert report.court_segments[0].end_frame == 9
    assert report.court_segments[0].keyframes[0].image_to_court == report.court.image_to_court
    assert report.shots[0].method == "heuristic"
    np.testing.assert_allclose(CourtTrack.from_analysis(report).homography_at(9),
                               report.court.image_to_court)


@pytest.mark.parametrize("mode", ["missing_ball", "heuristic", "learned"])
def test_pipeline_event_fallback_and_frame_specific_court(mode, tmp_path, monkeypatch):
    first = calibrate(CORNERS, source="learned")
    second = calibrate(CORNERS + (105, 0), source="learned")
    # Separate cuts with a strong brightness change and use a distinct court after each cut.
    frames = [np.full((720, 1280, 3), value, np.uint8) for value in [0] * 5 + [255] * 5]

    @contextmanager
    def video(*args, frame_indices=None, **kwargs):
        selected = frames if frame_indices is None else (frames[index] for index in frame_indices)
        yield 30., iter(selected)

    monkeypatch.setattr(pipeline, "open_video", video)
    monkeypatch.setattr(pipeline, "load_model", lambda *args: (
        lambda _: torch.zeros((1, 1, 1, 1)),
        {"run_kind": "training", "format": "test", "base_channels": 1},
    ))
    monkeypatch.setattr(pipeline, "decode_heatmap", lambda *args: BallPoint((640, 400), .9))
    monkeypatch.setattr(pipeline, "load_court_model", lambda *args: (object(), {}))
    monkeypatch.setattr(pipeline, "predict_keypoints", lambda _, frame, device: (
        project_points(WORLD, (first if frame[0, 0, 0] == 0 else second).court_to_image),
        np.ones(len(WORLD)),
    ))
    monkeypatch.setattr(pipeline, "load_event_model", lambda *args: (object(), {}))
    monkeypatch.setattr(pipeline, "detect_court", lambda frame: first if frame[0, 0, 0] == 0 else second)
    monkeypatch.setattr(pipeline, "validate_court", lambda *_: SimpleNamespace(accepted=True))
    monkeypatch.setattr(pipeline, "detect_bounces", lambda *args, **kwargs: [SimpleNamespace(frame=3)])
    monkeypatch.setattr(pipeline, "predict_events", lambda *args, **kwargs: [Event(2, "hit", .8), Event(3, "bounce", .9)])
    event_weights = tmp_path / "events.pt"
    tracknet_weights = tmp_path / "tracknet.pt"
    court_weights = tmp_path / "court.pt"
    tracknet_weights.touch()
    court_weights.touch()
    if mode == "learned":
        event_weights.touch()
    report = pipeline.analyze(AnalysisConfig(
        video=Path("video.mp4"), out=tmp_path, device="cpu", track_players=False, trajectory_cleaning=False,
        weights=None if mode == "missing_ball" else tracknet_weights,
        event_weights=event_weights,
        court_weights=court_weights if mode == "learned" else None,
    ))
    assert [(s.start_frame, s.end_frame) for s in report.court_segments] == [(0, 4), (5, 9)]
    if mode == "missing_ball":
        assert report.bounces is None and report.shots is None
        return
    assert [bounce.frame for bounce in report.bounces] == [3, 8]
    assert [bounce.method for bounce in report.bounces] == [mode, mode]
    for bounce, court in zip(report.bounces, (first, second)):
        assert bounce.court_position_m == pytest.approx(court.project(bounce.position_px), abs=.001)
    assert any("Event detector weights absent" in text for text in report.warnings) == (mode == "heuristic")
    if mode == "learned":
        assert [s.quality.accepted_fits for s in report.court_segments] == [5, 5]
        assert report.shots == []  # The stationary ball cannot support a learned hit.
    else:
        assert report.shots is None


def test_white_line_mask_rejects_uniform_bright_court_surface():
    from tennis_engine.court import white_line_mask

    image = np.full((100, 100, 3), (100, 170, 122), np.uint8)
    cv2.line(image, (10, 50), (90, 50), (240, 240, 240), 2)
    mask = white_line_mask(image)
    assert not mask[:40].any()
    assert mask[50, 15:85].all()
