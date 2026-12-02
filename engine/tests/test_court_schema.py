import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from tennis_engine.analysis import AnalysisConfig, analyze
from tennis_engine.court import (
    COURT_KEYPOINTS, COURT_LANDMARKS, DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, SERVICE_DISTANCE_M,
    calibrate, calibrate_landmarks, call_line, court_lines, detect_court, project_points, sidelines,
)
from tennis_engine.court_visibility import line_agreement
from tennis_engine.players import Detection, PlayerTracker
from tennis_engine.schema import Analysis, BallFrame, CourtLandmarkFit, ModelInfo, PlayerFrame, PlayerObservation, VideoInfo

CORNERS = [(265, 145), (695, 145), (890, 475), (70, 475)]


def test_homography_round_trip_and_bad_corners():
    calibration = calibrate(CORNERS, "singles")
    assert calibration.project(CORNERS[0]) == pytest.approx((sidelines("singles")[0], 0), abs=1e-5)
    point = (5.5, LENGTH_M * .75)
    assert calibration.project(calibration.unproject(point)) == pytest.approx(point)
    with pytest.raises(ValueError, match="convex"):
        calibrate([CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]])


def test_named_landmarks_fit_cropped_court_with_noise():
    size = (960, 540)
    truth = calibrate([(270, 155), (706, 166), (1070, 610), (-92, 590)])
    names = ["far_left_doubles", "far_right_doubles", "far_left_service", "far_right_service",
             "near_left_service", "near_right_service", "near_service_t"]
    image = np.asarray([truth.unproject(COURT_LANDMARKS[name]) for name in names])
    assert (image >= 0).all() and (image < size).all()
    exact = calibrate_landmarks(dict(zip(names[:2] + names[-3:-1], image[[0, 1, 4, 5]])), size)
    assert exact.reprojection_rms_px == pytest.approx(0, abs=1e-6)
    assert exact.corners_px[2][0] > size[0]
    assert exact.corners_px[3][0] < 0
    names.append("net_centre_ground")
    image = np.vstack((image, truth.unproject(COURT_LANDMARKS["net_centre_ground"])))
    noisy = image + np.random.default_rng(2).normal(0, 1.1, image.shape)
    fitted = calibrate_landmarks(dict(zip(names, noisy)), size)
    assert 0 < fitted.reprojection_rms_px < 2
    painted = np.full((540, 960, 3), (95, 125, 25), dtype=np.uint8)
    lines = project_points(court_lines().reshape(-1, 2), truth.court_to_image).reshape(-1, 2, 2)
    for start, end in lines:
        cv2.line(painted, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)), (250, 250, 250), 3)
    assert line_agreement(fitted, painted).accepted
    assert not line_agreement(fitted, np.zeros_like(painted)).accepted
    expected = project_points(np.asarray(COURT_KEYPOINTS), truth.court_to_image)
    actual = project_points(np.asarray(COURT_KEYPOINTS), fitted.court_to_image)
    assert np.max(np.linalg.norm(expected - actual, axis=1)) < 9


@pytest.mark.parametrize("case", ["world_line", "image_line", "duplicate", "outside", "unknown"])
def test_named_landmarks_reject_degenerate_sets(case):
    names = list(COURT_LANDMARKS)[:4]
    points = CORNERS.copy()
    if case == "world_line":
        names = ["far_left_doubles", "far_left_singles", "far_right_singles", "far_right_doubles"]
    elif case == "image_line":
        points = [(100, 100), (200, 200), (300, 300), (400, 400)]
    elif case == "duplicate":
        points[-1] = points[0]
    elif case == "outside":
        points[-1] = (960, 100)
    else:
        names[-1] = "net_tape"
    with pytest.raises(ValueError):
        calibrate_landmarks(dict(zip(names, points)), (960, 540))


def test_manual_reanalysis_reuses_image_observations_and_projects_player_feet(tmp_path):
    marks = dict(zip(list(COURT_LANDMARKS)[:4], CORNERS))
    fit = calibrate_landmarks(marks, (960, 540))
    metadata = CourtLandmarkFit(frame=0, landmarks_px=marks, reprojection_rms_px=fit.reprojection_rms_px,
                                line_agreement=True, line_support=.9)
    cached = Analysis(
        video=VideoInfo(filename="source.mp4", width_px=960, height_px=540, frames=3, fps=24, duration_s=3 / 24),
        camera_cuts=[1], court=None, court_kind="singles", line_uncertainty_m=0,
        ball_model=ModelInfo(format="tracknet", width_channels=2, training_steps=1, checkpoint_sha256="cached-ball"),
        ball=[BallFrame(frame=0, position_px=(400, 210), confidence=.8), BallFrame(frame=1),
              BallFrame(frame=2, interpolated_position_px=(405, 212), quality=.6)],
        player_detector="torchvision.fasterrcnn_mobilenet_v3_large_fpn.COCO_V1",
        players=[PlayerFrame(frame=0, players=[
            PlayerObservation(track_id=8, box_px=(4, 5, 25, 28), foot_m=None, confidence=.99),
            PlayerObservation(track_id=7, box_px=(320, 170, 380, 210), foot_m=None, confidence=.9),
        ])], shots=None, bounces=None, rallies=None, rally_stats=None, player_stats=None,
    )
    result = analyze(AnalysisConfig(
        video=tmp_path / "missing-source.mp4", out=tmp_path / "replay", weights=tmp_path / "missing-ball.pt",
        player_weights=tmp_path / "missing-player.pt", device="cpu", camera_mode="fixed", court=fit,
        landmark_fit=metadata, cached_analysis=cached,
    ))
    assert result.ball_model == cached.ball_model
    assert [frame.model_dump(exclude={"position_uncertainty"}) for frame in result.ball] == [
        frame.model_dump(exclude={"position_uncertainty"}) for frame in cached.ball
    ]
    assert result.ball[0].position_uncertainty.reason == "matching_ball_sigma_calibration_unavailable"
    assert result.ball[2].position_uncertainty.reason == "interpolation_error_not_calibrated"
    assert result.camera_cuts == [1]
    assert result.camera_motion is None
    assert result.court_visibility.calibrated_fraction == 1
    assert result.bounces == []
    [player] = result.players[0].players
    assert player.track_id == 7 and player.foot_m == pytest.approx(fit.project((350, 210)))


def test_signed_line_uncertainty_and_doubles_alley():
    left, _ = sidelines("singles")
    assert call_line((left + .5, 4), "singles") == "in"
    assert call_line((left + .1, 4), "singles") == "uncertain"
    assert call_line((left - .1, 4), "singles") == "uncertain"
    assert call_line((left - .5, 4), "singles") == "out"
    assert call_line((left - .5, 4), "doubles") == "in"
    assert call_line((5, LENGTH_M), "doubles", 0) == "in"
    assert call_line(None, "doubles") is None


def test_hough_fits_a_complete_projected_court():
    cal = calibrate(CORNERS)
    hough_image = np.full((540, 960, 3), (95, 125, 25), dtype=np.uint8)
    left, right = sidelines("singles")
    far, near = NET_Y_M - SERVICE_DISTANCE_M, NET_Y_M + SERVICE_DISTANCE_M
    verticals = [((x, 0), (x, LENGTH_M)) for x in (0, left, right, DOUBLES_WIDTH_M)]
    baselines = [((0, y), (DOUBLES_WIDTH_M, y)) for y in (0, LENGTH_M)]
    service = [((left, y), (right, y)) for y in (far, near)]
    center = ((DOUBLES_WIDTH_M / 2, far), (DOUBLES_WIDTH_M / 2, near))
    for a, b in verticals + baselines + service + [center]:
        cv2.line(hough_image, tuple(map(round, cal.unproject(a))), tuple(map(round, cal.unproject(b))),
                 (245, 245, 245), 3)
    result = detect_court(hough_image)
    assert result is not None and result.source == "hough"
    assert np.asarray(result.corners_px) == pytest.approx(np.asarray(CORNERS), abs=6)
    assert detect_court(np.zeros_like(hough_image)) is None


def test_iou_id_continuity_and_court_filtering():
    calibration = calibrate(CORNERS)
    tracker = PlayerTracker(max_missing=1)

    def detection(x, y, confidence):
        px, py = calibration.unproject((x, y))
        return Detection((px - 12, py - 35, px + 12, py), confidence)

    far = detection(5, 4, .85)
    near = detection(5, 21, .85)
    spectator = detection(-5, 4, .99)
    start = tracker.update([far, near, spectator], calibration, 0)
    assert len(start) == 2
    assert tracker.update([], calibration, 1) == []
    continued = tracker.update([detection(5.1, 4, .8)], calibration, 2)
    assert continued[0].track_id == start[0].track_id
    renewed = tracker.update([near], calibration, 3)
    assert renewed[0].track_id not in {p.track_id for p in start}


def test_schema_round_trip_preserves_null_values():
    report = Analysis(
        video=VideoInfo(filename="test.mp4", width_px=640, height_px=360, frames=1,
                        fps=None, duration_s=None),
        court=None, court_kind="singles", line_uncertainty_m=.2, ball_model=None,
        player_detector=None, ball=None, players=None, shots=None, bounces=None, rallies=None,
        rally_stats=None, player_stats=None,
    )
    assert Analysis.model_validate_json(report.model_dump_json()) == report
    assert report.model_dump()["schema_version"] == "tennis-engine.analysis.v3"
    assert report.model_dump()["video"]["fps"] is None
    assert BallFrame(frame=1, interpolated_position_px=(15, 15)).position_px is None
    with pytest.raises(ValidationError):
        Analysis.model_validate({**report.model_dump(), "schema_version": "other"})
