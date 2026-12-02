from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np

from tennis_engine import analysis
from tennis_engine.court import COURT_KEYPOINTS, COURT_LANDMARKS, calibrate, court_lines, project_points
from tennis_engine.court_alignment import PaintDistance, measure_alignment, paint_mask, refine_alignment
from tennis_engine.court_propagation import CourtObstacles, propagate_court
from tennis_engine.court_track import COURT_NOT_TRACKED, CourtTrack
from tennis_engine.schema import Analysis, BallFrame, CourtLandmarkFit, ModelInfo, VideoInfo


SIZE = (640, 360)
CORNERS = np.array([(210, 95), (410, 95), (585, 320), (35, 320)], dtype=float)
BASE = calibrate(CORNERS)


def painted_court(brightness=141):
    image = np.full((*SIZE[::-1], 3), (76, 108, 73), np.uint8)
    for x, y in np.random.default_rng(47).integers((11, 30), (629, 349), size=(250, 2)):
        cv2.circle(image, (int(x), int(y)), 2, (66, 90, 64), -1)
    for segment in court_lines():
        start, end = np.rint(project_points(segment, BASE.court_to_image)).astype(int)
        cv2.line(image, start, end, (brightness,) * 3, 2, cv2.LINE_AA)
    return image


def pan(brightness=141):
    image = painted_court(brightness)
    frames, matrices = [], []
    for index in range(13):
        matrix = np.array([[1., .001 * index, -2.4 * index],
                           [-.001 * index, 1., .7 * index],
                           [index * .000001, 0., 1.]])
        frames.append(cv2.warpPerspective(image, matrix, SIZE))
        matrices.append(matrix @ BASE.court_to_image)
    return frames, matrices


def test_pan_recovers_court_from_middle_frame_in_both_directions():
    frames, truth = pan()
    middle = 6
    anchor = calibrate(project_points(np.array(COURT_KEYPOINTS[:4]), truth[middle]))
    segments = propagate_court(frames, len(frames), [0], {middle: anchor}, lambda _: CourtObstacles())
    track = CourtTrack(segments)
    world = np.array(COURT_KEYPOINTS)
    for index, matrix in enumerate(truth):
        key = track.segment_at(index).keyframes[index]
        assert key.alignment.median_px <= 1.5
        expected = project_points(world, matrix)
        measured = project_points(world, track.homography_at(index, inverse=True))
        assert np.linalg.norm(expected - measured, axis=1).max() <= 1.5


def test_refinement_rejects_a_worse_measured_fit(monkeypatch):
    paint = PaintDistance(paint_mask(painted_court()))
    start = calibrate(CORNERS + [4., 4.])
    refined, alignment = refine_alignment(start, paint)
    assert alignment.median_px < paint.measure(start.court_to_image).median_px
    assert refined is not start

    measure = paint.measure
    scores = []

    def worse_score(homography):
        scores.append(homography)
        return measure(start.court_to_image) if len(scores) == 1 else measure(calibrate(CORNERS + 20).court_to_image)

    monkeypatch.setattr(paint, "measure", worse_score)
    result, alignment = refine_alignment(start, paint)
    assert len(scores) == 2
    assert result is start
    assert alignment == measure(start.court_to_image)


def test_alignment_excludes_players_and_out_of_frame_samples():
    image = painted_court()
    cropped = calibrate(CORNERS - [80, 0])
    unmasked = measure_alignment(image, cropped.court_to_image)
    assert 0 < unmasked.visible_samples < 540
    excluded = measure_alignment(image, cropped.court_to_image, [(0, 0, *SIZE)])
    assert excluded.visible_samples == 0 and not excluded.accepted


def test_quality_gate_catches_a_missed_baseline_even_when_the_median_passes():
    image = painted_court()
    image[308:] = (76, 108, 73)
    cv2.line(image, (35, 337), (585, 337), (141, 141, 141), 2, cv2.LINE_AA)
    alignment = measure_alignment(image, BASE.court_to_image)
    assert alignment.median_px <= 3 and alignment.within_4px >= .55
    assert not alignment.accepted


def test_cached_replay_gates_occluded_frame_and_withholds_its_measurement(tmp_path, monkeypatch):
    frames, matrices = pan()
    middle, hidden = 6, 8
    # Keep static features in the upper image while removing all painted court lines.
    frames[hidden][75:] = (76, 108, 73)
    marks = dict(zip(list(COURT_LANDMARKS)[:4], project_points(np.array(COURT_KEYPOINTS[:4]), matrices[middle])))
    fit = calibrate(list(marks.values()))
    landmark = CourtLandmarkFit(frame=middle, landmarks_px=marks, reprojection_rms_px=0,
                                line_agreement=True, line_support=1.)
    cached = Analysis(
        video=VideoInfo(filename="pan.mp4", width_px=SIZE[0], height_px=SIZE[1], frames=len(frames),
                        fps=24, duration_s=len(frames) / 24),
        camera_cuts=[], camera_motion=True, court=None, court_kind="singles", line_uncertainty_m=0,
        ball_model=ModelInfo(format="test", width_channels=1, training_steps=1),
        ball=[BallFrame(frame=hidden, position_px=(280, 220), confidence=.95)],
        player_detector=None, players=None, shots=None, bounces=None, rallies=None, rally_stats=None,
        player_stats=None,
    )

    @contextmanager
    def video(*args, **kwargs):
        yield 24., iter(frames)

    monkeypatch.setattr(analysis, "open_video", video)
    monkeypatch.setattr(analysis, "detect_bounces", lambda *_, **__: [SimpleNamespace(frame=hidden)])
    report = analysis.analyze(analysis.AnalysisConfig(
        tmp_path / "pan.mp4", tmp_path, court=fit, landmark_fit=landmark, camera_mode="fixed",
        cached_analysis=cached, track_players=False, device="cpu",
    ))
    reloaded = Analysis.model_validate_json((tmp_path / "analysis.json").read_bytes())
    track = CourtTrack.from_analysis(reloaded)
    assert track.homography_at(hidden) is None
    assert track.calibration_at(hidden - .5) is None
    assert track.homography_at(hidden - 1) is not None
    assert track.homography_at(hidden + 1) is not None
    assert track.segment_at(hidden).tracking_gap
    assert reloaded.court_visibility.calibrated_fraction == (len(frames) - 1) / len(frames)
    assert reloaded.court_segments[0].quality.median_alignment_px <= 1.5
    [bounce] = report.bounces
    assert bounce.frame == hidden
    assert bounce.court_position_m is bounce.line_call is None
    assert bounce.measurement.evidence.reason == COURT_NOT_TRACKED
    assert report.rallies == []


def test_fixed_automatic_fit_is_propagated_when_camera_moves(tmp_path, monkeypatch):
    frames, matrices = pan(231)
    anchor = frames[0]

    @contextmanager
    def video(*args, **kwargs):
        yield 24., iter(frames)

    monkeypatch.setattr(analysis, "open_video", video)
    monkeypatch.setattr(analysis, "detect_court", lambda frame: calibrate(CORNERS, source="hough")
                        if frame is anchor else None)
    report = analysis.analyze(analysis.AnalysisConfig(
        tmp_path / "pan.mp4", tmp_path, camera_mode="fixed", track_players=False, device="cpu", sequential=True,
    ))
    assert report.camera_motion
    assert report.court_visibility.calibrated_fraction == 1
    tracked = CourtTrack.from_analysis(report).homography_at(len(frames) - 1, inverse=True)
    world = np.array(COURT_KEYPOINTS)
    error = project_points(world, tracked) - project_points(world, matrices[-1])
    assert np.linalg.norm(error, axis=1).max() <= 1.5
