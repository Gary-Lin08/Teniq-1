from dataclasses import replace

import cv2
import numpy as np
import pytest

from tennis_engine.analysis import _court_info, _segment_info
from tennis_engine.ball import BallPoint
from tennis_engine.camera import CourtCameras
from tennis_engine.court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, court_lines, project_points
from tennis_engine.court_alignment import PaintDistance, estimate_reprojection, paint_mask
import tennis_engine.court_geometric as court_geometric
from tennis_engine.court_geometric import fit_geometric
from tennis_engine.court_partial import partial_alignment, partial_gate
from tennis_engine.court_propagation import (
    CourtObstacles, _Motion, _MotionEstimate, _publishable_keys, propagate_court,
)
from tennis_engine.court_track import CourtKeyframe, CourtTrack
from tennis_engine.measurements import measure_bounce
from tennis_engine.schema import Analysis, Bounce, VideoInfo

SIZE = (720, 480)


def render_partial(markings="court"):
    fenced = markings == "fenced_service"
    if fenced:
        position, aim, focal = [3.830893, 30.698815, 3.904723], [5.073225, 20.638344, 0.], 749.4104
    else:
        position, aim, focal = [8.8479, -7.3737, 7.7793], [8.738, 2.6722, 0.], 770.5298
    position = np.asarray(position)
    forward = aim - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    projection = np.array([[focal, 0., 360.], [0., focal, 240.], [0., 0., 1.]]) @ np.column_stack(
        (rotation, -rotation @ position))
    floor = projection[:, [0, 1, 3]]
    frame = np.full((480, 720, 3), (75, 92, 54), np.uint8)
    width = DOUBLES_WIDTH_M
    perimeter = np.array([[0., 0.], [width, 0.], [width, LENGTH_M], [0., LENGTH_M]])
    cv2.fillConvexPoly(frame, project_points(perimeter, floor).round().astype(np.int32),
                       (112, 84, 63), cv2.LINE_AA)
    lines = court_lines()
    if markings == "net_side":
        lines = lines[[3]]
    elif markings in {"service_only", "fenced_service"}:
        lines = lines[[4, 5, 6, 8]]
    for a, b in project_points(lines.reshape(-1, 2), floor).reshape(-1, 2, 2):
        cv2.line(frame, tuple(a.round().astype(int)), tuple(b.round().astype(int)),
                 (224, 233, 235), 3, cv2.LINE_AA)

    if markings in {"court", "net_side"}:
        net = np.array([[-.914, NET_Y_M, 0.], [width + .914, NET_Y_M, 0.],
                        [width + .914, NET_Y_M, 1.07], [-.914, NET_Y_M, 1.07]])
        pixels = net @ projection[:, :3].T + projection[:, 3]
        p = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(int)
        overlay = frame.copy()
        cv2.fillConvexPoly(overlay, p, (23, 28, 39), cv2.LINE_AA)
        cv2.addWeighted(overlay, .37, frame, .63, 0., dst=frame)
        cv2.line(frame, tuple(p[0]), tuple(p[1]), (38, 42, 44), 3, cv2.LINE_AA)
        cv2.line(frame, tuple(p[2]), tuple(p[3]), (231, 238, 240), 3, cv2.LINE_AA)
    if fenced:
        for y in range(12, 110, 17):
            cv2.line(frame, (0, y), (719, y + 5), (132, 149, 152), 2)
        for x in range(10, 720, 74):
            cv2.line(frame, (x, 0), (x + 15, 108), (155, 156, 154), 2)
    else:
        shadow = frame.copy()
        for x in (120, 170, 400, 460):
            cv2.line(shadow, (x, 0), (x + 190, 480), (25, 29, 22), 18, cv2.LINE_AA)
        cv2.addWeighted(shadow, .27, frame, .73, 0., dst=frame)
    noise = np.random.default_rng(60 if fenced else 2).integers(-5, 6, size=frame.shape[:2], dtype=np.int16)
    return (frame.astype(np.int16) + noise[..., None]).clip(0, 255).astype(np.uint8), floor


def test_partial_court_limits_positions_and_carries_uncertainty():
    frame, truth = render_partial()
    mask = paint_mask(frame)
    result = fit_geometric(frame, mask, PaintDistance(mask))
    assert result is not None
    fit = result.calibration
    assert fit.support_polygon_px is not None
    assert fit.reprojection is not None

    # Clipping and stripe-profile checks can leave a verified net without
    # usable normal samples. In that case the missing stripe has zero weight.
    paint = PaintDistance(mask, net_floor=np.zeros_like(mask))
    missing_net_samples = estimate_reprojection(fit, replace(result.alignment, net_ground=True), paint)
    paint_only = estimate_reprojection(fit, replace(result.alignment, net_ground=False), paint)
    assert missing_net_samples.reprojection is not None and paint_only.reprojection is not None
    np.testing.assert_array_equal(missing_net_samples.reprojection.warp_factor, paint_only.reprojection.warp_factor)

    width = DOUBLES_WIDTH_M
    samples = np.asarray([(x, y) for x in (2., 5., 8.) for y in (2., 5., 8., 15., 21.)])
    expected = project_points(samples, truth)
    # Choose the exact court symmetry dictated by the fitter's image orientation.
    options = [samples, samples * [-1, 1] + [width, 0.],
               samples * [1, -1] + [0., LENGTH_M], [width, LENGTH_M] - samples]
    world = min(options, key=lambda p: np.linalg.norm(project_points(p, fit.court_to_image) - expected))
    actual = project_points(world, fit.court_to_image)
    error = np.linalg.norm(expected - actual, axis=1)
    assert error.max() < 7.
    model = fit.reprojection.rms_at(actual)
    assert np.all(error <= 2 * model)
    inside = np.array([fit.supports_pixel(pixel) for pixel in actual])
    assert inside.any() and not inside.all()
    assert np.median(model[~inside]) > np.median(model[inside])

    blank = np.full_like(frame, (112, 84, 63))
    segments = propagate_court([frame, frame, blank, frame], 4, [0], {0: fit, 1: fit, 3: fit},
                               lambda _: CourtObstacles())
    track = CourtTrack(segments)
    assert track.calibration_at(2) is None
    tracked_fit = track.calibration_at(0)
    assert tracked_fit is not None and tracked_fit.reprojection is not None
    assert track.homography_at(0) is None
    assert CourtCameras(track, SIZE).at(0) is None
    outside = tuple(actual[np.flatnonzero(~inside)[-1]])
    bounce = Bounce(frame=0, time_s=0., position_px=outside, court_position_m=None, line_call=None,
                    method="heuristic", confidence=.9)
    measured = measure_bounce(bounce, BallPoint(outside, .9), track, "singles")
    assert measured.court_position_m is None and measured.line_call is None
    assert measured.measurement.evidence.reason == "outside_court_support"

    info = _court_info(tracked_fit)
    report = Analysis(
        video=VideoInfo(filename="crop.mp4", width_px=720, height_px=480, frames=4, fps=24., duration_s=4 / 24),
        court=info, court_segments=[_segment_info(segment) for segment in segments],
        court_kind="singles", line_uncertainty_m=.2, ball_model=None, player_detector=None,
        ball=None, players=None, shots=None, bounces=None, rallies=None, rally_stats=None, player_stats=None)
    restored = CourtTrack.from_analysis(Analysis.model_validate_json(report.model_dump_json()))
    assert restored.calibration_at(0).support_polygon_px == tracked_fit.support_polygon_px
    assert restored.calibration_at(0).project(outside) is None
    assert "support_polygon_px" not in _court_info(replace(tracked_fit, support_polygon_px=None)).model_dump()


@pytest.mark.parametrize("markings", ["net_side", "service_only", "fenced_service"])
def test_partial_court_refuses_ambiguous_markings(markings):
    frame, _ = render_partial(markings)
    mask = paint_mask(frame)
    assert fit_geometric(frame, mask, PaintDistance(mask)) is None


def test_partial_gate_only_skips_seeds_that_partial_alignment_rejects(monkeypatch):
    seen = []

    def recording_gate(fits, paint):
        passed = partial_gate(fits, paint)
        seen.extend((fit, paint, keep) for fit, keep in zip(fits, passed, strict=True))
        return passed

    monkeypatch.setattr(court_geometric, "partial_gate", recording_gate)
    frame, _ = render_partial()
    mask = paint_mask(frame)
    assert fit_geometric(frame, mask, PaintDistance(mask)) is not None
    skipped = [(fit, paint) for fit, paint, keep in seen if not keep]
    assert skipped and len(skipped) < len(seen)
    # Skipping avoids refinement, so it is only safe when validation of the
    # unrefined seed would have failed anyway.
    assert not any(partial_alignment(fit, paint)[1].automatic for fit, paint in skipped)


def test_sparse_partial_track_limits_motion_span_and_keeps_occlusion_lost(monkeypatch):
    frame, _ = render_partial()
    mask = paint_mask(frame)
    result = fit_geometric(frame, mask, PaintDistance(mask))
    assert result is not None and result.calibration.support_polygon_px is not None
    blank = np.full_like(frame, (112, 84, 63))
    monkeypatch.setattr(_Motion, "update", lambda *_: _MotionEstimate(np.eye(3), 0.))
    segments = propagate_court([frame, blank, frame, frame, frame, frame], 6, [0, 5],
                               {0: result.calibration}, lambda _: CourtObstacles(), partial_max_span=3)
    track = CourtTrack(segments)
    assert [i for i in range(6) if track.calibration_at(i) is not None] == [0, 2, 3]
    fit = track.calibration_at(0)
    small_polygon = tuple(map(tuple, .2 * np.asarray(fit.support_polygon_px)))
    narrow = replace(fit, support_polygon_px=small_polygon)
    assert set(_publishable_keys({0: CourtKeyframe(0, fit), 1: CourtKeyframe(1, narrow)}, *SIZE)) == {0}
    assert all(track.segment_at(i).tracking_gap for i in (1, 4, 5))


def test_fence_cropped_singles_fit_agrees_with_metric_grid():
    # A thin, nearly horizontal fence rail overlaps the far baseline. A fit
    # displaced inside the thick stripe used to get 100% four-pixel coverage.
    truth = np.array([[606.48600885, 230.33263688, 2287.1133290],
                      [-15.047679211, -147.29331385, 4156.8037668],
                      [.082090287543, .80353590197, 11.651426866]])
    width = DOUBLES_WIDTH_M
    frame = np.full((480, 720, 3), (75, 92, 54), np.uint8)
    perimeter = np.array([[0., 0.], [width, 0.], [width, LENGTH_M], [0., LENGTH_M]])
    cv2.fillConvexPoly(frame, project_points(perimeter, truth).round().astype(np.int32),
                       (112, 84, 63), cv2.LINE_AA)
    lines = court_lines()[[0, 1, 4, 5, 6, 7, 8]]
    lines[:2, :, 0] = [1.37, width - 1.37]
    for a, b in project_points(lines.reshape(-1, 2), truth).reshape(-1, 2, 2):
        cv2.line(frame, tuple(a.round().astype(int)), tuple(b.round().astype(int)),
                 (224, 233, 235), 3, cv2.LINE_AA)
    for y in range(12, 110, 17):
        cv2.line(frame, (0, y), (719, y + 5), (132, 149, 152), 2)
    for x in range(10, 720, 74):
        cv2.line(frame, (x, 0), (x + 15, 108), (155, 156, 154), 2)
    noise = np.random.default_rng(49).integers(-5, 6, size=frame.shape[:2], dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)

    mask = paint_mask(frame)
    result = fit_geometric(frame, mask, PaintDistance(mask))
    assert result is not None
    x, y = np.meshgrid(np.linspace(.1, width - .1, 27), np.linspace(.1, LENGTH_M - .1, 49))
    grid = np.column_stack((x.ravel(), y.ravel()))
    pixels = project_points(grid, truth)
    keep = np.all((pixels >= 0) & (pixels < SIZE), axis=1)
    estimated = project_points(pixels[keep], result.calibration.image_to_court)
    world = grid[keep]
    hypotheses = [world, world * [-1, 1] + [width, 0], world * [1, -1] + [0, LENGTH_M],
                  [width, LENGTH_M] - world]
    assert min(np.quantile(np.linalg.norm(estimated - mapped, axis=1), .95) for mapped in hypotheses) <= .50
