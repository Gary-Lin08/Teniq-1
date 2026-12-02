"""Known-homography coverage for the production geometric fit and tracker."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_engine.analysis import _segment_info
from tennis_engine.ball import BallPoint
from tennis_engine.court import (COURT_KEYPOINTS, DOUBLES_WIDTH_M, LENGTH_M, CourtReprojection,
                                 calibrate, court_lines, project_points)
from tennis_engine.court_alignment import PaintDistance, estimate_reprojection, paint_mask
from tennis_engine.court_geometric import fit_geometric
from tennis_engine.court_propagation import CourtObstacles, propagate_court
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.measurements import measure_bounce
from tennis_engine.schema import Analysis, Bounce, BounceTrajectory, Evidence, VideoInfo

VIEWS = {
    "behind_baseline": ([(327, 135), (615, 128), (858, 472), (86, 450)], (57, 106, 163), 3.6),
    "side_on": ([(38, 305), (465, 474), (895, 276), (450, 205)], (131, 105, 66), -2.8),
    "high_drone": ([(75, 445), (75, 95), (837, 95), (837, 445)], (67, 87, 61), 0.),
    "low_phone": ([(390, 218), (568, 221), (903, 455), (44, 438)], (70, 113, 71), 4.7),
}
SIZE = (960, 540)
FRAME_COUNT = 15
SEEDS = (40, 73, 116)
_CORNERS = np.asarray(COURT_KEYPOINTS[:4], np.float32)
_EXTENT = np.array([DOUBLES_WIDTH_M, LENGTH_M])


def _render(view, seed):
    corners, color, pan = VIEWS[view]
    rng = np.random.default_rng(seed)
    truth = cv2.getPerspectiveTransform(_CORNERS, np.asarray(corners, np.float32))
    lines = project_points(court_lines().reshape(-1, 2), truth).reshape(-1, 2, 2)
    background = np.broadcast_to(color, (*SIZE[::-1], 3)).copy().astype(np.uint8)
    # Texture and grit remain fixed to the court, like the paint.
    background[:] = np.clip(background + rng.normal(0, 1.8, (*SIZE[::-1], 1)), 0, 255)
    for x, y in rng.uniform((0, 0), SIZE, (150, 2)).astype(int):
        cv2.circle(background, (x, y), 4, tuple(int(c * .77) for c in color), -1)
    stripe_bias = rng.normal(0, .9, len(lines))
    edge_wear = rng.normal(0, .6, (len(lines), 14))
    frames, matrices, obstacles = [], [], []
    for index in range(FRAME_COUNT):
        frame = background.copy()
        for number, (start, end) in enumerate(lines):
            delta = end - start
            normal = delta[::-1] * [-1., 1.] / np.linalg.norm(delta)
            offsets = stripe_bias[number] + edge_wear[number] + rng.normal(0, .45)
            points = np.linspace(start, end, 14) + offsets[:, None] * normal
            shade = (208 + 18 * np.sin(number), 218 + 18 * np.sin(number), 220 + 18 * np.sin(number))
            for step, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True)):
                if (step + number + seed) % 13 == 4:
                    shade_at_step = tuple(.69 * c for c in shade)
                else:
                    shade_at_step = shade
                cv2.line(frame, tuple(np.rint(a * 16).astype(int)), tuple(np.rint(b * 16).astype(int)),
                         shade_at_step, 3, cv2.LINE_AA, shift=4)
        # Smooth translation and slow rotation plus genuine frame-wise camera vibration.
        phase = index - (FRAME_COUNT - 1) / 2
        vibration = rng.normal(0, .26 if pan == 0 else .8, 2)
        motion = np.vstack((cv2.getRotationMatrix2D((480., 270.), .035 * pan * phase, 1.), [0, 0, 1]))
        motion[:2, 2] += [pan * phase + .025 * pan * phase**2, -.26 * pan * phase] + vibration
        frame = cv2.warpPerspective(frame, motion, SIZE, borderMode=cv2.BORDER_REPLICATE)
        matrix = motion @ truth
        player = project_points(np.array([[1.37 + .34 * index, 18.1]]), matrix)[0].round().astype(int)
        x, y = player
        cv2.ellipse(frame, (x, y - 14), (12, 24), 17, 0, 360, (49, 53, 103), -1, cv2.LINE_AA)
        # A short opaque object crosses one projected stripe.
        if index in (4, 5, 6):
            cv2.rectangle(frame, (x - 32, y + 8), (x + 15, y + 27), color, -1)
        if index in (6, 11):
            frame = cv2.GaussianBlur(frame, (3, 3), .75)
        obstacles.append(CourtObstacles(((x - 35, y - 42, x + 17, y + 28),)))
        frames.append(frame)
        matrices.append(matrix)
    return frames, matrices, obstacles


def _coverage(view):
    errors, limits, key_rms, jitter, fit_errors, fit_limits = [], [], [], [], [], []
    tracked_frames = 0
    successful_fits = 0
    for seed in SEEDS:
        frames, matrices, obstacles = _render(view, seed)
        index = FRAME_COUNT // 2
        frame = frames[index]
        mask = paint_mask(frame)
        paint = PaintDistance.from_mask(mask, obstacles[index].players)
        anchor = fit_geometric(frame, mask, paint)
        if anchor is None:
            continue
        successful_fits += 1
        # Paint alone cannot label either end or sideline. Resolve the four
        # rectangle symmetries once at the anchor, then keep that assignment.
        fitted = project_points(_CORNERS, anchor.calibration.court_to_image)
        signs = np.array([(1, 1), (-1, 1), (1, -1), (-1, -1)])
        sign = min(signs, key=lambda s: np.linalg.norm(fitted - project_points(
            _CORNERS * s + _EXTENT * (s < 0), matrices[index])))
        samples = np.random.default_rng(seed + 500).random((128, 2)) * _EXTENT
        oriented_samples = samples * sign + _EXTENT * (sign < 0)
        segments = propagate_court(frames, len(frames), [0], {index: anchor.calibration}, obstacles.__getitem__)
        track = CourtTrack(segments)
        for i, truth in enumerate(matrices):
            calibration = track.calibration_at(i)
            if calibration is None:
                continue
            tracked_frames += 1
            expected = project_points(oriented_samples, truth)
            if i == index and anchor.calibration.reprojection is not None:
                anchor_pixels = project_points(samples, anchor.calibration.court_to_image)
                fit_errors.extend(np.linalg.norm(expected - anchor_pixels, axis=1))
                fit_limits.extend(anchor.calibration.reprojection.rms_at(anchor_pixels))
            if calibration.reprojection is None:
                continue
            reported = project_points(samples, calibration.court_to_image)
            errors.extend(np.linalg.norm(expected - reported, axis=1))
            limits.extend(calibration.reprojection.rms_at(reported))
            key_rms.append(calibration.reprojection_rms_px)
            jitter.append(calibration.reprojection.jitter_rms_px)
    return {
        "seeds": list(SEEDS), "fit_count": successful_fits,
        "frames": FRAME_COUNT * len(SEEDS), "tracked_frames": tracked_frames,
        "estimated_frames": len(key_rms), "points": len(errors),
        "coverage_1x": float(np.mean(np.asarray(errors) <= limits)) if errors else 0.,
        "coverage_2x": float(np.mean(np.asarray(errors) <= 2 * np.asarray(limits))) if errors else 0.,
        "anchor_points": len(fit_errors),
        "anchor_coverage_1x": float(np.mean(np.asarray(fit_errors) <= fit_limits)) if fit_errors else 0.,
        "anchor_coverage_2x": float(np.mean(np.asarray(fit_errors) <= 2 * np.asarray(fit_limits))) if fit_errors else 0.,
        "true_error_median_px": float(np.median(errors)) if errors else None,
        "estimate_median_px": float(np.median(limits)) if limits else None,
        "keyframe_rms_median_px": float(np.median(key_rms)) if key_rms else None,
        "jitter_rms_median_px": float(np.median(jitter)) if jitter else None,
    }


@pytest.mark.parametrize("view", VIEWS)
def test_geometric_reprojection_coverage(view):
    row = _coverage(view)
    assert row["fit_count"] >= (2 if view == "low_phone" else len(SEEDS)), row
    assert row["estimated_frames"] >= .75 * row["tracked_frames"] > 0, row
    assert row["coverage_1x"] >= .68 and row["coverage_2x"] >= .95, row
    assert row["anchor_coverage_1x"] >= .68 and row["anchor_coverage_2x"] >= .95, row
    if view == "high_drone":
        assert 1.5 <= row["estimate_median_px"] <= 2.5, row


def test_geometric_reprojection_grows_outside_support_and_requires_paint():
    frames, _, obstacles = _render("behind_baseline", SEEDS[0])
    frame = frames[0]
    mask = paint_mask(frame)
    paint = PaintDistance.from_mask(mask, obstacles[0].players)
    anchor = fit_geometric(frame, mask, paint)
    assert anchor is not None and anchor.calibration.reprojection is not None
    model = anchor.calibration.reprojection
    pixels = project_points(np.array([[DOUBLES_WIDTH_M / 2, LENGTH_M / 2], [-7., LENGTH_M + 7.]]),
                            anchor.calibration.court_to_image)
    center, outside = model.rms_at(pixels)
    assert outside > center
    blank = PaintDistance(np.zeros_like(mask))
    fit = estimate_reprojection(anchor.calibration, blank.measure(anchor.calibration.court_to_image), blank)
    assert fit.reprojection is fit.reprojection_rms_px is None


def test_line_call_round_trip_uses_geometric_error_for_image_and_3d_contact():
    fit = calibrate(VIEWS["behind_baseline"][0], source="geometric")
    reprojection = CourtReprojection(np.array(SIZE) / 2, 1.5, .2, np.eye(8))
    supported = replace(fit, reprojection_rms_px=2., reprojection=reprojection)
    segment = CourtSegment(0, 1, (CourtKeyframe(0, supported), CourtKeyframe(1, fit)), 8.)
    report = Analysis(
        video=VideoInfo(filename="test.mp4", width_px=SIZE[0], height_px=SIZE[1],
                        frames=2, fps=30, duration_s=2 / 30),
        court=None, court_kind="singles", line_uncertainty_m=0, ball_model=None, player_detector=None,
        ball=None, players=None, shots=None, bounces=None, rallies=None, rally_stats=None, player_stats=None,
        court_segments=[_segment_info(segment)],
    )
    track = CourtTrack.from_analysis(Analysis.model_validate_json(report.model_dump_json()))
    ground = (4., 11.)
    pixel = fit.unproject(ground)
    event = Bounce(frame=0, time_s=0., position_px=pixel, court_position_m=None, line_call=None)
    ball = BallPoint(pixel, .96)
    result = measure_bounce(event, ball, track, "singles")
    assert result.line_call == "in"
    assert result.measurement.court_rms_px == pytest.approx(reprojection.rms_at(np.asarray([pixel]))[0])
    assert track.geometric_rms_at(.5, ground) is None
    event = event.model_copy(update={"frame": 1, "time_s": 1 / 30})
    result = measure_bounce(event, ball, track, "singles")
    assert result.line_call is result.measurement.court_rms_px is None
    assert result.measurement.evidence.reason == "court_reprojection_error_unavailable"
    for frame in (0, 1):
        estimate = BounceTrajectory(position_m=ground, time_s=frame / 30, covariance_m2=((.01, 0.), (0., .01)),
                                    evidence=Evidence(method="test"))
        fitted = event.model_copy(update={"frame": frame, "method": "trajectory_3d", "trajectory": estimate})
        result = measure_bounce(fitted, None, track, "singles", fps=30)
        assert result.line_call == ("in" if frame == 0 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = {}
    for camera_view in VIEWS:
        row = _coverage(camera_view)
        print(camera_view, row, flush=True)
        results[camera_view] = row
    args.out.write_text(json.dumps(results, indent=2) + "\n")
