import json
from dataclasses import replace
from math import dist, sqrt

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from tennis_engine.ball import BallPoint
from tennis_engine.bounce import detect_bounces, localize_bounce
from tennis_engine.bounce_shadow import airborne_net_pass
from tennis_engine.camera import CourtCameras
from tennis_engine.cli import main
from tennis_engine.court import Calibration, calibrate, sidelines
from tennis_engine.court_dataset import AUDIT_FORMAT
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.dataset import GameSplit, list_clips
from tennis_engine.line_benchmark import LineSample, interval_contains, summarize_line_calls
from tennis_engine.measurements import measure_bounce
from tennis_engine.schema import Bounce
from tennis_engine.tracknet import CHECKPOINT_FORMAT, TrackNet
from tennis_engine.uncertainty import BallSigmaCalibration, fit_ball_sigma

from test_pipeline import _write_clip


def _bounce(frame, point):
    return Bounce(frame=frame, time_s=frame / 30, position_px=point.xy, court_position_m=None, line_call=None)


def _court():
    corners = ((0, 0), (100, 0), (100, 100), (0, 100))
    matrix = np.diag([.01, .01, 1.])
    fit = Calibration(corners, matrix, np.linalg.inv(matrix), "manual", "doubles")
    return CourtTrack([CourtSegment(0, 20, (CourtKeyframe(0, fit),), 1.)])


@pytest.mark.parametrize("time", [7.42, 8.38])
def test_subframe_recovers_known_parabolic_intersection(time):
    expected = (250., 560.)
    points = []
    for i in range(17):
        t = i - time
        slope = 22 if t < 0 else -17
        points.append(BallPoint((expected[0] + 30 * t, expected[1] + slope * t + .32 * t*t), .95))
    [event] = detect_bounces(points, frame_height=720, fps=30.)
    frame = event.frame
    points[frame - 3] = replace(points[frame - 3], xy=(800., 300.))
    points[frame + 2] = replace(points[frame + 2], xy=(800., 300.), interpolated=True)
    snapped = _bounce(frame, points[frame])
    result = measure_bounce(snapped, points[frame], _court(), "singles", trajectory=points, fps=30.)
    assert result.frame == frame
    assert dist(snapped.position_px, expected) > 10
    assert result.position_px == pytest.approx(expected, abs=.01)
    assert result.time_s == pytest.approx(time / 30., abs=1e-5)
    assert result.court_position_m == pytest.approx(np.asarray(expected) / 100)
    assert result.measurement.sigma_m > 0
    assert result.measurement.localization_evidence.method == "subframe_trajectory_intersection"
    assert result.measurement.evidence.reason == "ball_sigma_uncalibrated"


def test_ill_conditioned_fallback_propagates_local_velocity():
    frame = 8
    left, _ = sidelines("singles")
    points = [BallPoint(((left + .05) * 100 + 30 * (i - frame), 550.), .95) for i in range(17)]
    local = localize_bounce(points, frame, points[frame].xy)
    assert local.reason and local.covariance_px is None
    snapped = _bounce(frame, points[frame])
    result = measure_bounce(snapped, points[frame], _court(), "singles", trajectory=points, fps=30.)
    assert result.position_px == snapped.position_px and result.time_s == snapped.time_s
    assert result.measurement.localization_evidence.method == "frame_snapped"
    assert result.measurement.localization_evidence.reason == local.reason
    assert result.measurement.sigma_m == pytest.approx(.01 * sqrt(1.3**2 + .5 + 30**2 / 12))
    assert result.line_call == "uncertain"

    isolated = measure_bounce(snapped, points[frame], _court(), "singles", trajectory=points,
                              trajectory_start=frame, trajectory_stop=frame + 1)
    assert isolated.line_call is None and isolated.measurement.sigma_m is None
    assert isolated.measurement.evidence.reason == "bounce_timing_uncertainty_unavailable"


def test_shared_curvature_localizes_late_anchor_with_missing_detection():
    frame, time = 11, 9.45
    contact = np.array((250., 560.))
    points = []
    for i in range(21):
        t = i - time
        velocity = (22., .3) if t < 0 else (-12., .4)
        xy = contact + np.multiply(t, velocity) + np.multiply(t*t, (.03, .15))
        points.append(BallPoint(tuple(xy), .95))
    points[10] = None
    points[frame] = replace(points[frame], interpolated=True)
    result = measure_bounce(_bounce(frame, points[frame]), points[frame], _court(), "singles",
                            trajectory=points, fps=60.)
    assert result.measurement.localization_evidence.method == "subframe_shared_curvature"
    assert result.time_s == pytest.approx(time / 60., abs=1e-6)
    assert result.position_px == pytest.approx(contact, abs=.01)
    assert result.measurement.timing_sigma_s > 0
    assert result.measurement.sigma_m > 0


def test_image_kink_at_net_retains_timing_but_withholds_line_call():
    frame, time = 10, 10.25
    corners = ((420, 140), (860, 140), (860, 1093), (420, 1093))
    fit = calibrate(corners)
    court = CourtTrack([CourtSegment(0, 20, (CourtKeyframe(0, fit),), 1.5)])
    x, y = fit.unproject((4., 11.885))
    points = [BallPoint((x + (20 if i < time else -8) * (i-time), y + 2 * (i-time)), .99)
              for i in range(21)]
    measured = measure_bounce(_bounce(frame, points[frame]), points[frame], court, "singles",
                              trajectory=points, fps=30., image_size=(1280, 1233))
    assert measured.measurement.localization_evidence.method == "subframe_shared_curvature"
    assert measured.measurement.timing_sigma_s > 0
    assert measured.measurement.sigma_m < .5 / 1.96
    assert measured.measurement.evidence.reason == "ground_contact_ambiguous_near_net"
    assert measured.line_call is None


@pytest.mark.parametrize("scenario", ["airborne", "ground", "missing_shadow"])
def test_net_pass_needs_separate_shadow_even_with_same_projected_crossing(scenario):
    frame = 8
    corners = ((520, 110), (760, 110), (760, 630), (520, 630))
    court = CourtTrack([CourtSegment(0, 16, (CourtKeyframe(0, calibrate(corners)),), 1.)])
    cameras = CourtCameras(court, (1280, 720))
    points = [BallPoint((640. + .8 * (i-frame), 370. + 10. * (i-frame)), .9) for i in range(17)]
    bounce = _bounce(frame, points[frame])
    points[frame] = replace(points[frame], interpolated=True)

    frames_reviewed = []

    def read_frames(indices):
        frames_reviewed.extend(indices)
        images = []
        for i in indices:
            image = np.full((720, 1280, 3), 120, dtype=np.uint8)
            x, y = points[i].xy
            fraction = min(1., abs(i - frame - .25) / 4) if scenario == "ground" else 1.
            if scenario != "missing_shadow" or i != frame:
                shadow = round(x + 70 * fraction), round(y + 72 * fraction)
                cv2.ellipse(image, shadow, (3, 2), 0, 0, 360, (40,) * 3, -1)
            if i != frame:
                cv2.circle(image, (round(x), round(y)), 2, (220,) * 3, -1)
            images.append(image)
        return images

    evidence = airborne_net_pass(bounce, points, cameras, 30., start=0, stop=len(points), read_frames=read_frames)
    assert len(frames_reviewed) == 11
    assert (evidence is not None) == (scenario == "airborne")


def test_monotone_calibration_and_old_bounce_schema(tmp_path):
    fitted = fit_ball_sigma(np.array([.51, .65, .71, .99]), np.array([[4, 4], [2, 2], [4, 4], [1, 1]]))
    path = tmp_path / "ball_sigma.json"
    path.write_text(json.dumps({"schema_version": "tennis-engine.ball-sigma.v1", **fitted}))
    calibration = BallSigmaCalibration.load(path)
    assert sum(row["count"] for row in fitted["bins"]) == 4
    sigmas = [calibration.sigma_at(c) for c in np.linspace(0, 1, 100)]
    assert np.all(np.diff(sigmas) <= 0)
    assert calibration.sigma_at(.65) == pytest.approx(sqrt(10))
    assert calibration.sigma_at(.71) == pytest.approx(sqrt(10))

    observation = BallPoint((200., 500.), .99)
    result = measure_bounce(_bounce(8, observation), observation, _court(), "singles",
                            ball_sigma_calibration=calibration, image_size=(640, 720))
    assert result.measurement.ball_sigma_px == pytest.approx(sqrt((.5**2 + 1.) / 2))
    assert result.measurement.evidence.reason is None
    legacy = result.model_dump()
    del legacy["measurement"]["localization_evidence"]
    assert Bounce.model_validate(legacy) == result


def test_gaussian_noise_has_nominal_interval_coverage_and_clip_intervals():
    rng = np.random.default_rng(77)
    reference, sigma = .03, .04
    clips = []
    for errors in rng.normal(0, sigma, (40, 250)):
        samples = []
        for error in errors:
            predicted = reference + error
            call = "uncertain" if abs(predicted) <= 1.96 * sigma else "in" if predicted > 0 else "out"
            samples.append(LineSample(reference, predicted, sigma, call))
        clips.append(samples)
    clips[0].append(LineSample(reference, None, None, None))
    summary = summarize_line_calls(clips, bootstrap_replicates=100, seed=3)
    metrics = summary["metrics"]["intervals_and_calls"]
    assert metrics["coverage"] == pytest.approx(.95, abs=.01)
    assert metrics["intervals"] == 10_000
    assert metrics["ci95"]["coverage"]["valid_replicates"] == 100
    assert summary["confusion_matrix"]["in"]["unavailable"] == 1
    assert sum(summary["confusion_matrix"]["in"].values()) == 10_001
    assert interval_contains(1.96, 0, 1)


def test_cpu_calibration_and_line_call_cli_write_report(tmp_path):
    for game in (8, 9, 10):
        _write_clip(tmp_path, game, 1, [0, 1, 2, 3, 4])
        for path in (tmp_path / f"game{game}" / "Clip1").glob("*.jpg"):
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            image[304:314, 400:410, 2] = 255
            assert cv2.imwrite(str(path), image)
    weights = tmp_path / "tracknet.pt"
    model = TrackNet(1)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                layer.weight.zero_()
                if layer is model.head:
                    layer.weight[0, 0, 0, 0] = 20
                    layer.bias.fill_(-18)
                else:
                    channel = 6 if layer is model.encoder[0][0] else 0
                    layer.weight[0, channel, 1, 1] = 1
    torch.save({"format": CHECKPOINT_FORMAT, "base_channels": 1, "model": model.state_dict(),
                "split": GameSplit().to_dict()}, weights)
    audit = tmp_path / "audit"
    fit = calibrate(((360, 220), (900, 220), (1100, 590), (180, 590)))
    for clip in list_clips(tmp_path, (9, 10)):
        entry = audit / clip.key / "audit.json"
        entry.parent.mkdir(parents=True)
        entry.write_text(json.dumps({"format": AUDIT_FORMAT, "clip": clip.key, "label_sha256": clip.label_sha256,
                                     "accepted": True, "corners_px": fit.corners_px,
                                     "samples": [{"refined_corners_px": fit.corners_px}] * 2}))
    args = ["--data", str(tmp_path), "--weights", str(weights), "--device", "cpu"]
    sigma = tmp_path / "ball_sigma.json"
    assert main(["calibrate-uncertainty", *args, "--out", str(sigma)]) == 0
    assert sum(knot["count"] for knot in json.loads(sigma.read_text())["bins"]) == 3
    out = tmp_path / "line-calls.json"
    assert main(["benchmark-line-calls", *args, "--out", str(out), "--labels", str(audit),
                 "--sigma", str(sigma), "--bootstrap-replicates", "4"]) == 0
    report = json.loads(out.read_text())
    assert report["smoke"] and report["mode"] == "tracknet" and report["sigma_model"] == "validation_fit"
    assert report["metrics"]["intervals_and_calls"]["intervals"] == 2
    markdown = tmp_path / "BENCHMARKS.md"
    assert main(["benchmarks-report", "--runs", str(tmp_path), "--out", str(markdown)]) == 0
    content = markdown.read_text()
    assert "## Line calls" in content and "Hawk-Eye" in content and "Frame-snapped" in content
