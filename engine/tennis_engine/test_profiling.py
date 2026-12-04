"""Regression coverage for profiled and unprofiled analysis on a short video."""

import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from . import analysis, pose, profiling
from .analysis import AnalysisConfig, analyze
from .cli import main
from .court import calibrate
from .court_keypoints import CourtFit, CourtKeypointNet, predict_keypoints
from .events import Event
from .players import Detection
from .tracknet import (
    CHECKPOINT_FORMAT, LiteTrackNet, TrackNet, analysis_batch, model_input, optimize_for_analysis, prepare_frame,
    stack_frames,
)
from .video import open_video


def _clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (160, 90))
    assert writer.isOpened()
    try:
        for index in range(11):
            frame = np.zeros((90, 160, 3), dtype=np.uint8)
            if index >= 6:
                frame[..., :2] = 255
            frame[40:42, 66 + 2 * index:68 + 2 * index, 2] = 255
            writer.write(frame)
    finally:
        writer.release()


def _checkpoint(path):
    model = TrackNet(base_channels=1)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                layer.weight.zero_()
                channel = 6 if layer.in_channels == 9 else 0
                center = layer.kernel_size[0] // 2
                layer.weight[0, channel, center, center] = 1.0
            if isinstance(layer, nn.BatchNorm2d):
                layer.running_var.fill_(1.0 - layer.eps)
        model.head.weight.mul_(8.0)
    torch.save({"format": CHECKPOINT_FORMAT, "run_kind": "training", "base_channels": 1,
                "model": model.state_dict()}, path)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(),
                                                       reason="MPS unavailable")),
])
def test_optimized_clip_matches_reference(tmp_path, monkeypatch, device):
    video = tmp_path / "clip.avi"
    weights = tmp_path / "tracknet.pt"
    event_weights = tmp_path / "events.pt"
    _clip(video)
    _checkpoint(weights)
    event_weights.touch()

    court = calibrate([(45, 14), (115, 14), (148, 82), (12, 82)])
    monkeypatch.setattr(analysis, "detect_court", lambda _: court)
    monkeypatch.setattr(analysis, "validate_court", lambda *_: SimpleNamespace(accepted=True))
    monkeypatch.setattr(analysis, "_detector", lambda *_: SimpleNamespace(
        backend="torchvision",
        detect=lambda _, minimum_score=None, **kwargs: (
            [Detection((64., 23., 94., 48.), .9)] if minimum_score is None else []
        ),
    ))
    monkeypatch.setattr(analysis, "load_event_model", lambda *_: (object(), {}))
    monkeypatch.setattr(analysis, "predict_events",
                        lambda *args, **kwargs: [Event(2, "hit", .9), Event(3, "bounce", .8)])
    # Supply a confirmed contact so this short clip exercises pose parity.
    from .hit_decoding import Stroke
    monkeypatch.setattr(analysis, "decode_strokes", lambda proposals, _track, roster, **_kwargs: [
        Stroke(hit.model_copy(update={"player_id": roster[hit.frame][0].track_id}), 1, "image_racket_reach")
        for hit in proposals if roster[hit.frame]
    ])
    observed_pose = pose.Pose((76., 24.), ((70., 30.), (82., 30.)), ((72., 39.), (80., 39.)), None, .9)
    pose_frames = []

    def detect_pose(frame, _):
        pose_frames.append(frame.copy())
        return observed_pose

    class FakePoseDetector:
        backend = "torchvision"

        def __init__(self, *_):
            pass

        @staticmethod
        def weights_path():
            # No Core ML package sits next to this path, so both runs use the same detector.
            return tmp_path / "pose.pth"

        detect = staticmethod(detect_pose)

    monkeypatch.setattr(pose, "PoseDetector", FakePoseDetector)

    config = AnalysisConfig(video=video, out=tmp_path / "ref", weights=weights, court=court,
                            event_weights=event_weights, device=device, overlay=True, player_stride=1)
    reference = analyze(config, reference=True)
    timings = profiling.StageTimings()
    optimized = analyze(replace(config, out=tmp_path / "opt"), timings=timings)
    assert reference.ball is not None and optimized.ball is not None
    assert [frame.frame for frame in reference.ball if frame.position_px] == [2, 3, 4, 5, 8, 9, 10]
    for before, after in zip(reference.ball, optimized.ball, strict=True):
        assert after.frame == before.frame
        assert after.interpolated_position_px == before.interpolated_position_px
        if before.position_px is not None:
            assert after.position_px == pytest.approx(before.position_px, abs=.05)
            assert after.confidence == pytest.approx(before.confidence, abs=1e-4)
        else:
            assert after.position_px is None and after.confidence is None

    assert [shot.frame for shot in optimized.shots] == [2, 8]
    assert optimized.bounces == []
    # Both runs sample the same swing frames around each of the two shots.
    half = len(pose_frames) // 2
    assert half >= 2 and len(pose_frames) == 2 * half
    np.testing.assert_array_equal(pose_frames[:half], pose_frames[half:])
    if device == "cpu":
        assert optimized.model_dump(exclude={"ball"}) == reference.model_dump(exclude={"ball"})
        with open_video(tmp_path / "ref" / "overlay.mp4") as (_, before):
            with open_video(tmp_path / "opt" / "overlay.mp4") as (_, after):
                for left, right in zip(before, after, strict=True):
                    np.testing.assert_array_equal(left, right)
    else:
        assert optimized.court_segments == reference.court_segments
        assert optimized.players == reference.players
        assert [s.classification.type for s in optimized.shots] == [s.classification.type for s in reference.shots]

    stages = timings.summary()
    assert stages["ball_tracking"]["frames"] == 11
    assert stages["players"]["frames"] == 11
    assert stages["pose"]["frames"] == half
    assert stages["overlay_render"]["frames"] == 11
    assert stages["decode"]["frames"] >= 11 + 9 + 11
    assert stages["ball_tracking"]["inference_calls"] == 4


def test_court_keypoints_reuse_tracknet_preprocessing(tmp_path):
    video = tmp_path / "clip.avi"
    _clip(video)
    with open_video(video) as (_, frames):
        frame = next(frames)
    model = CourtKeypointNet(width=2).eval()
    device = torch.device("cpu")
    expected = predict_keypoints(model, frame, device)
    actual = predict_keypoints(model, frame, device, prepared=prepare_frame(frame))
    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(left, right)


def test_tracknet_two_window_batch_matches_serial():
    device = torch.device("cpu")
    frames = np.random.default_rng(37).integers(0, 256, (4, 3, 360, 640), dtype=np.uint8)
    windows = [frames[:3], frames[1:]]
    model = TrackNet(base_channels=2).eval()
    with torch.inference_mode():
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.running_var.fill_(1.2)
                layer.running_mean.fill_(.1)
                layer.bias.fill_(.3)
        serial = torch.cat([model(model_input(stack_frames(window)[None], device)) for window in windows])
        optimize_for_analysis(model)
        batched = model(analysis_batch(windows, device))
    torch.testing.assert_close(batched, serial, rtol=1e-5, atol=1e-5)


def test_profile_cli_records_real_pipeline_and_missing_models(tmp_path, monkeypatch):
    video = tmp_path / "clip.avi"
    result = tmp_path / "profile.json"
    _clip(video)
    monkeypatch.setattr(analysis, "detect_court", lambda _: None)
    monkeypatch.setattr(analysis, "_detector", lambda *_: None)
    assert main(["profile", "--video", str(video), "--device", "cpu", "--out", str(result),
                 "--models-dir", str(tmp_path)]) == 0
    profile = json.loads(result.read_text())
    assert profile["device"] == "cpu"
    assert profile["video_frames"] == 11
    assert profile["video_duration_s"] == pytest.approx(11 / 25)
    assert profile["processing_time_over_video_duration"] == pytest.approx(
        profile["wall_time_s"] / profile["video_duration_s"],
    )
    if sys.platform == "win32":
        assert profile["peak_rss_bytes"] is None
    else:
        assert profile["peak_rss_bytes"] > 0
    assert profile["torch_version"] == torch.__version__
    assert set(profile["stages"]) == set(profiling.STAGES)
    # Analysis, geometric court probes, and overlay each traverse the clip.
    assert profile["stages"]["decode"]["frames"] == 33
    assert profile["stages"]["overlay_render"]["frames"] == 11
    assert profile["stages"]["ball_tracking"]["frames_per_s"] is None
    assert profile["unavailable"]["ball"] == "ball_weights_unavailable"


@pytest.mark.parametrize("backend", ["torch", "coreml"])
@pytest.mark.parametrize("scene_lengths,expected_windows", [
    ((1,), [(1, 1, 1)]),
    ((2,), [(1, 2, 2)]),
    ((8,), [(1, 2, 3), (4, 5, 6), (7, 8, 8)]),
    ((2, 4), [(1, 2, 2), (3, 4, 5), (6, 6, 6)]),
])
def test_lite_clip_windows_align_to_real_frames(tmp_path, monkeypatch, scene_lengths, expected_windows, backend):
    frames = [np.full((24, 32, 3), i + 1, dtype=np.uint8) for i in range(sum(scene_lengths))]
    cut_ids = {1 + sum(scene_lengths[:i]) for i in range(1, len(scene_lengths))}

    @contextmanager
    def video(*args, **kwargs):
        yield 25, iter(frames)

    class BallStub:
        metadata = {"format": CHECKPOINT_FORMAT, "base_channels": "16", "checkpoint_sha256": "test",
                    "arch": "lite", "input_size": "[32, 24]", "outputs_per_window": "3"}

        def predict(self, inputs):
            window = tuple(np.rint(inputs[0, ::3, 0, 0] * 255).astype(int))
            seen.append(window)
            heatmaps = np.zeros((1, 3, 24, 32), dtype=np.float32)
            for channel, value in enumerate(window):
                heatmaps[0, channel, 10, value:value + 2] = 1
            return heatmaps

    class TorchStub(LiteTrackNet):
        def forward(self, frames):
            maps = np.concatenate([BallStub().predict(frame[None]) for frame in frames.cpu().numpy()])
            return torch.from_numpy(40 * maps - 20)

    seen = []
    monkeypatch.setattr(analysis, "open_video", video)
    monkeypatch.setattr(analysis.CameraCuts, "update", lambda _, frame: frame[0, 0, 0] in cut_ids)
    monkeypatch.setattr(analysis, "detect_court", lambda _: None)
    weights = None
    if backend == "torch":
        weights = tmp_path / "lite.pt"
        weights.touch()
        monkeypatch.setattr(analysis, "load_model",
                            lambda *_: (TorchStub(4, (32, 24)).eval(),
                                        {"format": CHECKPOINT_FORMAT, "base_channels": 4}))
    else:
        monkeypatch.setattr(analysis, "_ball_coreml", lambda *_: BallStub())
    timings = profiling.StageTimings()
    report = analyze(AnalysisConfig(tmp_path / "clip.mp4", tmp_path, weights=weights, ball_backend=backend,
                                   device="cpu", track_players=False, trajectory_cleaning=False),
                     timings=timings)
    assert seen == expected_windows
    assert [(ball.frame, ball.position_px) for ball in report.ball] == [
        (i, (i + 1.5, 10.)) for i in range(len(frames))]
    assert timings.stages["ball_tracking"].inference_frames == len(frames)
    calls = len(expected_windows) if backend == "coreml" else (len(expected_windows) + 1) // 2
    assert timings.stages["ball_tracking"].inference_calls == calls


@pytest.mark.parametrize("options,sequential,units", [
    ({}, True, "ALL"),
    ({"ball_backend": "coreml", "coreml_compute_units": "CPU_ONLY"}, False, "CPU_ONLY"),
])
def test_full_coreml_window_order_and_backend(tmp_path, monkeypatch, options, sequential, units):
    rng = np.random.default_rng(12)
    frames = rng.integers(0, 256, (20, 48, 64, 3), dtype=np.uint8)
    scene_bounds = (0, 8, 10, len(frames))
    for index, frame in enumerate(frames):
        frame[0, 0, 0] = index
    newest = [index for begin, end in zip(scene_bounds[:-1], scene_bounds[1:], strict=True)
              for index in range(begin + 2, end)]
    expected = [
        np.concatenate([prepare_frame(frame, (32, 24)) for frame in frames[index - 2:index + 1]],
                       dtype=np.float32)[None] / 255
        for index in newest
    ]

    @contextmanager
    def video(*args, **kwargs):
        yield 25, iter(frames)

    class BallStub:
        metadata = {"tennis_engine_model": "tracknet", "format": CHECKPOINT_FORMAT,
                    "arch": "tracknet", "input_size": "[32, 24]", "base_channels": "16",
                    "checkpoint_sha256": "test", "run_kind": "training"}

        def __init__(self, path, compute_units):
            assert (path, compute_units) == (package, units)

        def predict(self, inputs):
            assert inputs.flags.c_contiguous
            np.testing.assert_array_equal(inputs, expected[len(seen)])
            seen.append(newest[len(seen)])
            heatmaps = np.zeros((1, 1, 24, 32), dtype=np.float32)
            heatmaps[0, 0, 10, 12:14] = 1
            return heatmaps

    package = tmp_path / "tracknet.mlpackage"
    package.mkdir()
    seen = []
    monkeypatch.setattr(analysis, "open_video", video)
    monkeypatch.setattr(analysis.CameraCuts, "update",
                        lambda _, frame: int(frame[0, 0, 0]) in scene_bounds[1:-1])
    monkeypatch.setattr(analysis.BackgroundMotion, "update", lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, "detect_court", lambda _: None)
    monkeypatch.setattr(analysis, "CoreMLHeatmaps", BallStub)
    timings = profiling.StageTimings()
    report = analyze(AnalysisConfig(
        tmp_path / "clip.mp4", tmp_path, ball_package=package, device="cpu",
        court=calibrate([(20, 10), (44, 10), (60, 44), (4, 44)]),
        track_players=False, trajectory_cleaning=False, sequential=sequential, **options,
    ), timings=timings)
    assert seen == newest
    assert [row.frame for row in report.ball if row.position_px is not None] == newest
    assert timings.backends["ball_tracking"] == "coreml"
    assert timings.stages["ball_tracking"].inference_calls == len(newest)


def test_concurrent_stages_overlap_and_match_sequential_report(tmp_path, monkeypatch):
    video = tmp_path / "clip.avi"
    weights = tmp_path / "court.pt"
    _clip(video)
    weights.touch()
    calibration = calibrate([(45, 14), (115, 14), (148, 82), (12, 82)])
    barrier = Barrier(3, timeout=10)
    counts = {}
    concurrent = False

    def rendezvous(stage, call_number=1):
        assert torch.is_inference_mode_enabled()
        counts[stage] = counts.get(stage, 0) + 1
        if concurrent and counts[stage] == call_number:
            barrier.wait()

    class BallStub:
        metadata = {"format": CHECKPOINT_FORMAT, "base_channels": "16", "checkpoint_sha256": "test",
                    "arch": "lite", "input_size": "[32, 24]", "outputs_per_window": "3"}

        def predict(self, _):
            rendezvous("ball")
            return np.zeros((1, 3, 24, 32), dtype=np.float32)

    def predict_court(*_):
        # The first court fit lets the worker enqueue the speculative player detection.
        rendezvous("court", 2)
        return None, None

    def detect_player(_):
        rendezvous("player")
        return [Detection((64., 23., 94., 48.), .9)]

    monkeypatch.setattr(analysis, "_ball_coreml", lambda *_: BallStub())
    monkeypatch.setattr(analysis, "load_court_model", lambda *_: (object(), {}))
    monkeypatch.setattr(analysis, "predict_keypoints", predict_court)
    monkeypatch.setattr(analysis, "fit_keypoints", lambda *_: CourtFit(calibration, 12, 12, 0.))
    monkeypatch.setattr(analysis, "_detector", lambda *_: SimpleNamespace(backend="torchvision", detect=detect_player))
    config = AnalysisConfig(video, tmp_path / "serial", court_weights=weights, device="cpu")
    serial = analyze(replace(config, sequential=True))
    concurrent = True
    counts.clear()
    timings = profiling.StageTimings()
    parallel = analyze(replace(config, out=tmp_path / "parallel"), timings=timings)
    assert counts["court"] >= 2 and counts["ball"] and counts["player"]
    assert parallel.model_dump() == serial.model_dump()
    assert timings.stages["ball_tracking"].inference_frames == 11
    assert all(timings.stages[name].seconds > 0 for name in ("court", "players", "ball_tracking"))


def test_worker_frames_do_not_add_to_the_callers_wall_time():
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep

    timings = profiling.StageTimings()

    def crop(_):
        sleep(.05)
        timings.record_inference("players_far", 1, processed=True)

    with timings.measure("players_far"), ThreadPoolExecutor(4) as pool:
        list(pool.map(crop, range(4)))
    entry = timings.stages["players_far"]
    assert entry.frames == entry.inference_frames == 4
    assert entry.seconds < .15
