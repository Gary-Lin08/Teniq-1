import json

import cv2
import numpy as np
import torch

import tennis_engine.analysis as analysis
from tennis_engine.analysis import AnalysisConfig, analyze
from tennis_engine.court import calibrate
from tennis_engine.players import ensure_detector_weights


def test_detector_download_is_quiet_hash_checked_and_cached(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, dst, hash_prefix=None, progress=True):
        calls.append((url, hash_prefix, progress))
        with open(dst, "wb") as fh:
            fh.write(b"weights")

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    path = ensure_detector_weights()
    assert path.read_bytes() == b"weights"
    assert path.parent == tmp_path / "checkpoints"
    assert calls == [(calls[0][0], "fb6a3cc7", False)]
    assert calls[0][0].endswith("/" + path.name)

    ensure_detector_weights()
    assert len(calls) == 1


def _video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    try:
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    finally:
        writer.release()


def test_download_detector_fetches_weights_while_loading_models(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    _video(video)
    stages, fetched_during = [], []
    monkeypatch.setattr(analysis, "ensure_detector_weights", lambda: fetched_during.append(stages[-1]))
    monkeypatch.setattr(analysis, "_detector", lambda config, warnings, reference: None)
    analyze(AnalysisConfig(
        video=video, out=tmp_path / "out", device="cpu", download_detector=True,
        court=calibrate([(48, 28), (112, 28), (146, 98), (14, 98)], "doubles"),
        progress=lambda stage, fraction: stages.append(stage),
    ))
    assert fetched_during == ["loading_models"]
    assert json.loads((tmp_path / "out" / "analysis.json").read_text())["video"]["frames"] == 4


def test_detector_is_not_fetched_without_the_flag(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    _video(video)
    fetched = []
    monkeypatch.setattr(analysis, "ensure_detector_weights", lambda: fetched.append(True))
    monkeypatch.setattr(analysis, "_detector", lambda config, warnings, reference: None)
    analyze(AnalysisConfig(video=video, out=tmp_path / "out", device="cpu",
                           court=calibrate([(48, 28), (112, 28), (146, 98), (14, 98)], "doubles")))
    assert fetched == []


def test_pose_download_is_quiet_hash_checked_and_cached(tmp_path, monkeypatch):
    from tennis_engine.pose import ensure_pose_weights

    calls = []

    def fake_download(url, dst, hash_prefix=None, progress=True):
        calls.append((url, hash_prefix, progress))
        with open(dst, "wb") as fh:
            fh.write(b"pose")

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    path = ensure_pose_weights()
    assert path.read_bytes() == b"pose"
    assert path.parent == tmp_path / "checkpoints"
    assert calls == [(calls[0][0], "fc266e95", False)]
    assert calls[0][0].endswith("/" + path.name)

    ensure_pose_weights()
    assert len(calls) == 1


def _ball_weights(path):
    from tennis_engine.tracknet import CHECKPOINT_FORMAT, TrackNet

    torch.save({"format": CHECKPOINT_FORMAT, "base_channels": 1, "model": TrackNet(1).state_dict()}, path)
    return path


def _run(tmp_path, monkeypatch, **options):
    video = tmp_path / "clip.mp4"
    _video(video)
    stages, fetched = [], []
    monkeypatch.setattr(analysis, "ensure_detector_weights", lambda: None)
    monkeypatch.setattr(analysis, "ensure_pose_weights", lambda: fetched.append(stages[-1]))
    monkeypatch.setattr(analysis, "_detector", lambda config, warnings, reference: None)
    analyze(AnalysisConfig(
        video=video, out=tmp_path / "out", device="cpu",
        court=calibrate([(48, 28), (112, 28), (146, 98), (14, 98)], "doubles"),
        progress=lambda stage, fraction: stages.append(stage), **options,
    ))
    return fetched


def test_download_detector_fetches_pose_weights_while_loading_models(tmp_path, monkeypatch):
    weights = _ball_weights(tmp_path / "tracknet.pt")
    assert _run(tmp_path, monkeypatch, download_detector=True, weights=weights,
                ball_backend="torch") == ["loading_models"]


def test_pose_is_not_fetched_without_a_ball_model_or_the_flag(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, download_detector=True) == []
    weights = _ball_weights(tmp_path / "tracknet.pt")
    assert _run(tmp_path, monkeypatch, weights=weights, ball_backend="torch") == []
