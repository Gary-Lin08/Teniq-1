import hashlib
import io
import json
import urllib.request

import cv2
import numpy as np
import pytest
import torch

import tennis_engine.analysis as analysis
import tennis_engine.weights_download as weights_download
from tennis_engine.analysis import AnalysisConfig, analyze
from tennis_engine.court import calibrate
from tennis_engine.players import detector_url
from tennis_engine.pose import PoseDetector, pose_url
from tennis_engine.weights_download import ensure_weights


class FakeServer:
    def __init__(self, files):
        self.files, self.requests = files, []

    def __call__(self, request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        method = "GET" if isinstance(request, str) else request.get_method()
        self.requests.append((method, url))
        body = self.files[url]
        response = io.BytesIO(b"" if method == "HEAD" else body)
        response.headers = {"Content-Length": str(len(body))}
        return response


def _url(name, body, *, good=True):
    digest = hashlib.sha256(body if good else b"other").hexdigest()[:8]
    return f"https://example.invalid/models/{name}-{digest}.pth"


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(weights_download, "CHUNK", 1000)
    fake = FakeServer({})
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def test_downloads_report_one_byte_fraction_and_are_cached(tmp_path, server):
    small, large = b"a" * 1000, b"b" * 3000
    urls = [_url("detector", small), _url("pose", large)]
    server.files.update(zip(urls, (small, large)))
    fractions = []
    paths = ensure_weights(urls, fractions.append)
    assert [path.read_bytes() for path in paths] == [small, large]
    assert all(path.parent == tmp_path / "checkpoints" for path in paths)
    assert fractions == [0., .25, .5, .75, 1.]
    assert list((tmp_path / "checkpoints").glob("*.partial")) == []

    count = len(server.requests)
    assert ensure_weights(urls, fractions.append) == paths
    assert len(server.requests) == count and len(fractions) == 5


def test_hash_mismatch_keeps_nothing(tmp_path, server):
    body = b"c" * 1500
    url = _url("pose", body, good=False)
    server.files[url] = body
    with pytest.raises(RuntimeError, match="hash prefix"):
        ensure_weights([url])
    assert list((tmp_path / "checkpoints").iterdir()) == []


def test_official_urls_and_cache_paths():
    assert detector_url().endswith("/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth")
    assert pose_url().endswith("/keypointrcnn_resnet50_fpn_coco-fc266e95.pth")
    assert PoseDetector.weights_path().name == "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"


def _video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    try:
        for _ in range(4):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    finally:
        writer.release()


def _ball_weights(path):
    from tennis_engine.tracknet import CHECKPOINT_FORMAT, TrackNet

    torch.save({"format": CHECKPOINT_FORMAT, "base_channels": 1, "model": TrackNet(1).state_dict()}, path)
    return path


def _run(tmp_path, monkeypatch, **options):
    video = tmp_path / "clip.mp4"
    _video(video)
    progress, calls = [], []

    def fetch(urls, report):
        calls.append((list(urls), progress[-1]))
        report(.5)

    monkeypatch.setattr(analysis, "ensure_weights", fetch)
    monkeypatch.setattr(analysis, "_detector", lambda config, warnings, reference: None)
    analyze(AnalysisConfig(
        video=video, out=tmp_path / "out", device="cpu",
        court=calibrate([(48, 28), (112, 28), (146, 98), (14, 98)], "doubles"),
        progress=lambda stage, fraction: progress.append((stage, fraction)), **options,
    ))
    if calls:
        assert ("loading_models", .5) in progress
    assert json.loads((tmp_path / "out" / "analysis.json").read_text())["video"]["frames"] == 4
    return [(urls, stage) for urls, (stage, _) in calls]


def test_download_detector_fetches_both_models_while_loading(tmp_path, monkeypatch):
    weights = _ball_weights(tmp_path / "tracknet.pt")
    assert _run(tmp_path, monkeypatch, download_detector=True, weights=weights, ball_backend="torch") == [
        ([detector_url(), pose_url()], "loading_models")]


def test_pose_is_skipped_without_a_ball_model(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, download_detector=True) == [([detector_url()], "loading_models")]


def test_nothing_is_fetched_without_the_flag(tmp_path, monkeypatch):
    weights = _ball_weights(tmp_path / "tracknet.pt")
    assert _run(tmp_path, monkeypatch, weights=weights, ball_backend="torch") == []
