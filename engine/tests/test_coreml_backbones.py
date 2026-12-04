import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from tennis_engine import analysis
from tennis_engine.analysis import AnalysisConfig


class _FakeDetector:
    attached: list[Path] = []
    fail = False

    def __init__(self, device, weights_path, *, download=False, short_side=0):
        self.short_side = short_side
        self.backend = "torchvision"

    def use_coreml_backbone(self, package: Path) -> None:
        if _FakeDetector.fail:
            raise ValueError("bad package")
        _FakeDetector.attached.append(package)
        self.backend = "coreml"


@pytest.fixture
def fake_detector(monkeypatch):
    _FakeDetector.attached = []
    _FakeDetector.fail = False
    monkeypatch.setattr(analysis, "PersonDetector", _FakeDetector)
    return _FakeDetector


def test_detector_uses_a_package_exported_next_to_its_weights(tmp_path, fake_detector):
    weights = tmp_path / "detector.pth"
    config = AnalysisConfig(video=tmp_path / "v.mp4", out=tmp_path, player_weights=weights)
    warnings: list[str] = []
    assert analysis._detector(config, warnings, reference=False).backend == "torchvision"
    (tmp_path / "detector.mlpackage").mkdir()
    assert analysis._detector(config, warnings, reference=False).backend == "coreml"
    assert fake_detector.attached == [tmp_path / "detector.mlpackage"]
    assert analysis._detector(config, warnings, reference=True).backend == "torchvision"
    assert warnings == []


def test_broken_default_package_falls_back_but_an_explicit_one_fails(tmp_path, fake_detector):
    (tmp_path / "detector.mlpackage").mkdir()
    fake_detector.fail = True
    config = AnalysisConfig(video=tmp_path / "v.mp4", out=tmp_path, player_weights=tmp_path / "detector.pth")
    warnings: list[str] = []
    assert analysis._detector(config, warnings, reference=False).backend == "torchvision"
    assert "Using Torch" in warnings[0]
    explicit = AnalysisConfig(video=tmp_path / "v.mp4", out=tmp_path, player_weights=tmp_path / "detector.pth",
                              player_package=tmp_path / "detector.mlpackage")
    with pytest.raises(ValueError, match="Could not load Core ML player package"):
        analysis._detector(explicit, [], reference=False)


def _coco_weights() -> Path:
    if sys.platform != "darwin":
        pytest.skip("Core ML prediction needs macOS")
    pytest.importorskip("coremltools")
    from tennis_engine.players import detector_weights_cache

    weights = detector_weights_cache()
    if not weights.is_file():
        pytest.skip("COCO detector weights absent from the Torch cache")
    return weights


def test_coreml_backbone_matches_the_torch_backbone(tmp_path):
    from tennis_engine.coreml import export_coreml
    from tennis_engine.players import PersonDetector

    weights = _coco_weights()
    package = tmp_path / "detector.mlpackage"
    export_coreml(weights, package, kind="players", precision="float32")
    detector = PersonDetector(torch.device("cpu"), weights, short_side=480)
    reference = detector.model.backbone
    detector.use_coreml_backbone(package)
    backbone = detector.model.backbone
    generator = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        for shape in ((1, 3, 480, 864), (3, 3, 160, 384)):
            images = torch.rand(shape, generator=generator)
            expected, actual = reference(images), backbone(images)
            assert list(actual) == list(expected)
            for name in expected:
                assert actual[name].shape == expected[name].shape
                assert torch.allclose(actual[name], expected[name], atol=1e-3, rtol=1e-3)
        # Shapes outside the exported range run the original backbone.
        wide = torch.rand((1, 3, 64, 4160), generator=generator)
        assert all(torch.equal(a, b) for a, b in zip(backbone(wide).values(), reference(wide).values()))
    # Thread copies of the detector share the Core ML model.
    assert deepcopy(detector.model).backbone is backbone
    image = (np.random.default_rng(0).random((540, 960, 3)) * 255).astype(np.uint8)
    assert isinstance(detector.detect(image), list)


def test_coreml_pose_backbone_matches_the_torch_backbone(tmp_path):
    from tennis_engine.coreml import export_coreml
    from tennis_engine.pose import PoseDetector

    _coco_weights()
    weights = PoseDetector.weights_path()
    if not weights.is_file():
        pytest.skip("COCO keypoint weights absent from the Torch cache")
    package = tmp_path / "pose.mlpackage"
    export_coreml(weights, package, kind="pose", precision="float32")
    detector = PoseDetector(torch.device("cpu"))
    reference = detector.model.backbone
    detector.use_coreml_backbone(package)
    backbone = detector.model.backbone
    generator = torch.Generator().manual_seed(1)
    with torch.inference_mode():
        # Player crops resize to a 384 px short side and pad to a multiple of 32.
        for shape in ((1, 3, 640, 384), (1, 3, 384, 640)):
            images = torch.rand(shape, generator=generator)
            expected, actual = reference(images), backbone(images)
            assert list(actual) == list(expected)
            for name in expected:
                assert actual[name].shape == expected[name].shape
                assert torch.allclose(actual[name], expected[name], atol=1e-3, rtol=1e-3)
    assert detector.backend == "coreml"
    image = (np.random.default_rng(1).random((360, 200, 3)) * 255).astype(np.uint8)
    detector.detect(image, (40., 60., 160., 300.))
