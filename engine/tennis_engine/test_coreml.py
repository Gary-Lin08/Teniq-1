"""Compare native and exported TrackNet probability heatmaps."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import analysis
from .analysis import AnalysisConfig
from .cli import build_parser
from .coreml import CoreMLHeatmaps, ball_geometry, export_coreml, heatmap_parity, write_compute_plan
from .test_profiling import _checkpoint
from .tracknet import CHECKPOINT_FORMAT, INPUT_SIZE, create_model, load_model


def test_heatmap_parity_reports_absolute_difference_and_peak_displacement():
    reference = np.zeros((2, 1, 3, 4), dtype=np.float32)
    candidate = np.zeros_like(reference)
    reference[:, 0, 1, 1] = 1
    candidate[0, 0, 1, 2] = 1
    candidate[1, 0, 2, 2] = 1
    assert heatmap_parity(reference, candidate) == {
        "heatmaps": 2, "max_heatmap_difference": 1, "max_argmax_distance_px": np.sqrt(2),
        "identical_argmaxes": 0, "argmaxes_within_one_px": 1,
    }
    with pytest.raises(ValueError):
        heatmap_parity(reference, candidate[0])


@pytest.mark.parametrize("precision", ["float16", "mixed"])
def test_coreml_export_and_cpu_parity(tmp_path, precision):
    pytest.importorskip("coremltools")
    checkpoint = tmp_path / "tracknet.pt"
    package = tmp_path / "tracknet.mlpackage"
    _checkpoint(checkpoint)
    export_coreml(checkpoint, package, precision=precision)
    assert (package / "Manifest.json").is_file()
    try:
        backend = CoreMLHeatmaps(package, "CPU_ONLY")
    except (OSError, RuntimeError) as exc:
        pytest.skip(f"Core ML prediction unavailable: {exc}")

    assert backend.metadata["tennis_engine_model"] == "tracknet"
    assert backend.metadata["compute_precision"] == precision
    model, _ = load_model(checkpoint, torch.device("cpu"))
    sample = torch.zeros((1, 9, *INPUT_SIZE[::-1]))
    sample[0, 6, 81, 133] = .8
    with torch.inference_mode():
        reference = model(sample).sigmoid().numpy()
    actual = backend.predict(sample.numpy())
    result = heatmap_parity(reference, actual)
    assert result["max_heatmap_difference"] <= .002
    assert result["max_argmax_distance_px"] <= 1


def test_coreml_auto_falls_back_when_the_package_cannot_load(tmp_path, monkeypatch):
    package = tmp_path / "tracknet.mlpackage"
    package.mkdir()

    def unavailable(*_):
        raise RuntimeError("test runtime unavailable")

    monkeypatch.setattr(analysis, "CoreMLHeatmaps", unavailable)
    warnings = []
    config = AnalysisConfig(tmp_path / "clip.mp4", tmp_path, ball_package=package)
    assert analysis._ball_coreml(config, warnings) is None
    assert len(warnings) == 1 and "Using Torch" in warnings[0]
    required = AnalysisConfig(tmp_path / "clip.mp4", tmp_path, ball_package=package, ball_backend="coreml")
    with pytest.raises(ValueError, match="test runtime unavailable"):
        analysis._ball_coreml(required, [])


def test_experimental_package_requires_backend_and_explicit_path(tmp_path, monkeypatch):
    weights = tmp_path / "tracknet.pt"
    weights.write_bytes(b"checkpoint")
    package = weights.with_suffix(".mlpackage")
    package.mkdir()
    model = SimpleNamespace(metadata={
        "tennis_engine_model": "tracknet", "format": CHECKPOINT_FORMAT, "base_channels": "64",
        "checkpoint_sha256": sha256(b"checkpoint").hexdigest(), "tracknet_experiment": "split",
    })

    def load(path, units):
        assert path == package
        assert units == "CPU_AND_NE"
        return model

    monkeypatch.setattr(analysis, "CoreMLHeatmaps", load)
    config = dict(video=tmp_path / "clip.mp4", out=tmp_path, weights=weights, coreml_compute_units="CPU_AND_NE")
    warnings = []
    assert analysis._ball_coreml(AnalysisConfig(**config), warnings) is None
    assert "coreml-experimental" in warnings[0]
    with pytest.raises(ValueError, match="coreml-experimental"):
        analysis._ball_coreml(AnalysisConfig(**config, ball_backend="coreml", ball_package=package), [])
    with pytest.raises(ValueError, match="requires --ball-package"):
        analysis._ball_coreml(AnalysisConfig(**config, ball_backend="coreml-experimental"), [])

    args = build_parser().parse_args(["analyze", str(config["video"]), "--out", str(tmp_path),
                                      "--ball-backend", "coreml-experimental", "--ball-package", str(package)])
    selected = AnalysisConfig(**config, ball_backend=args.ball_backend, ball_package=args.ball_package)
    assert analysis._ball_coreml(selected, []) is model
    model.metadata.pop("tracknet_experiment")
    with pytest.raises(ValueError, match="marked as an experimental"):
        analysis._ball_coreml(selected, [])


def test_lite_coreml_export_has_fp16_io_and_geometry(tmp_path):
    ct = pytest.importorskip("coremltools")
    checkpoint = tmp_path / "lite.pt"
    package = tmp_path / "lite.mlpackage"
    model = create_model("lite", 4, (48, 32))
    torch.save({"format": CHECKPOINT_FORMAT, "arch": "lite", "base_channels": 4, "input_size": (48, 32),
                "outputs_per_window": 3, "model": model.state_dict()}, checkpoint)
    export_coreml(checkpoint, package)
    exported = ct.models.MLModel(str(package), skip_model_load=True)
    assert ball_geometry(exported.user_defined_metadata) == ((48, 32), 3)
    spec = exported.get_spec()
    float16 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    assert list(spec.description.input[0].type.multiArrayType.shape) == [1, 9, 32, 48]
    assert list(spec.description.output[0].type.multiArrayType.shape) == [1, 3, 32, 48]
    assert spec.description.input[0].type.multiArrayType.dataType == float16
    assert spec.description.output[0].type.multiArrayType.dataType == float16


def test_compute_plan_serializes_per_operation_devices(tmp_path, monkeypatch):
    ct = pytest.importorskip("coremltools")
    compute_plan = pytest.importorskip("coremltools.models.compute_plan")

    package = tmp_path / "lite.mlpackage"
    package.mkdir()
    out = tmp_path / "plan.json"
    cpu = type("MLCPUComputeDevice", (), {})()
    ane = type("MLNeuralEngineComputeDevice", (), {})()
    op = SimpleNamespace(operator_name="conv", outputs=[SimpleNamespace(name="output")], blocks=[])
    block = SimpleNamespace(operations=[op])
    plan = SimpleNamespace(model_structure=SimpleNamespace(program=SimpleNamespace(functions={
        "main": SimpleNamespace(block=block)})))
    plan.get_compute_device_usage_for_mlprogram_operation = lambda _: SimpleNamespace(
        preferred_compute_device=ane, supported_compute_devices=[cpu, ane])
    plan.get_estimated_cost_for_mlprogram_operation = lambda _: SimpleNamespace(weight=.95)
    monkeypatch.setattr(ct.models.utils, "compile_model", lambda _, dest: dest)
    monkeypatch.setattr(compute_plan.MLComputePlan, "load_from_path", lambda *args: plan)
    report = write_compute_plan(package, out)
    assert report["preferred_device_counts"] == {"NeuralEngine": 1}
    assert report["operations"] == [
        {"path": ["main", 0], "operator": "conv", "outputs": ["output"], "preferred_device": "NeuralEngine",
         "supported_devices": ["CPU", "NeuralEngine"], "estimated_cost_weight": .95}]
    assert out.is_file()

    child = plan.model_structure
    plan.model_structure = SimpleNamespace(
        program=None, pipeline=SimpleNamespace(sub_models=[("encoder", child), ("decoder", child)]))
    pipeline = write_compute_plan(package, out)
    assert pipeline["preferred_device_counts"] == {"NeuralEngine": 2}
    assert [row["path"] for row in pipeline["operations"]] == [
        ["pipeline", 0, "main", 0], ["pipeline", 1, "main", 0]]
