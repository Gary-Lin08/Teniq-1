"""Offline export and fixed-shape Core ML inference for the learned heatmaps."""

import json
import warnings
from collections import Counter
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .tracknet import ARCHITECTURES, INPUT_SIZE, LITE_INPUT_SIZE, load_model, optimize_for_analysis

COMPUTE_UNITS = ("ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE")


def _coremltools():
    import coremltools as ct

    return ct


def ball_geometry(metadata: Mapping[str, str]) -> tuple[tuple[int, int], int]:
    arch = metadata.get("arch", "tracknet")
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown TrackNet architecture: {arch}")
    default_size, expected_outputs = (LITE_INPUT_SIZE, 3) if arch == "lite" else (INPUT_SIZE, 1)
    size = json.loads(metadata["input_size"]) if "input_size" in metadata else default_size
    outputs = int(metadata.get("outputs_per_window", expected_outputs))
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int or value < 8 or value % 8 for value in size)):
        raise ValueError("Invalid Core ML TrackNet input size")
    if outputs != expected_outputs:
        raise ValueError("Unexpected Core ML TrackNet output count")
    return (size[0], size[1]), outputs


class CoreMLWindow:
    """Reuse each normalized RGB frame in three contiguous, chronological windows."""

    def __init__(self, input_size: tuple[int, int]) -> None:
        self._frames = np.empty((5, 3, *input_size[::-1]), dtype=np.float32)
        self.clear()

    def clear(self) -> None:
        self.count = 0
        self._next = 0

    def append(self, rgb: np.ndarray) -> None:
        slot = self._next
        np.divide(rgb, 255, dtype=np.float32, out=self._frames[slot])
        # Mirror the first two slots so a window never crosses the end of storage.
        if slot < 2:
            self._frames[slot + 3] = self._frames[slot]
        self._next = (slot + 1) % 3
        self.count = min(self.count + 1, 3)

    def inputs(self) -> np.ndarray:
        """Borrow a batch-one view until the next append, padding a short Lite window."""
        if self.count == 0:
            raise ValueError("Core ML input requires at least one RGB frame")
        if self.count < 3:
            self._frames[self.count:3] = self._frames[self.count - 1]
            start = 0
        else:
            start = self._next
        return self._frames[start:start + 3].reshape(1, 9, *self._frames.shape[-2:])


class CoreMLHeatmaps:
    """Read normalized RGB input as NCHW float32 and return probability heatmaps."""

    def __init__(self, path: Path, compute_units: str = "ALL") -> None:
        ct = _coremltools()
        if compute_units not in COMPUTE_UNITS:
            raise ValueError(f"Unknown Core ML compute units: {compute_units}")
        try:
            self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit[compute_units])
            self.model.get_compiled_model_path()
        except Exception as exc:  # coremltools raises a bare Exception if its runtime proxy is missing.
            raise RuntimeError(f"Core ML prediction runtime unavailable: {exc}") from exc
        self.metadata = self.model.user_defined_metadata

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return self.model.predict({"frames": np.ascontiguousarray(inputs, dtype=np.float32)})["heatmaps"]


class _Probabilities(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.model(frames).sigmoid()


def _tracknet_mixed_precision(ct):
    from coremltools.converters.mil.mil.scope import ScopeSource

    converted_convolutions = set()

    def half_precision(op):
        scope = op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_NAME, [])
        # The deepest encoder block and the first decoder convolution tolerate FP16.
        use_half = scope[:3] in (["model", "encoder", "6"], ["model", "decoder", "0"])
        use_half |= scope[:4] in (["model", "decoder", "1", "0"], ["model", "decoder", "1", "2"])
        if use_half and op.op_type == "conv":
            converted_convolutions.add(op.name)
        return use_half

    return ct.transform.FP16ComputePrecision(op_selector=half_precision), converted_convolutions


@torch.inference_mode()
def export_coreml(weights: Path, out: Path, *, kind: str = "tracknet", precision: str = "float16") -> None:
    """Export a fixed batch-one package with the requested compute precision."""
    if out.suffix != ".mlpackage":
        raise ValueError("Core ML output must end in .mlpackage")
    ct = _coremltools()
    if precision not in ("float16", "float32", "mixed"):
        raise ValueError(f"Unknown Core ML compute precision: {precision}")
    if precision == "mixed" and kind != "tracknet":
        raise ValueError("Mixed precision is available for TrackNet")
    if kind == "players":
        if precision != "float32":
            raise ValueError("The player detector backbone keeps its detections only at float32")
        _export_player_backbone(ct, weights, out)
        return
    input_size = INPUT_SIZE
    io_dtype = np.float32
    with weights.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        if kind == "tracknet":
            model, metadata = load_model(source, torch.device("cpu"))
            optimize_for_analysis(model)
            input_size = model.input_size
            if model.arch == "lite":
                if precision == "mixed":
                    raise ValueError("Mixed precision is available for the full TrackNet architecture")
                if precision == "float16":
                    io_dtype = np.float16
            metadata = {**metadata, "arch": model.arch, "input_size": json.dumps(input_size),
                        "outputs_per_window": model.outputs_per_window}
            channels = 9
        elif kind == "court":
            from .court_keypoints import load_court_model

            model, metadata = load_court_model(source, torch.device("cpu"))
            channels = 3
        else:
            raise ValueError(f"Unknown Core ML model kind: {kind}")
    shape = (1, channels, *input_size[::-1])
    traced = torch.jit.trace(_Probabilities(model).eval(), torch.zeros(shape), check_trace=False)
    if precision == "mixed":
        compute_precision, half_convolutions = _tracknet_mixed_precision(ct)
    else:
        compute_precision = ct.precision[precision.upper()]
    converted = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS13,
        inputs=[ct.TensorType(name="frames", shape=shape, dtype=io_dtype)],
        outputs=[ct.TensorType(name="heatmaps", dtype=io_dtype)],
        compute_precision=compute_precision, skip_model_load=True,
    )
    if precision == "mixed" and len(half_convolutions) != 4:
        raise RuntimeError("Core ML conversion did not find the four TrackNet convolutions selected for FP16")
    converted.user_defined_metadata["checkpoint_sha256"] = checksum
    converted.user_defined_metadata["tennis_engine_model"] = kind
    converted.user_defined_metadata["compute_precision"] = precision
    for key in ("format", "base_channels", "steps", "run_kind", "arch", "input_size", "outputs_per_window"):
        if key in metadata:
            converted.user_defined_metadata[key] = str(metadata[key])
    out.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(out))


PLAYER_FEATURES = ("0", "1", "pool")
PLAYER_INPUT_RANGE = (32, 4096)
PLAYER_BATCH_RANGE = (1, 256)


def _export_player_backbone(ct, weights: Path, out: Path) -> None:
    """Export the COCO person detector's MobileNetV3-FPN backbone with flexible input shapes."""
    import torch.nn.functional as F
    import torchvision.ops.feature_pyramid_network as fpn
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

    with weights.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    backbone = model.backbone.eval()

    class Features(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            features = self.backbone(images)
            if tuple(features) != PLAYER_FEATURES:
                raise RuntimeError(f"Unexpected detector features: {tuple(features)}")
            return tuple(features.values())

    def same_size(tensor: torch.Tensor, size=None, **_) -> torch.Tensor:
        # Both FPN inputs of this backbone come from the last stage, so the
        # top-down resize is an identity. Core ML cannot map a resize to a
        # size read from another tensor when the input shape is flexible.
        if tuple(tensor.shape[-2:]) != tuple(size):
            raise RuntimeError("The detector FPN resizes between levels")
        return tensor

    original = fpn.F.interpolate
    fpn.F.interpolate = same_size
    try:
        with warnings.catch_warnings():
            # The shape check above is meant to run only while tracing.
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            traced = torch.jit.trace(Features().eval(), torch.zeros(1, 3, 480, 864), check_trace=False)
    finally:
        fpn.F.interpolate = original
    low, high = PLAYER_INPUT_RANGE
    shape = ct.Shape(shape=(ct.RangeDim(*PLAYER_BATCH_RANGE, default=1), 3,
                            ct.RangeDim(low, high, default=480), ct.RangeDim(low, high, default=864)))
    converted = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS13,
        inputs=[ct.TensorType(name="images", shape=shape)],
        outputs=[ct.TensorType(name=f"features_{name}") for name in PLAYER_FEATURES],
        compute_precision=ct.precision.FLOAT32, skip_model_load=True,
    )
    converted.user_defined_metadata["checkpoint_sha256"] = checksum
    converted.user_defined_metadata["tennis_engine_model"] = "players"
    converted.user_defined_metadata["compute_precision"] = "float32"
    converted.user_defined_metadata["features"] = json.dumps(PLAYER_FEATURES)
    out.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(out))


def write_compute_plan(package: Path, out: Path, *, compute_units: str = "ALL") -> dict:
    """Write Core ML's preferred and supported compute devices for each ML Program operation."""
    if package.suffix not in (".mlpackage", ".mlmodelc") or not package.is_dir():
        raise ValueError("Expected an existing Core ML .mlpackage or .mlmodelc directory")
    if out.resolve().is_relative_to(package.resolve()):
        raise ValueError("The compute plan JSON must be outside the Core ML package")
    report = {"package": str(package), "compute_units": compute_units}
    try:
        ct = _coremltools()
        from coremltools.models.compute_plan import MLComputePlan

        def device_name(device) -> str:
            return type(device).__name__.removeprefix("ML").removesuffix("ComputeDevice")

        def operations(plan, block, path):
            for index, op in enumerate(block.operations):
                op_path = [*path, index]
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                cost = plan.get_estimated_cost_for_mlprogram_operation(op)
                yield {
                    "path": op_path, "operator": op.operator_name, "outputs": [value.name for value in op.outputs],
                    "preferred_device": device_name(usage.preferred_compute_device) if usage else None,
                    "supported_devices": [device_name(device) for device in usage.supported_compute_devices] if usage else [],
                    "estimated_cost_weight": cost.weight if cost is not None else None,
                }
                for block_index, child in enumerate(op.blocks):
                    yield from operations(plan, child, [*op_path, block_index])

        with TemporaryDirectory(prefix="tennis-plan-") as scratch:
            compiled = (ct.models.utils.compile_model(str(package), str(Path(scratch) / "model.mlmodelc"))
                        if package.suffix == ".mlpackage" else str(package))
            plan = MLComputePlan.load_from_path(compiled, ct.ComputeUnit[compute_units])
            program = plan.model_structure.program
            if program is None:
                raise ValueError("The compiled model does not expose an ML Program")
            rows = [row for name, function in program.functions.items()
                    for row in operations(plan, function.block, [name])]
        report.update(status="ok", operations=rows, preferred_device_counts=dict(Counter(
            row["preferred_device"] or "unreported" for row in rows)))
    except Exception as exc:  # Core ML's native API can raise a bare Exception on unsupported hosts.
        report.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def heatmap_parity(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Compare probability error and per-map argmax distance in heatmap pixels."""
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    if (reference.shape != candidate.shape or reference.ndim < 2 or not reference.size
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError("Heatmap parity requires equal, nonempty, finite arrays")
    height, width = reference.shape[-2:]
    left = reference.reshape(-1, height * width).argmax(axis=-1)
    right = candidate.reshape(-1, height * width).argmax(axis=-1)
    distances = np.hypot(left // width - right // width, left % width - right % width)
    return {
        "heatmaps": len(distances),
        "max_heatmap_difference": float(np.max(np.abs(reference - candidate))),
        "max_argmax_distance_px": float(distances.max()),
        "identical_argmaxes": int(np.count_nonzero(distances == 0)),
        "argmaxes_within_one_px": int(np.count_nonzero(distances <= 1)),
    }
