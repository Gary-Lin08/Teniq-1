"""TrackNet-style encoder and decoder derived from Huang et al., Table II."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
import torch
from torch import Tensor, nn

INPUT_SIZE = (640, 360)  # width, height
LITE_INPUT_SIZE = (512, 288)
ARCHITECTURES = ("tracknet", "lite")
CHECKPOINT_FORMAT = "tennis-engine.tracknet.v1"


class TrackNet(nn.Module):
    """Three chronological RGB frames to one heatmap for the newest frame.

    The default follows the convolutional blocks and channel counts of Table II.
    A single heatmap logit per pixel replaces the 256-class grayscale head.
    """

    arch = "tracknet"
    outputs_per_window = 1

    def __init__(self, base_channels: int = 64, input_size: tuple[int, int] = INPUT_SIZE) -> None:
        super().__init__()
        self.input_size = _validate_geometry(base_channels, input_size)
        self.base_channels = base_channels
        c = base_channels
        self.encoder = nn.Sequential(
            self._block(9, c, 2),
            nn.MaxPool2d(2),
            self._block(c, 2 * c, 2),
            nn.MaxPool2d(2),
            self._block(2 * c, 4 * c, 3),
            nn.MaxPool2d(2),
            self._block(4 * c, 8 * c, 3),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            self._block(8 * c, 8 * c, 3),
            nn.Upsample(scale_factor=2, mode="nearest"),
            self._block(8 * c, 2 * c, 2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            self._block(2 * c, c, 2),
        )
        self.head = nn.Conv2d(c, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, -4.0)

    @staticmethod
    def _block(in_channels: int, channels: int, depth: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers.extend((
                nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ))
            in_channels = channels
        return nn.Sequential(*layers)

    def forward(self, frames: Tensor) -> Tensor:
        """Return one logit plane for the newest RGB frame."""
        _check_input(frames, self.input_size)
        return self.head(self.decoder(self.encoder(frames)))


class LiteTrackNet(nn.Module):
    """Small U-Net with additive skips and one output per chronological RGB frame."""

    arch = "lite"
    outputs_per_window = 3

    def __init__(self, base_channels: int = 16, input_size: tuple[int, int] = LITE_INPUT_SIZE) -> None:
        super().__init__()
        self.input_size = _validate_geometry(base_channels, input_size)
        self.base_channels = base_channels
        c = base_channels
        fine = max(1, c // 2)
        self.stem = self._conv(9, fine)
        self.down1 = self._conv(fine, c, stride=2)
        self.down2 = self._conv(c, 2 * c, stride=2)
        self.down3 = self._conv(2 * c, 4 * c, stride=2)
        self.bridge = nn.Sequential(*self._conv(4 * c, 4 * c), *self._conv(4 * c, 2 * c))
        self.up2 = self._conv(2 * c, c)
        self.up1 = self._conv(c, fine)
        self.refine = self._conv(fine, fine)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.head = nn.Conv2d(fine, self.outputs_per_window, kernel_size=1)
        nn.init.constant_(self.head.bias, -4.0)

    @staticmethod
    def _conv(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
                             nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))

    def forward(self, frames: Tensor) -> Tensor:
        _check_input(frames, self.input_size)
        fine = self.stem(frames)
        half = self.down1(fine)
        quarter = self.down2(half)
        coarse = self.bridge(self.down3(quarter))
        quarter = self.up2(self.upsample(coarse) + quarter)
        half = self.up1(self.upsample(quarter) + half)
        return self.head(self.refine(self.upsample(half) + fine))


BallModel = TrackNet | LiteTrackNet


def _validate_geometry(base_channels: int, input_size: tuple[int, int]) -> tuple[int, int]:
    if base_channels < 1:
        raise ValueError("base_channels must be positive")
    if len(input_size) != 2 or any(size < 8 or size % 8 for size in input_size):
        raise ValueError("Input width and height must be positive multiples of 8")
    return tuple(input_size)


def _check_input(frames: Tensor, input_size: tuple[int, int]) -> None:
    if not torch.jit.is_tracing() and (frames.ndim != 4 or tuple(frames.shape[1:]) != (9, *input_size[::-1])):
        raise ValueError(f"TrackNet expects [batch, 9, {input_size[1]}, {input_size[0]}]")


def create_model(
    arch: str = "tracknet", base_channels: int | None = None, input_size: tuple[int, int] | None = None,
) -> BallModel:
    if arch == "tracknet":
        return TrackNet(64 if base_channels is None else base_channels, INPUT_SIZE if input_size is None else input_size)
    if arch == "lite":
        return LiteTrackNet(16 if base_channels is None else base_channels,
                            LITE_INPUT_SIZE if input_size is None else input_size)
    raise ValueError(f"Unknown TrackNet architecture: {arch}")


def model_info() -> list[dict[str, Any]]:
    """Count trainable parameters and convolution FLOPs (two per multiply-accumulate)."""
    reports = []
    for arch in ARCHITECTURES:
        with torch.device("meta"):
            model = create_model(arch).eval()
            macs = 0

            def count(layer, _inputs, output):
                nonlocal macs
                macs += output.numel() * layer.weight[0].numel()

            handles = [layer.register_forward_hook(count) for layer in model.modules()
                       if isinstance(layer, nn.Conv2d)]
            model(torch.empty(1, 9, *model.input_size[::-1]))
            for handle in handles:
                handle.remove()
        reports.append({
            "arch": arch, "input_size": model.input_size, "outputs_per_window": model.outputs_per_window,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "conv_macs_per_window": macs, "conv_flops_per_window": 2 * macs,
        })
    return reports


def prepare_frame(bgr: np.ndarray, input_size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Resize a BGR frame and convert it to CHW RGB bytes."""
    resized = cv2.resize(bgr, input_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)


def stack_frames(frames_rgb: Sequence[np.ndarray]) -> Tensor:
    """Pack three resized CHW RGB frames into a uint8 tensor."""
    if len(frames_rgb) != 3:
        raise ValueError("TrackNet requires three consecutive frames")
    return torch.from_numpy(np.concatenate(frames_rgb, axis=0))


def model_input(frames: Tensor, device: torch.device) -> Tensor:
    """Transfer packed RGB bytes and normalize them to [0, 1]."""
    return frames.to(device, dtype=torch.float32, non_blocking=True).div_(255)


def optimize_for_analysis(model: BallModel) -> None:
    """Fold inference-only affine normalization and use NHWC convolution storage."""
    for layer in model.modules():
        if not isinstance(layer, nn.Sequential):
            continue
        for index in range(len(layer) - 1):
            if isinstance(layer[index], nn.Conv2d) and isinstance(layer[index + 1], nn.BatchNorm2d):
                layer[index] = torch.nn.utils.fuse_conv_bn_eval(layer[index], layer[index + 1])
                layer[index + 1] = nn.Identity()
    model.to(memory_format=torch.channels_last)


def analysis_batch(windows: Sequence[Sequence[np.ndarray]], device: torch.device) -> Tensor:
    """Pack chronological RGB windows directly into channels-last storage."""
    _, height, width = windows[0][0].shape
    batch = np.empty((len(windows), height, width, 9), dtype=np.uint8)
    for index, frames in enumerate(windows):
        np.concatenate([frame.transpose(1, 2, 0) for frame in frames], axis=2, out=batch[index])
    return model_input(torch.from_numpy(batch).permute(0, 3, 1, 2), device)


def resolve_device(choice: str) -> torch.device:
    """Select a supported device or report why an explicit choice cannot run."""
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if choice == "auto":
        choice = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available.get(choice, False):
        raise ValueError(f"Device {choice!r} is unavailable")
    return torch.device(choice)


def read_checkpoint(path: Path | BinaryIO) -> dict[str, Any]:
    """Read a native checkpoint using PyTorch's restricted weights loader."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Expected a native tennis-engine TrackNet checkpoint")
    return state


def load_model(path: Path | BinaryIO, device: torch.device) -> tuple[BallModel, dict[str, Any]]:
    """Restore architecture and weights from a native checkpoint."""
    state = read_checkpoint(path)
    model = create_model(state.get("arch", "tracknet"), int(state["base_channels"]),
                         tuple(state["input_size"]) if "input_size" in state else None)
    if state.get("outputs_per_window", model.outputs_per_window) != model.outputs_per_window:
        raise ValueError("Checkpoint output count does not match the TrackNet architecture")
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state
