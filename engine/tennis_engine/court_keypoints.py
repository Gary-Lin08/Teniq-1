"""Single-frame court keypoints and robust court-to-image fitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from .court import COURT_KEYPOINTS, Calibration, calibrate, project_points
from .tracknet import INPUT_SIZE, model_input, prepare_frame

COURT_FORMAT = "tennis-engine.court.v1"
HEATMAP_SIZE = (160, 90)
KEYPOINT_CONFIDENCE = .35
WORLD = np.asarray(COURT_KEYPOINTS, dtype=np.float64)


class CourtKeypointNet(nn.Module):
    """RGB input at 640×360, with output heatmaps at stride four."""

    def __init__(self, width: int = 16) -> None:
        super().__init__()
        coordinates = torch.meshgrid(torch.linspace(-1, 1, INPUT_SIZE[1]),
                                     torch.linspace(-1, 1, INPUT_SIZE[0]), indexing="ij")
        self.register_buffer("coordinates", torch.stack(coordinates)[None], persistent=False)
        self.stem = self._stage(5, width)
        self.local = self._stage(width, 2 * width)
        self.middle = self._stage(2 * width, 3 * width)
        self.deep = nn.Sequential(
            self._stage(3 * width, 4 * width),
            self._stage(4 * width, 4 * width),
            nn.Conv2d(4 * width, 4 * width, 3, padding=2, dilation=2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(6 * width, 2 * width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * width, len(COURT_KEYPOINTS), 1),
        )
        nn.init.constant_(self.head[-1].bias, -4)

    @staticmethod
    def _stage(inputs: int, outputs: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=2, padding=1),
                             nn.BatchNorm2d(outputs), nn.ReLU())

    def forward(self, images: Tensor) -> Tensor:
        local = self.local(self.stem(torch.cat((images, self.coordinates.expand(len(images), -1, -1, -1)), dim=1)))
        deep = self.deep(self.middle(local))
        context = nn.functional.interpolate(deep, size=local.shape[-2:], mode="nearest")
        return self.head(torch.cat((local, context), dim=1))


@dataclass(frozen=True)
class CourtFit:
    calibration: Calibration
    inliers: int
    confident_points: int
    rms_px: float


def decode_keypoints(heatmaps: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Decode channel peaks with local subpixel centroids in source pixels."""
    _, height, width = heatmaps.shape
    coordinates, confidence = [], []
    for channel in heatmaps:
        y, x = np.unravel_index(np.argmax(channel), channel.shape)
        x0, y0 = max(0, x - 1), max(0, y - 1)
        patch = channel[y0:y + 2, x0:x + 2]
        weights = np.maximum(patch - channel[y, x] * .5, 0)
        yy, xx = np.indices(patch.shape)
        mass = float(weights.sum())
        if mass:
            px = x0 + float((xx * weights).sum()) / mass
            py = y0 + float((yy * weights).sum()) / mass
        else:
            px, py = x, y
        coordinates.append((px * size[0] / width, py * size[1] / height))
        confidence.append(float(channel[y, x]))
    return np.asarray(coordinates), np.asarray(confidence)


def fit_keypoints(points: np.ndarray, confidence: np.ndarray, size: tuple[int, int],
                  *, minimum_confidence: float = KEYPOINT_CONFIDENCE) -> CourtFit | None:
    """Estimate a ground-plane transform with RANSAC in image pixel units."""
    width, height = size
    mask = ((confidence >= minimum_confidence) & np.isfinite(points).all(axis=1)
            & (points >= 0).all(axis=1) & (points < [width, height]).all(axis=1))
    world, image = WORLD[mask], points[mask]
    if len(world) < 4:
        return None
    tolerance = 8 * np.hypot(width, height) / np.hypot(1280, 720)
    matrix, selected = cv2.findHomography(world, image, cv2.RANSAC, tolerance)
    if matrix is None or selected is None:
        return None
    inliers = selected.ravel().astype(bool)
    n = int(inliers.sum())
    if n < 4 or 2 * n < len(world):
        return None
    # Reject narrow support and horizon crossings before extrapolating outer corners.
    if cv2.contourArea(cv2.convexHull(world[inliers].astype(np.float32))) < 15:
        return None
    corners_world = WORLD[:4]
    scale = np.column_stack((corners_world, np.ones(4))) @ matrix[2]
    if not (np.all(scale > 0) or np.all(scale < 0)):
        return None
    corners = project_points(corners_world, matrix)
    if not np.isfinite(corners).all() or np.any(np.abs(corners / [width, height]) > 4):
        return None
    top, bottom = (np.linalg.norm(corners[i] - corners[j]) for i, j in ((0, 1), (2, 3)))
    depth = np.linalg.norm(corners[:2].mean(axis=0) - corners[2:].mean(axis=0))
    if (min(top, bottom) < .06 * width or depth < .07 * height
            or not .45 <= bottom / top <= 5 or not .08 <= depth / max(top, bottom) <= 2):
        return None
    error = project_points(world[inliers], matrix) - image[inliers]
    rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
    if not np.isfinite(rms) or rms > tolerance * .75:
        return None
    try:
        calibration = calibrate(corners, source="learned")
    except (ValueError, np.linalg.LinAlgError):
        return None
    return CourtFit(calibration, n, len(world), rms)


def load_court_model(path: Path | BinaryIO, device: torch.device) -> tuple[CourtKeypointNet, dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != COURT_FORMAT:
        raise ValueError("Expected a native tennis-engine court checkpoint")
    model = CourtKeypointNet(state["base_channels"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


@torch.inference_mode()
def predict_keypoints(model: CourtKeypointNet, frame: np.ndarray,
                      device: torch.device, *, prepared: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    image = torch.from_numpy(prepare_frame(frame) if prepared is None else prepared).unsqueeze(0)
    heatmaps = model(model_input(image, device)).sigmoid()[0].cpu().numpy()
    return decode_keypoints(heatmaps, frame.shape[:2][::-1])
