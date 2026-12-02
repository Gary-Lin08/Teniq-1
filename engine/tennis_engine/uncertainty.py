"""Fit and load per-axis TrackNet pixel uncertainty on validation detections."""

import json
from math import hypot
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cv2
import numpy as np
import torch
from pydantic import Field, model_validator

from .ball import BallPoint
from .benchmark_report import run_metadata
from .dataset import LABEL_SIZE, GameSplit, clip_manifest, list_clips
from .event_dataset import tracknet_predictions
from .schema import EngineModel
from .tracknet import resolve_device


class SigmaKnot(EngineModel):
    confidence: float = Field(ge=0, le=1)
    sigma_px: float = Field(ge=0)


class BallSigmaCalibration(EngineModel):
    schema_version: Literal["tennis-engine.ball-sigma.v1"]
    fit: list[SigmaKnot]
    tracknet_sha256: str | None = None
    smoke: bool = False
    predictor: Literal["confidence", "trajectory_quality"] = "confidence"
    min_quality: float = Field(default=0., ge=0, le=1)
    residual_weight: float = Field(default=0., ge=0)
    interval_scale: float = Field(default=1., gt=0)
    frame_size_px: tuple[Literal[1280], Literal[720]] = LABEL_SIZE
    model_config = {"extra": "ignore"}  # Bins and run provenance are not needed at inference.

    @model_validator(mode="after")
    def monotone(self) -> "BallSigmaCalibration":
        if any(a.confidence >= b.confidence or a.sigma_px < b.sigma_px for a, b in zip(self.fit, self.fit[1:])):
            raise ValueError("Ball sigma fit requires increasing confidence and nonincreasing sigma")
        return self

    @classmethod
    def load(cls, path: Path) -> "BallSigmaCalibration":
        return cls.model_validate_json(path.read_bytes())

    def sigma_at(self, confidence: float) -> float | None:
        if self.fit:
            return float(np.interp(confidence, [k.confidence for k in self.fit], [k.sigma_px for k in self.fit]))
        return None


    def observation_sigma(self, point: BallPoint, pixel_scale: float) -> float | None:
        if point.interpolated or point.confidence is None:
            return None
        if self.predictor == "confidence":
            return self.sigma_at(point.confidence)
        if point.quality is None or point.quality < self.min_quality:
            return None
        sigma = self.sigma_at(point.quality)
        if sigma is None:
            return None
        residual = (point.residual_px or 0.) / pixel_scale
        return hypot(sigma, self.residual_weight * residual)


def fit_quality_sigma(
    observations: Sequence[tuple[BallPoint, tuple[float, float]]], *, tracknet_sha256: str,
) -> BallSigmaCalibration:
    """Estimate a robust core scale by quality; calibrate tail coverage separately."""
    quality, residual, errors = [], [], []
    for point, truth in observations:
        if point.quality is not None and not point.interpolated:
            quality.append(point.quality)
            residual.append(point.residual_px or 0.)
            errors.append(np.asarray(point.xy) - truth)
    if not errors:
        raise ValueError("Quality sigma fitting requires labelled observed points")
    quality, residual, errors = np.asarray(quality), np.asarray(residual), np.asarray(errors)
    weight = .20
    groups = np.digitize(quality, [.35, .45, .55, .65, .72, .77, .82])
    knots = []
    for group in np.unique(groups):
        use = groups == group
        if use.sum() < 30:
            continue
        # The line-level calibration accounts for tails, including localization error.
        sigma = float(np.quantile(np.abs(errors[use]).ravel(), .90) / 1.645)
        sigma = max(1.25, np.sqrt(max(0., sigma**2 - (weight * np.median(residual[use]))**2)))
        knots.append(SigmaKnot(confidence=float(np.mean(quality[use])), sigma_px=sigma))
    for a, b in reversed(list(zip(knots, knots[1:]))):
        a.sigma_px = max(a.sigma_px, b.sigma_px)
    if not knots:
        raise ValueError("Quality sigma fitting requires at least 30 observations in a quality bin")
    return BallSigmaCalibration(schema_version="tennis-engine.ball-sigma.v1", fit=knots,
                                tracknet_sha256=tracknet_sha256, predictor="trajectory_quality",
                                residual_weight=weight)


def fit_ball_sigma(confidences: np.ndarray, errors_px: np.ndarray, *, bins: int = 10) -> dict:
    """Pool adjacent violating bins by count, then interpolate the per-axis RMS knots."""
    confidences, errors_px = np.asarray(confidences), np.asarray(errors_px)
    if (bins < 1 or confidences.ndim != 1 or errors_px.shape != (len(confidences), 2)
            or not np.isfinite(errors_px).all() or not ((0 <= confidences) & (confidences <= 1)).all()):
        raise ValueError("Expected aligned finite xy errors and confidence in [0, 1]")
    edges = np.linspace(0, 1, bins + 1)
    indices = np.clip(np.searchsorted(edges, confidences, side="right") - 1, 0, bins - 1)
    squared_errors = np.mean(errors_px**2, axis=1)
    rows, occupied, pools = [], [], []
    for index in range(bins):
        selected = indices == index
        count = int(selected.sum())
        total = float(squared_errors[selected].sum())
        center = float(confidences[selected].mean()) if count else None
        rows.append({"confidence_range": edges[index:index + 2].tolist(), "count": count,
                     "mean_confidence": center, "rms_per_axis_px": (total / count)**.5 if count else None})
        if not count:
            continue
        occupied.append(center)
        pools.append((count, total, 1))
        while len(pools) > 1 and pools[-2][1] / pools[-2][0] < pools[-1][1] / pools[-1][0]:
            right, left = pools.pop(), pools.pop()
            pools.append(tuple(a + b for a, b in zip(left, right)))
    sigmas = [(total / count)**.5 for count, total, width in pools for _ in range(width)]
    return {"bins": rows, "fit": [SigmaKnot(confidence=c, sigma_px=s).model_dump()
                                  for c, s in zip(occupied, sigmas)]}


def write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def inference_device(choice: str) -> torch.device:
    device = resolve_device(choice)
    cv2.setNumThreads(1)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def calibrate_uncertainty(data: Path, weights: Path, out: Path, *, device_choice: str = "auto",
                          batch: int = 2, max_clips: int | None = None, bins: int = 10) -> dict:
    if batch < 1 or bins < 1 or (max_clips is not None and max_clips < 1):
        raise ValueError("Batch, bin count and any clip limit must be positive")
    device = inference_device(device_choice)
    split = GameSplit()
    clips = list_clips(data, split.validation)[:max_clips]
    predictions, fingerprint, bounded = tracknet_predictions(clips, weights, split, device, batch=batch,
                                                             held_out=False)
    confidences, errors = [], []
    visible = eligible = detected = 0
    for track in predictions:
        start = track.clip.labels[0].frame
        for label in track.clip.labels:
            index = label.frame - start
            if not track.eligible[index]:
                continue
            eligible += 1
            prediction = track.points[index]
            detected += prediction is not None
            if label.point is None:
                continue
            visible += 1
            if prediction is not None and prediction.confidence is not None:
                confidences.append(prediction.confidence)
                errors.append(np.asarray(prediction.xy) - label.point)
    fitted = fit_ball_sigma(np.asarray(confidences), np.asarray(errors).reshape(-1, 2), bins=bins)
    report = {
        "schema_version": "tennis-engine.ball-sigma.v1", **run_metadata("TrackNet tennis dataset"),
        "split": "validation", "game_split": split.to_dict(), "games_evaluated": sorted({c.game for c in clips}),
        "tracknet_sha256": fingerprint, "frame_size_px": LABEL_SIZE, "device": str(device),
        "smoke": bounded or max_clips is not None, "clip_label_sha256": clip_manifest(clips),
        "counts": {"eligible_frames": eligible, "visible_labels": visible, "decoded_detections": detected,
                   "paired_observations": len(errors)},
        "fit_method": "count_weighted_isotonic_per_axis_mse_with_linear_sigma_interpolation",
        "reason": None if fitted["fit"] else "no_visible_labels_with_decoded_detections", **fitted,
    }
    write_json(out, report)
    return report
