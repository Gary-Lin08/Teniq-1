"""Produce and audit clip-local court pseudo-labels and train with camera warps."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from torch import Tensor
from torch.utils.data import Dataset

from .court import COURT_LINE_ENDPOINTS, Calibration, calibrate, detect_court, project_points, white_line_mask
from .court_keypoints import HEATMAP_SIZE, WORLD
from .dataset import LABEL_SIZE, Clip, FrameLabel, GameSplit, list_clips
from .tracknet import INPUT_SIZE, prepare_frame

AUDIT_FORMAT = "tennis-engine.court-audit.v1"
MAX_CORNER_DRIFT_PX = 10.0
MIN_LINE_COVERAGE = .65
MIN_INDIVIDUAL_LINE_COVERAGE = .42
MAX_REFINEMENT_SHIFT_PX = 24.
LINE_DISTANCE_PX = 4.
_LINE_POINTS = np.concatenate([np.linspace(WORLD[left], WORLD[right], 80)
                               for left, right in COURT_LINE_ENDPOINTS])


def read_image(clip: Clip, label: FrameLabel) -> np.ndarray:
    path = clip.path / label.file_name
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != LABEL_SIZE[::-1]:
        raise ValueError(f"Expected a decodable {LABEL_SIZE} image at {path}")
    return image


def evenly_sample(labels: Sequence[FrameLabel], count: int) -> list[FrameLabel]:
    indices = np.linspace(0, len(labels) - 1, min(count, len(labels)), dtype=int)
    return [labels[i] for i in indices]


def _line_distances(distance: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    projected = project_points(_LINE_POINTS, matrix)
    return map_coordinates(distance, projected.T[::-1], order=1, mode="constant", cval=40.)


def _line_agreement(distance: np.ndarray, matrix: np.ndarray) -> list[float]:
    offsets = _line_distances(distance, matrix).reshape(len(COURT_LINE_ENDPOINTS), -1)
    return (offsets <= LINE_DISTANCE_PX).mean(axis=1).tolist()


def _refine_lines(distance: np.ndarray, seed: Calibration) -> Calibration:
    """Refit each sampled frame independently against its own white-line mask."""
    initial = np.asarray(seed.corners_px).ravel()
    world = WORLD[:4].astype(np.float32)

    def residual(corners: np.ndarray) -> np.ndarray:
        matrix = cv2.getPerspectiveTransform(world, corners.reshape(4, 2).astype(np.float32))
        offsets = _line_distances(distance, matrix)
        return np.r_[offsets, .2 * (corners - initial)]

    result = least_squares(residual, initial, diff_step=.0004, loss="soft_l1", f_scale=3,
                           bounds=(initial - MAX_REFINEMENT_SHIFT_PX, initial + MAX_REFINEMENT_SHIFT_PX),
                           max_nfev=24)
    try:
        return calibrate(result.x.reshape(4, 2), source="hough")
    except (ValueError, np.linalg.LinAlgError):
        return seed


def _corner_drift(fits: Sequence[Calibration]) -> float:
    corners = np.asarray([fit.corners_px for fit in fits])
    return float(np.linalg.norm(corners[:, None] - corners[None, :], axis=-1).max())


def audit_clip(clip: Clip, samples: int) -> tuple[dict[str, Any], list[np.ndarray]]:
    labels = evenly_sample(clip.labels, samples)
    images = [read_image(clip, label) for label in labels]
    detections = [detect_court(image) for image in images]
    seeds = [fit for fit in detections if fit is not None]
    required = max(2, len(labels) // 2 + 1)
    raw_drift = _corner_drift(seeds) if len(seeds) > 1 else None
    drift = None
    consensus = None
    refinements: list[Calibration] = []
    agreement: list[list[float]] = []
    reason = "too_few_hough_detections"
    if len(seeds) >= required:
        maps = [cv2.distanceTransform(255 - white_line_mask(image), cv2.DIST_L2, cv2.DIST_MASK_3)
                for image in images]
        median = calibrate(np.median([fit.corners_px for fit in seeds], axis=0), source="hough")

        def seed_score(fit: Calibration) -> float:
            coverage = np.array([_line_agreement(distance, fit.court_to_image) for distance in maps])
            return float(coverage.mean() + .35 * coverage.min())

        seed = max([median, *seeds], key=seed_score)
        refinements = [_refine_lines(distance, seed) for distance in maps]
        drift = _corner_drift(refinements)
        consensus = calibrate(np.median([fit.corners_px for fit in refinements], axis=0), source="hough")
        agreement = [_line_agreement(distance, consensus.court_to_image) for distance in maps]
        reason = "unstable_corners" if drift > MAX_CORNER_DRIFT_PX else "insufficient_white_line_coverage"
    coverage = [float(np.mean(row)) for row in agreement]
    accepted = bool(consensus is not None and drift is not None and drift <= MAX_CORNER_DRIFT_PX
                    and min(coverage) >= MIN_LINE_COVERAGE
                    and min(map(min, agreement)) >= MIN_INDIVIDUAL_LINE_COVERAGE)
    projected = project_points(WORLD, consensus.court_to_image) if consensus is not None else None
    return {
        "format": AUDIT_FORMAT, "clip": clip.key, "label_sha256": clip.label_sha256,
        "accepted": accepted, "reason": None if accepted else reason, "max_corner_drift_px": drift,
        "raw_hough_corner_drift_px": raw_drift,
        "thresholds": {"max_corner_drift_px": MAX_CORNER_DRIFT_PX,
                       "max_refinement_shift_px": MAX_REFINEMENT_SHIFT_PX,
                       "min_white_line_coverage": MIN_LINE_COVERAGE,
                       "min_individual_line_coverage": MIN_INDIVIDUAL_LINE_COVERAGE,
                       "required_hough_detections": required, "white_line_distance_px": LINE_DISTANCE_PX},
        "samples": [
            {"frame": label.frame, "file": label.file_name, "hough_detected": fit is not None,
             "refined_corners_px": refinements[i].corners_px if refinements else None,
             "white_line_coverage": coverage[i] if coverage else None,
             "per_line_coverage": agreement[i] if agreement else None}
            for i, (label, fit) in enumerate(zip(labels, detections))
        ],
        "corners_px": consensus.corners_px if consensus is not None else None,
        "keypoints_px": projected.tolist() if projected is not None else None,
    }, images


def contact_sheet(audit: dict[str, Any], images: Sequence[np.ndarray]) -> np.ndarray:
    """Lay out audited source samples with projected pseudo-labels and rejection status."""
    width, height, footer, header, gutter = 480, 270, 34, 64, 12
    cols = min(3, len(images))
    rows = (len(images) + cols - 1) // cols
    sheet = np.full((header + rows * (height + footer + gutter), gutter + cols * (width + gutter), 3),
                    28, dtype=np.uint8)
    status = "Accepted" if audit["accepted"] else f"Rejected ({audit['reason'].replace('_', ' ')})"
    drift = audit["max_corner_drift_px"]
    subtitle = f"{status} | Max corner drift {drift:.1f} px" if drift is not None else status
    cv2.putText(sheet, f"{audit['clip']}  /  Auto-generated court labels", (gutter, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .57, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(sheet, subtitle, (gutter, 47), cv2.FONT_HERSHEY_SIMPLEX,
                .46, (210, 210, 210), 1, cv2.LINE_AA)
    for i, (image, sample) in enumerate(zip(images, audit["samples"])):
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        if audit["keypoints_px"] is not None:
            points = np.rint(np.asarray(audit["keypoints_px"]) * np.array([width, height]) / LABEL_SIZE)
            pixels = [tuple(map(int, coord)) for coord in points]
            for left, right in COURT_LINE_ENDPOINTS:
                cv2.line(tile, pixels[left], pixels[right], (25, 25, 25), 3, cv2.LINE_AA)
                cv2.line(tile, pixels[left], pixels[right], (255, 214, 107), 1, cv2.LINE_AA)
            for pixel in pixels:
                cv2.circle(tile, pixel, 5, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(tile, pixel, 3, (255, 236, 174), -1, cv2.LINE_AA)
        y, x = header + i // cols * (height + footer + gutter), gutter + i % cols * (width + gutter)
        sheet[y:y + height, x:x + width] = tile
        coverage = sample["white_line_coverage"]
        score = f"{coverage:.3f}" if coverage is not None else "unavailable"
        hough = "found" if sample["hough_detected"] else "missing"
        cv2.putText(sheet, f"Frame {sample['frame']}   Hough {hough}   White-line coverage {score}",
                    (x, y + height + 21), cv2.FONT_HERSHEY_SIMPLEX, .44, (240, 240, 240), 1, cv2.LINE_AA)
    return sheet


def run_audit(data: Path, out: Path, split: GameSplit, *, samples: int = 5,
              partition: str = "all", max_clips: int | None = None, sheets: bool = True) -> dict:
    if samples < 3 or (max_clips is not None and max_clips < 1):
        raise ValueError("Expected at least three audit samples and a positive clip limit")
    repo = next((parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists()), None)
    if repo is None:
        repo = next((parent for parent in (Path.cwd(), *Path.cwd().parents)
                     if (parent / ".git").exists()), None)
    if repo is not None and out.resolve().is_relative_to(repo):
        raise ValueError("Write court audit labels outside the repository")
    cv2.setNumThreads(1)
    groups = split.to_dict()
    summary: dict[str, Any] = {"format": AUDIT_FORMAT, "split": groups, "partitions": {}}
    for part, games in groups.items():
        if partition not in ("all", part):
            continue
        results = []
        for clip in list_clips(data, games)[:max_clips]:
            audit, images = audit_clip(clip, samples)
            base = out / clip.key
            base.mkdir(parents=True, exist_ok=True)
            if sheets and not cv2.imwrite(str(base / "contact-sheet.png"), contact_sheet(audit, images)):
                raise OSError(f"Could not write contact sheet for {clip.key}")
            (base / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
            results.append({"clip": clip.key, "accepted": audit["accepted"], "reason": audit["reason"]})
        summary["partitions"][part] = {
            "clips": len(results), "accepted": sum(row["accepted"] for row in results), "results": results,
        }
    (out / "audit-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


@dataclass(frozen=True)
class CourtLabel:
    calibration: Calibration
    fingerprint: str
    corner_repeatability_rms_px: float | None = None


def court_label(root: Path, clip: Clip) -> CourtLabel | None:
    path = root / clip.key / "audit.json"
    if not path.is_file():
        raise ValueError(f"Missing court audit for {clip.key}. Run court-audit first.")
    data = path.read_bytes()
    audit = json.loads(data)
    if (audit.get("format") != AUDIT_FORMAT or audit.get("clip") != clip.key
            or audit.get("label_sha256") != clip.label_sha256):
        raise ValueError(f"Court audit provenance does not match {clip.key}")
    if not audit["accepted"]:
        return None
    calibration = calibrate(audit["corners_px"], source="hough")
    samples = [sample["refined_corners_px"] for sample in audit.get("samples", [])
               if sample.get("refined_corners_px") is not None]
    rms = (float(np.sqrt(np.mean(np.sum((np.asarray(samples) - calibration.corners_px)**2, axis=-1))))
           if len(samples) > 1 else None)
    return CourtLabel(calibration, hashlib.sha256(data).hexdigest(), rms)


def warp_image_and_points(image: np.ndarray, points: np.ndarray,
                          matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    warped = cv2.warpPerspective(image, matrix, (width, height))
    xy = project_points(points, matrix)
    visible = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < [width, height]).all(axis=1)
    return warped, xy, visible


def random_camera_warp(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    width, height = size
    center = width / 2, height / 2
    matrix = cv2.getRotationMatrix2D(center, rng.uniform(-11, 11), rng.uniform(.72, 1.48))
    matrix[:, 2] += rng.uniform(-.23, .23, 2) * size
    corners = np.float32([(0, 0), (width, 0), (width, height), (0, height)])
    affine = cv2.transform(corners[None], matrix)[0]
    tilted = affine + (rng.uniform(-.09, .09, (4, 2)) * size).astype(np.float32)
    return cv2.getPerspectiveTransform(corners, tilted)


def augment_image(image: np.ndarray, points: np.ndarray,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    matrix = random_camera_warp((width, height), rng)
    if rng.random() < .55:
        crop = rng.uniform(.78, .98)
        x, y = rng.uniform(0, 1 - crop, 2) * (width, height)
        crop_resize = np.array([[1 / crop, 0, -x / crop], [0, 1 / crop, -y / crop], [0, 0, 1]])
        matrix = crop_resize @ matrix
    image, points, visible = warp_image_and_points(image, points, matrix)
    if rng.random() < .8:
        colored = image.astype(np.float32) * rng.uniform(.75, 1.25, 3) + rng.uniform(-20, 20)
        image = np.clip(colored, 0, 255).astype(np.uint8)
    if rng.random() < .3:
        image = cv2.GaussianBlur(image, (5, 5), rng.uniform(.6, 1.8))
    if rng.random() < .35:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        if ok:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return image, points, visible


def _heatmaps(points: np.ndarray, visible: np.ndarray) -> Tensor:
    width, height = HEATMAP_SIZE
    targets = np.zeros((len(WORLD), height, width), dtype=np.float32)
    for i in np.flatnonzero(visible):
        x, y = points[i] * np.array(HEATMAP_SIZE) / INPUT_SIZE
        x0, x1 = max(0, int(x) - 5), min(width, int(x) + 6)
        y0, y1 = max(0, int(y) - 5), min(height, int(y) + 6)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        targets[i, y0:y1, x0:x1] = np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * 1.25**2))
    return torch.from_numpy(targets)


class CourtDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, clips: Sequence[Clip], labels: Path, frames_per_clip: int,
                 *, augment: bool, seed: int) -> None:
        self.samples: list[tuple[Clip, FrameLabel, np.ndarray]] = []
        self.manifest: dict[str, str] = {}
        self.augment, self.seed, self.epoch = augment, seed, 0
        for clip in clips:
            label = court_label(labels, clip)
            if label is not None:
                points = project_points(WORLD, label.calibration.court_to_image) * np.array(INPUT_SIZE) / LABEL_SIZE
                self.samples.extend((clip, frame, points) for frame in evenly_sample(clip.labels, frames_per_clip))
                self.manifest[clip.key] = label.fingerprint

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        clip, frame, points = self.samples[index]
        image = cv2.resize(read_image(clip, frame), INPUT_SIZE, interpolation=cv2.INTER_AREA)
        visible = (points >= 0).all(axis=1) & (points < INPUT_SIZE).all(axis=1)
        # Validation interleaves original and fixed synthetic views.
        if self.augment or index % 2:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image, points, visible = augment_image(image, points, rng)
        return torch.from_numpy(prepare_frame(image)), _heatmaps(points, visible)
