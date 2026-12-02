"""Validate automatic court fits against camera geometry and visible painted lines."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration, court_lines, project_points, white_line_mask
from .court_alignment import measure_alignment

MIN_CALIBRATED_FRACTION = .65
CourtVerdict = Literal["visible", "not_visible", "fit_rejected"]

_LINES = court_lines()
_FRACTIONS = np.linspace(.06, .94, 48)[None, :, None]
_LINE_SAMPLES = (_LINES[:, :1] + _FRACTIONS * (_LINES[:, 1:] - _LINES[:, :1])).reshape(-1, 2)


@dataclass(frozen=True)
class CourtValidation:
    accepted: bool
    reason: str | None = None
    line_support: float | None = None


def court_verdict(calibrated: int, frames: int, visible_evidence: bool = False) -> CourtVerdict:
    if calibrated / frames >= MIN_CALIBRATED_FRACTION:
        return "visible"
    return "fit_rejected" if calibrated or visible_evidence else "not_visible"


def valid_geometry(fit: Calibration, size: tuple[int, int]) -> bool:
    corners = np.asarray(fit.corners_px) / size
    contour = corners.astype(np.float32)
    if (not np.isfinite(corners).all() or not cv2.isContourConvex(contour)
            or not .035 <= cv2.contourArea(contour, oriented=True) <= .80
            or np.any(corners < [-.30, -.12]) or np.any(corners > [1.30, 1.38])):
        return False
    far, near = corners[:2].mean(axis=0), corners[2:].mean(axis=0)
    far_width, near_width = corners[1, 0] - corners[0, 0], corners[2, 0] - corners[3, 0]
    if (far_width < .12 or near_width < .16 or not .90 <= near_width / far_width <= 4
            or not .13 <= near[1] - far[1] <= 1.1
            or abs(far[0] - near[0]) > .28
            or max(abs(corners[1, 1] - corners[0, 1]), abs(corners[2, 1] - corners[3, 1])) > .20):
        return False
    normalized = np.diag([1 / size[0], 1 / size[1], 1.]) @ fit.court_to_image @ np.diag(
        [DOUBLES_WIDTH_M, LENGTH_M, 1.])
    if not np.isfinite(normalized).all() or np.linalg.cond(normalized) > 45:
        return False
    centerline = project_points(np.asarray([(DOUBLES_WIDTH_M / 2, y)
                                           for y in (0, NET_Y_M, LENGTH_M)]), fit.court_to_image) / size
    return bool(np.all(np.diff(centerline[:, 1]) > .027))


def validate_court(fit: Calibration, frame: np.ndarray) -> CourtValidation:
    height, width = frame.shape[:2]
    if not valid_geometry(fit, (width, height)):
        return CourtValidation(False, "geometry")
    validation = line_agreement(fit, frame)
    if validation.accepted and fit.source in ("learned", "hough", "geometric"):
        if not measure_alignment(frame, fit.court_to_image).automatic:
            return CourtValidation(False, "line_support", validation.line_support)
    return validation


def line_agreement(fit: Calibration, frame: np.ndarray) -> CourtValidation:
    """Compare projected lines to visible paint, including on a cropped court."""
    height, width = frame.shape[:2]
    # Fixed mask resolution keeps the ridge detector and tolerance scale consistent.
    resized = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    distance = cv2.distanceTransform(255 - white_line_mask(resized), cv2.DIST_L2, cv2.DIST_MASK_3)
    samples = project_points(_LINE_SAMPLES, fit.court_to_image) * [960 / width, 540 / height]
    finite = np.isfinite(samples).all(axis=1)
    pixels = np.rint(np.where(finite[:, None], samples, -1)).astype(int)
    x, y = pixels.T
    visible = finite & (x >= 0) & (x < 960) & (y >= 0) & (y < 540)
    hit = np.zeros(len(x), dtype=bool)
    hit[visible] = distance[y[visible], x[visible]] <= 5.5
    visible_counts = visible.reshape(9, -1).sum(axis=1)
    fractions = hit.reshape(9, -1).sum(axis=1) / np.maximum(1, visible_counts)
    supported = (visible_counts >= 18) & (fractions >= .48)
    coverage = float(hit.sum() / max(1, visible.sum()))
    # Parallel edges alone can be a net, stands or signage. Require support in two directions.
    valid = (coverage >= .45 and supported.sum() >= 5 and supported[[0, 1, 6, 7]].sum() >= 2
             and supported[[2, 3, 4, 5, 8]].sum() >= 2
             and any(supported[[0, 1]]))
    return CourtValidation(bool(valid), None if valid else "line_support", coverage)
