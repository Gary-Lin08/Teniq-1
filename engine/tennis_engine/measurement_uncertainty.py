"""Uncertainty for published measurements, independent of decision thresholds."""

from functools import lru_cache
from math import hypot
from pathlib import Path

import numpy as np

from .ball import BallPoint
from .schema import MeasurementUncertainty, Point
from .uncertainty import BallSigmaCalibration

LEVEL = .95
SYNTHETIC_BOUNCE = "synthetic_local_contacts_given_detection"
SYNTHETIC_HIT = "synthetic_airborne_racket_contacts_given_resolved_kink"
SYNTHETIC_PLAYER = "rendered_courts_with_simulated_box_errors"
SYNTHETIC_FLIGHT = "synthetic_mixed_spin_flights_given_accepted_fit"

# Multipliers on the model's core scales. See scripts/benchmark_uncertainty.py.
BOUNCE_TIME_K = {"subframe": 2., "frame_snapped": 6.8}
HIT_TIME_K = 2.2
BOUNCE_POSITION_K = {"subframe": 2.4, "frame_snapped": 4.}
PLAYER_POSITION_K = 2.3
PLAYER_BASELINE_MARGIN_M = 3.5
PLAYER_SIDELINE_MARGIN_M = 1.
FLIGHT_HEIGHT_K = {"net": 3.6, "peak": 4.7}
FLIGHT_CONTACT_TIME_K = 3.6
FLIGHT_CONTACT_POSITION_K = 6.4


@lru_cache(maxsize=1)
def bundled_ball_sigma() -> BallSigmaCalibration:
    return BallSigmaCalibration.load(Path(__file__).with_name("tracknet_quality_sigma.json"))


def flight_height_uncertainty(
    value: float | None, sigma: float | None, kind: str, fps: float | None,
) -> MeasurementUncertainty | None:
    if value is None:
        return None
    method = "flight_parameter_covariance_with_model_floor"
    if sigma is None or fps is None or not 25 <= fps <= 60:
        return unavailable(method, "flight_height_outside_validated_fit_or_frame_rate", sigma)
    lower = 0. if kind == "peak" else -float("inf")
    return centered_interval(value, FLIGHT_HEIGHT_K[kind] * sigma, method, SYNTHETIC_FLIGHT, lower=lower)


def unavailable(method: str, reason: str, model_sigma: float | Point | None = None) -> MeasurementUncertainty:
    return MeasurementUncertainty(method=method, reason=reason, model_sigma=model_sigma)


def interval(bounds: Point, method: str, scope: str) -> MeasurementUncertainty:
    return MeasurementUncertainty(method=method, scope=scope, level=LEVEL, interval=bounds)


def centered_interval(center: float, half_width: float, method: str, scope: str, *,
                      lower: float = -float("inf")) -> MeasurementUncertainty:
    return interval((max(lower, center - half_width), center + half_width), method, scope)


def ellipse(covariance: np.ndarray, radius: float, method: str, scope: str) -> MeasurementUncertainty:
    return MeasurementUncertainty(method=method, scope=scope, level=LEVEL, covariance=covariance.tolist(),
                                  ellipse_radius=radius)


def ball_image_uncertainty(
    point: BallPoint, calibration: BallSigmaCalibration | None, image_size: tuple[int, int],
) -> MeasurementUncertainty:
    method = "tracknet_heatmap_and_trajectory_sigma"
    if point.interpolated:
        return unavailable(method, "interpolation_error_not_calibrated")
    if calibration is None or calibration.smoke:
        return unavailable(method, "matching_ball_sigma_calibration_unavailable")
    scale_x, scale_y = (a / b for a, b in zip(image_size, calibration.frame_size_px, strict=True))
    sigma = calibration.observation_sigma(point, scale_x)
    if sigma is None or sigma <= 0:
        return unavailable(method, "observation_outside_ball_sigma_support")
    # The shipped scale was fitted to the observed-coordinate error core. Its
    # interval inflation was fitted to signed line error, a different target.
    method = "tracknet_heatmap_confidence_sigma" if calibration.predictor == "confidence" else method
    return unavailable(method, "joint_image_coverage_not_measured", (sigma * scale_x, sigma * scale_y))


def player_foot_covariance(height_px: float, width_px: float, rms_px: float, pixel_scale: float) -> np.ndarray:
    """Pixel covariance of the box-bottom proxy plus local court reprojection."""
    # Stance/occlusion affect bottom Y more than box-centre X. The scale floor
    # limits overconfidence for tiny far-side detections.
    axes = [max(1.5 * pixel_scale, .15 * width_px), max(1.5 * pixel_scale, .08 * height_px)]
    return np.diag([hypot(axis, rms_px / np.sqrt(2))**2 for axis in axes])
