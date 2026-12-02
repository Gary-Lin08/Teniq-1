"""Court-plane measurements and their explicit uncertainty models."""

from collections.abc import Sequence
from math import hypot, sqrt
from typing import Literal

import numpy as np

from .ball import BallPoint
from .bounce import BounceLocalization, localize_bounce, shared_curvature_kink
from .camera import recover_camera
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, SERVICE_DISTANCE_M, Calibration, sidelines
from .court_track import COURT_NOT_TRACKED, CourtTrack
from .line_calls import MAX_HALF_WIDTH_M, is_close_call
from .measurement_uncertainty import (
    BOUNCE_POSITION_K, BOUNCE_TIME_K, HIT_TIME_K, PLAYER_BASELINE_MARGIN_M, PLAYER_POSITION_K, PLAYER_SIDELINE_MARGIN_M,
    SYNTHETIC_BOUNCE, SYNTHETIC_HIT, SYNTHETIC_PLAYER,
    bundled_ball_sigma, centered_interval, ellipse, player_foot_covariance, unavailable,
)
from .plausibility import plausible_bounce
from .schema import Bounce, Box, CourtKind, Evidence, LineMeasurement, MeasurementUncertainty, Point, Shot, ShotSpeed
from .uncertainty import BallSigmaCalibration

Bounds = tuple[float, float, float, float]
Context = Literal["serve", "rally", "unknown"]
CONTACT_HEIGHT_M = (.3, 2.8)
# Metres per source pixel, normalized to a 1280x720 frame.
MAX_PROJECTION_STRETCH = .20


def service_box(foot_m: Point | None) -> Bounds | None:
    """Map the server's baseline half and lateral position to the diagonal box."""
    if foot_m is None:
        return None
    x, y = foot_m
    center = DOUBLES_WIDTH_M / 2
    if abs(x - center) < .15 or 0 < y < LENGTH_M:
        return None
    left, right = sidelines("singles")
    xmin, xmax = (center, right) if x < center else (left, center)
    ymin, ymax = ((NET_Y_M, NET_Y_M + SERVICE_DISTANCE_M) if y <= 0
                  else (NET_Y_M - SERVICE_DISTANCE_M, NET_Y_M))
    return xmin, xmax, ymin, ymax


def signed_margin(point: Point, bounds: Bounds) -> tuple[float, np.ndarray]:
    """Return signed distance to a rectangle boundary and its local gradient."""
    x, y = point
    left, right, top, bottom = bounds
    offsets = np.array([x - left, right - x, y - top, bottom - y])
    nearest = int(offsets.argmin())
    outside = np.array([np.clip(x, left, right) - x, np.clip(y, top, bottom) - y])
    distance = hypot(*outside)
    if distance > 0:
        return -distance, outside / distance
    return float(offsets[nearest]), np.array(((1, 0), (-1, 0), (0, 1), (0, -1))[nearest])


def homography_jacobian(matrix: np.ndarray, pixel: Point, ground: Point) -> np.ndarray:
    scale = matrix[2] @ np.asarray((*pixel, 1.0))
    return (matrix[:2, :2] - np.outer(ground, matrix[2, :2])) / scale


def player_foot_uncertainty(
    box: Box, foot: Point, frame: int, fit: Calibration | None, court: CourtTrack,
    image_size: tuple[int, int],
) -> MeasurementUncertainty:
    method = "box_bottom_proxy_and_court_jacobian"
    rms = court.geometric_rms_at(frame, foot) if fit is not None and fit.source == "geometric" else None
    if rms is None:
        return unavailable(method, "local_geometric_court_error_unavailable")
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0 or x1 <= 0 or y1 <= 0 or x2 >= image_size[0] or y2 >= image_size[1]:
        return unavailable(method, "box_clipped_or_degenerate")
    if not (-PLAYER_SIDELINE_MARGIN_M <= foot[0] <= DOUBLES_WIDTH_M + PLAYER_SIDELINE_MARGIN_M
            and -PLAYER_BASELINE_MARGIN_M <= foot[1] <= LENGTH_M + PLAYER_BASELINE_MARGIN_M):
        return unavailable(method, "outside_synthetic_player_calibration_domain")
    pixel = ((x1 + x2) / 2, y2)
    jacobian = homography_jacobian(fit.image_to_court, pixel, foot)
    scales = np.divide(image_size, (1280, 720))
    if not np.isfinite(jacobian).all() or np.linalg.norm(jacobian * scales, ord=2) > MAX_PROJECTION_STRETCH:
        return unavailable(method, "court_projection_stretched")
    covariance_px = player_foot_covariance(height, width, rms, float(scales[0]))
    # A near-horizon box can violate the linearization over the whole ellipse.
    denominator = fit.image_to_court[2]
    variation = PLAYER_POSITION_K * sqrt(denominator[:2] @ covariance_px @ denominator[:2])
    if variation >= .2 * abs(denominator @ (*pixel, 1.)):
        return unavailable(method, "nonlinear_projection_over_foot_region")
    return ellipse(jacobian @ covariance_px @ jacobian.T, PLAYER_POSITION_K, method, SYNTHETIC_PLAYER)


def measure_hit_time(
    shot: Shot, points: Sequence[BallPoint | None], fps: float | None,
    image_size: tuple[int, int], sigma: BallSigmaCalibration | None, *, start: int, stop: int,
) -> Shot:
    if shot.time_s is None:
        return shot
    method = "two_sided_image_trajectory_kink"
    if fps is None or not 25 <= fps <= 60 or sigma != bundled_ball_sigma():
        return shot.model_copy(update={"time_uncertainty": unavailable(
            method, "hit_timing_outside_validated_model_or_frame_rate")})
    scale_x, scale_y = (a / b for a, b in zip(image_size, sigma.frame_size_px, strict=True))
    window = max(5, round(.17 * fps))
    rows = []
    for i in range(max(start, shot.frame - window), min(stop, shot.frame + window + 1)):
        point = points[i]
        if point is not None and (noise := sigma.observation_sigma(point, scale_x)) is not None:
            rows.append((i - shot.frame, point.xy, (noise * scale_x, noise * scale_y)))
    kink = shared_curvature_kink(rows, fps, scale_x)
    if kink is None:
        return shot.model_copy(update={"time_uncertainty": unavailable(
            method, "no_resolved_two_sided_contact_kink")})
    time = (shot.frame + kink.offset_frames) / fps
    return shot.model_copy(update={"subframe_time_s": time, "time_uncertainty": centered_interval(
        time, HIT_TIME_K * kink.time_sigma_frames / fps, method, SYNTHETIC_HIT, lower=0.)})


def _calibration_model(fit: Calibration | None, learned_model: str | None) -> str | None:
    if fit is None:
        return None
    return learned_model if fit.source == "learned" and learned_model is not None else fit.source


def _ray_may_touch_net(
    fit: Calibration, pixel: Point, position: Point, covariance_m2: np.ndarray, k: float,
    image_size: tuple[int, int] | None,
) -> bool:
    """Check whether an image-only contact can also lie on the elevated mesh."""
    ground = np.asarray(position)
    elevated = ground
    camera = recover_camera(fit.court_to_image, image_size) if image_size is not None else None
    if camera is not None:
        base = camera.ground_at_height(pixel, 0.)
        # Use the post height and allow for the radius of the ball.
        top = camera.ground_at_height(pixel, 1.11)
        if base is not None and top is not None:
            elevated = ground + top - base
    allowance = k * np.sqrt(np.maximum(0., np.diag(covariance_m2))) + .04
    low = np.minimum(ground, elevated) - allowance
    high = np.maximum(ground, elevated) + allowance
    return bool(low[0] <= DOUBLES_WIDTH_M and high[0] >= 0 and low[1] <= NET_Y_M <= high[1])


def measure_bounce(
    bounce: Bounce, point: BallPoint | None, court: CourtTrack, kind: CourtKind, *,
    k: float = 1.96, floor_m: float = 0, context: Context = "unknown",
    box: Bounds | None = None, ball_model: str | None = None, pixel_scale: float = 1.0,
    context_reason: str | None = None, court_model: str | None = None,
    trajectory: Sequence[BallPoint | None] | None = None, fps: float | None = None,
    trajectory_start: int = 0, trajectory_stop: int | None = None,
    ball_sigma_calibration: BallSigmaCalibration | None = None, image_size: tuple[int, int] | None = None,
    require_plausibility: bool = False,
) -> Bounce:
    fit = court.calibration_at(bounce.frame)
    segment = court.segment_at(bounce.frame)
    rms = segment.inlier_rms_px if segment is not None else None
    calibrated = ball_sigma_calibration is not None and bool(ball_sigma_calibration.fit)
    quality_based = point is not None and point.quality is not None
    if quality_based and calibrated and ball_sigma_calibration.predictor == "confidence":
        calibrated = False

    def observation_sigma(observation: BallPoint) -> Point | None:
        if observation.interpolated or observation.confidence is None:
            return None
        if observation.quality is None and quality_based:
            return None
        if observation.quality is not None and observation.quality < .40:
            return None
        if calibrated:
            sigma = ball_sigma_calibration.observation_sigma(observation, pixel_scale)
            if sigma is None:
                return None
            scales = ((pixel_scale, pixel_scale) if image_size is None else
                      tuple(a / b for a, b in zip(image_size, ball_sigma_calibration.frame_size_px)))
            return sigma * scales[0], sigma * scales[1]
        if quality_based:
            sigma = hypot(pixel_scale * (1.5 + 14 * (1 - observation.quality)**2),
                          .20 * (observation.residual_px or 0.))
        else:
            sigma = pixel_scale * (1 + 6 * (1 - observation.confidence))
        return sigma, sigma

    axes = observation_sigma(point) if point is not None else None
    xy, time = bounce.position_px, bounce.time_s
    court_frame = bounce.frame
    localization = None
    if trajectory is not None:
        localization = localize_bounce(trajectory, bounce.frame, xy, pixel_scale=pixel_scale,
                                       start=trajectory_start, stop=trajectory_stop,
                                       observation_sigma=observation_sigma, require_observation_sigma=True,
                                       fps=fps)
        if localization.reason is None:
            fractional_fit = court.calibration_at(bounce.frame + localization.offset_frames)
            if fit is not None and (fractional_fit is None or fractional_fit.project(localization.xy) is None):
                localization = BounceLocalization(xy, fallback_velocities=localization.fallback_velocities,
                                                  reason="subframe_court_projection_unavailable")
            elif require_plausibility and not plausible_bounce(BallPoint(localization.xy, None), fractional_fit):
                localization = BounceLocalization(xy, fallback_velocities=localization.fallback_velocities,
                                                  reason="subframe_position_implausible")
            else:
                fit, xy = fractional_fit, localization.xy
                court_frame = bounce.frame + localization.offset_frames
                time = (bounce.frame + localization.offset_frames) / fps if fps is not None else time
                axes = localization.observation_sigma_px or axes
    ball_sigma = np.linalg.norm(axes) / sqrt(2) if axes is not None else None
    position = fit.project(xy) if fit is not None else None
    distance = sigma = call = covariance_m2 = region_covariance = None
    reason = COURT_NOT_TRACKED if segment is not None and segment.tracking_gap else "court_not_calibrated"
    if fit is not None and fit.support_polygon_px is not None and position is None:
        reason = "outside_court_support"
        rms = None
    if fit is not None and position is not None:
        if fit.source == "geometric":
            rms = court.geometric_rms_at(court_frame, position)
        left, right = sidelines(kind)
        distance, normal = signed_margin(position, box or (left, right, 0, LENGTH_M))
        reason = "court_reprojection_error_unavailable"
        if rms is not None:
            reason = "trajectory_quality_insufficient" if quality_based else "ball_confidence_unavailable"
            if axes is None and point is not None and point.interpolated:
                reason = "bounce_observation_interpolated"
            if axes is not None:
                jacobian = homography_jacobian(fit.image_to_court, xy, position)
                direction = normal @ jacobian
                if localization is None:
                    variance = float(np.sum((direction * axes)**2))
                    covariance_px = np.diag(np.square(axes))
                elif localization.covariance_px is not None:
                    variance = float(direction @ localization.covariance_px @ direction)
                    covariance_px = localization.covariance_px
                elif localization.fallback_velocities:
                    # One-frame uniform timing error and local image velocity in px/frame.
                    temporal_variance = max(float(direction @ v)**2 for v in localization.fallback_velocities) / 12
                    variance = float(np.sum((direction * axes)**2)) + temporal_variance
                    velocity = max(localization.fallback_velocities, key=lambda v: np.linalg.norm(jacobian @ v))
                    covariance_px = np.diag(np.square(axes)) + np.outer(velocity, velocity) / 12
                else:
                    variance = None
                if variance is not None:
                    variance += rms**2 / 2 * float(direction @ direction)
                    scale = ball_sigma_calibration.interval_scale if calibrated else 1.
                    covariance_m2 = scale**2 * jacobian @ (covariance_px + np.eye(2) * rms**2 / 2) @ jacobian.T
                    region_px = covariance_px
                    if localization is not None and localization.covariance_px is None:
                        # Include both sides of the kink for the joint region. The
                        # legacy line decision keeps its original normal variance.
                        region_px = np.diag(np.square(axes)) + sum(
                            (np.outer(v, v) / 12 for v in localization.fallback_velocities), start=np.zeros((2, 2)))
                    region_covariance = jacobian @ (region_px + np.eye(2) * rms**2 / 2) @ jacobian.T
                    sigma = max(floor_m / k, scale * sqrt(max(0., variance)))
                    half_width = k * sigma
                    reason = None if calibrated else "ball_sigma_uncalibrated"
                    stretches = ((pixel_scale, pixel_scale) if image_size is None else
                                 (image_size[0] / 1280, image_size[1] / 720))
                    if np.linalg.norm(jacobian * stretches, ord=2) > MAX_PROJECTION_STRETCH:
                        reason = "court_projection_stretched"
                    elif half_width > MAX_HALF_WIDTH_M:
                        reason = "line_interval_too_wide"
                    elif (localization is not None and localization.method == "subframe_shared_curvature"
                          and _ray_may_touch_net(fit, xy, position, covariance_m2, k, image_size)):
                        reason = "ground_contact_ambiguous_near_net"
                    elif abs(distance) > half_width:
                        call = "in" if distance >= 0 else "out"
                    elif is_close_call(distance, half_width):
                        call = "uncertain"
                    else:
                        reason = "line_interval_crosses_boundary"
                else:
                    reason = "bounce_timing_uncertainty_unavailable"
    calibration_model = _calibration_model(fit, court_model)
    models = "+".join(filter(None, (ball_model, calibration_model))) or None
    subframe = localization is not None and localization.reason is None
    mode = "subframe" if subframe else "frame_snapped"
    time_uncertainty = position_uncertainty = line_uncertainty = None
    # The same quality-conditioned observation model is used in the contact
    # simulator. A confidence-only or custom scale does not share that result.
    tested_model = calibrated and ball_sigma_calibration == bundled_ball_sigma()
    tested_fps = fps is not None and 25 <= fps <= 60
    if time is not None:
        time_method = f"bounce_{mode}"
        if tested_model and tested_fps and localization is not None:
            core = localization.time_sigma_frames if subframe else 1 / sqrt(12)
            time_uncertainty = centered_interval(time, BOUNCE_TIME_K[mode] * core / fps, time_method,
                                                 SYNTHETIC_BOUNCE, lower=0.)
        else:
            time_uncertainty = unavailable(time_method, "bounce_timing_outside_validated_model_or_frame_rate")
    if position is not None:
        position_method = f"{mode}_court_jacobian"
        if (region_covariance is not None and tested_model and tested_fps
                and reason not in ("court_projection_stretched", "ground_contact_ambiguous_near_net")):
            position_uncertainty = ellipse(region_covariance, BOUNCE_POSITION_K[mode], position_method, SYNTHETIC_BOUNCE)
        else:
            position_uncertainty = unavailable(position_method, reason if region_covariance is None and reason else
                                               "bounce_position_outside_validated_model_or_geometry")
    if distance is not None:
        if position_uncertainty is not None and position_uncertainty.level is not None and k == 1.96:
            line_uncertainty = centered_interval(distance, k * sigma, "legacy_boundary_normal", SYNTHETIC_BOUNCE)
        else:
            line_uncertainty = unavailable("legacy_boundary_normal", "legacy_line_interval_coverage_not_established",
                                           sigma if sigma else None)
    measurement = LineMeasurement(
        context=context, context_reason=context_reason, service_box_m=box, signed_distance_m=distance, sigma_m=sigma,
        ball_sigma_px=ball_sigma, court_rms_px=rms,
        evidence=Evidence(method="homography_jacobian", model=models, reason=reason),
        localization_evidence=(Evidence(method=localization.method if localization.reason is None
                                        else "frame_snapped", reason=localization.reason)
                               if localization is not None else None),
        timing_sigma_s=(localization.time_sigma_frames / fps
                        if localization is not None and localization.time_sigma_frames is not None and fps else None),
        signed_distance_uncertainty=line_uncertainty,
    )
    estimate = bounce.trajectory
    if estimate is not None:
        at = estimate.time_s * fps if fps is not None else None
        fit_at_contact = court.calibration_at(at) if at is not None else None
        contact_px = fit_at_contact.unproject(estimate.position_m) if fit_at_contact is not None else None
        trajectory_covariance = estimate.covariance_m2
        contact_rms = rms
        geometric_contact = contact_px is not None and fit_at_contact.source == "geometric"
        if geometric_contact:
            contact_rms = court.geometric_rms_at(at, estimate.position_m)
            if contact_rms is not None:
                jacobian = homography_jacobian(fit_at_contact.image_to_court, contact_px, estimate.position_m)
                # The fitted crossing may already include the legacy segment
                # term. Add only the extra geometric variance at contact.
                contact_segment = court.segment_at(at)
                legacy_rms = contact_segment.inlier_rms_px or 0.
                extra_variance = max(0., contact_rms**2 - legacy_rms**2) / 2
                trajectory_covariance = np.asarray(trajectory_covariance) + extra_variance * jacobian @ jacobian.T
        use_trajectory = (covariance_m2 is None or bounce.method == "trajectory_3d"
                          or (not geometric_contact or contact_rms is not None)
                          and np.trace(trajectory_covariance) < np.trace(covariance_m2))
        if contact_px is not None and use_trajectory:
            xy, time, position = contact_px, estimate.time_s, estimate.position_m
            left, right = sidelines(kind)
            distance, normal = signed_margin(position, box or (left, right, 0., LENGTH_M))
            call, reason = None, None
            if geometric_contact and contact_rms is None:
                sigma, reason = None, "court_reprojection_error_unavailable"
            else:
                variance = normal @ np.asarray(trajectory_covariance) @ normal
                sigma = max(floor_m / k, sqrt(max(0., variance)))
                half_width = k * sigma
                if half_width > MAX_HALF_WIDTH_M:
                    reason = "line_interval_too_wide"
                elif abs(distance) > half_width:
                    call = "in" if distance >= 0 else "out"
                elif is_close_call(distance, half_width):
                    call = "uncertain"
                else:
                    reason = "line_interval_crosses_boundary"
            position_uncertainty = estimate.position_uncertainty or unavailable(
                "trajectory_3d_covariance", "three_dimensional_bounce_position_coverage_unmeasured")
            line_uncertainty = unavailable(
                "trajectory_3d_covariance", "three_dimensional_line_coverage_unmeasured", sigma if sigma else None)
            if position_uncertainty.level is not None:
                # Signed distance to a rectangle is 1-Lipschitz. The major
                # semiaxis of the calibrated position region bounds its error
                # even if the nearest edge changes inside the ellipse.
                radius = position_uncertainty.ellipse_radius * sqrt(np.linalg.eigvalsh(position_uncertainty.covariance)[-1])
                line_uncertainty = centered_interval(distance, radius, "three_dimensional_position_radius",
                                                     position_uncertainty.scope)
            measurement = LineMeasurement(
                context=context, context_reason=context_reason, service_box_m=box,
                signed_distance_m=distance, sigma_m=sigma, court_rms_px=contact_rms,
                evidence=Evidence(method="trajectory_3d_covariance", model=models, reason=reason),
                localization_evidence=estimate.evidence,
                signed_distance_uncertainty=line_uncertainty,
            )
            time_uncertainty = estimate.time_uncertainty or unavailable(
                "trajectory_3d_covariance", "three_dimensional_bounce_time_coverage_unmeasured")
    return bounce.model_copy(update={"position_px": xy, "time_s": time, "court_position_m": position,
                                     "line_call": call, "measurement": measurement,
                                     "time_uncertainty": time_uncertainty,
                                     "court_position_uncertainty": position_uncertainty})


def camera_center(calibration: Calibration, image_size: tuple[int, int]) -> np.ndarray | None:
    """Recover a pinhole camera center with centered principal point and square pixels."""
    matrix = calibration.court_to_image
    u, v = (size / 2 for size in image_size)
    a = matrix[0] - u * matrix[2]
    b = matrix[1] - v * matrix[2]
    c = matrix[2]
    equations = np.array([a[0]*a[1] + b[0]*b[1], a[0]**2 + b[0]**2 - a[1]**2 - b[1]**2])
    target = np.array([-c[0]*c[1], c[1]**2 - c[0]**2])
    norm = float(equations @ equations)
    if norm <= np.finfo(float).tiny:
        return None
    inverse_focal_sq = float(equations @ target) / norm
    if inverse_focal_sq <= 0 or np.linalg.norm(equations * inverse_focal_sq - target) > .25 * np.linalg.norm(target):
        return None
    root = sqrt(inverse_focal_sq)
    normalized = np.stack((a * root, b * root, c))
    if normalized[2, 2] < 0:
        normalized *= -1
    x, y, translation = normalized.T
    scale = 2 / (np.linalg.norm(x) + np.linalg.norm(y))
    rotation_approx = np.column_stack((x * scale, y * scale, np.cross(x, y) * scale**2))
    u_svd, _, v_svd = np.linalg.svd(rotation_approx)
    center = -(u_svd @ v_svd).T @ (translation * scale)
    # World Y points down the image toward the near baseline. The planar axes can
    # assign the outward cross product to the below-court normal.
    center[2] = abs(center[2])
    return center if np.isfinite(center).all() and center[2] > CONTACT_HEIGHT_M[1] else None


def estimate_speed(
    shot: Shot, bounce: Bounce | None, court: CourtTrack, fps: float | None, *,
    foot_m: Point | None = None, image_size: tuple[int, int] | None = None, court_model: str | None = None,
) -> Shot:
    """Measure horizontal average from contact to first bounce of the same flight."""
    fit = court.calibration_at(shot.frame)
    reason = "bounce_missing" if bounce is None else None
    if bounce is not None:
        if fps is None:
            reason = "fps_unknown"
        elif fit is None or bounce.court_position_m is None:
            reason = "court_not_calibrated"
        elif fit.support_polygon_px is not None:
            reason = "partial_court_support"
        elif bounce.frame - shot.frame <= 1:
            reason = "flight_time_unresolved"
    method = "contact_to_bounce"
    model = _calibration_model(fit, court_model)
    bounds = band = contact = speed = None
    if reason is None:
        assert bounce is not None and bounce.court_position_m is not None and fps is not None and fit is not None
        target = np.array(bounce.court_position_m)
        ground = fit.project(shot.position_px)
        camera = camera_center(fit, image_size) if image_size is not None and ground is not None else None
        elapsed = bounce.time_s - shot.time_s if bounce.time_s is not None and shot.time_s is not None else None
        span = elapsed * fps if elapsed is not None and elapsed * fps > 1 else bounce.frame - shot.frame
        if camera is not None:
            band = CONTACT_HEIGHT_M
            direction = (camera[:2] - ground) / camera[2]
            start, end = np.array(ground) + band[0] * direction, np.array(ground) + band[1] * direction
            delta = end - start
            length_sq = float(delta @ delta)
            fraction = float(np.clip((target - start) @ delta / length_sq, 0, 1)) if length_sq else 0.0
            nearest = start + fraction * delta
            minimum = float(np.linalg.norm(target - nearest))
            maximum = max(float(np.linalg.norm(target - p)) for p in (start, end))
            contact = tuple((start + end) / 2) if foot_m is None else foot_m
            method = "height_band_ray" if foot_m is None else "player_foot_and_height_band_ray"
        elif foot_m is not None:
            contact = foot_m
            minimum = maximum = float(np.linalg.norm(target - contact))
            method = "player_foot_timing_only"
        else:
            reason = "contact_ground_unavailable"
        if contact is not None:
            distance = float(np.linalg.norm(target - contact))
            speed = 3.6 * distance * fps / span
            bounds = (3.6 * min(distance, minimum) * fps / (span + 1),
                      3.6 * max(distance, maximum) * fps / (span - 1))
    return shot.model_copy(update={"speed_kmh": speed, "speed": ShotSpeed(
        range_kmh=bounds, contact_ground_m=contact, contact_height_band_m=band,
        bounce_frame=bounce.frame if bounce is not None else None,
        uncertainty_reason="camera_height_model_unavailable" if method == "player_foot_timing_only" else None,
        evidence=Evidence(method=method, model=model, reason=reason),
        speed_uncertainty=unavailable(method, "contact_height_and_timing_bound_coverage_unmeasured")
        if speed is not None else None,
    )})
