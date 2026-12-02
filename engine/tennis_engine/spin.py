"""Fit the identifiable spin components of a single incoming flight."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.optimize import least_squares

from .camera import Camera
from .court import DOUBLES_WIDTH_M, LENGTH_M
from .flight import (
    DRAG_PER_M, HEIGHT_BOUNDS, HITTER_FOOT_SIGMA_M, INTERVAL_K, MAX_HITTER_DISTANCE_M,
    MAX_RMS_PX, SPEED_BOUNDS, _height_seed, _ray_seed, integrate, project,
)
from .measurement_uncertainty import SYNTHETIC_FLIGHT, interval
from .schema import Evidence, Point, ShotSpin

SPIN_MODEL = "gravity_quadratic_drag_magnus"
RPM_PER_UNIT = 1000.
RAD_S_PER_UNIT = 2 * np.pi * RPM_PER_UNIT / 60
DRAG_SIGMA_PER_M = .00075
LIFT_RPM_FRACTION = .20
MIN_SPIN_DETECTIONS = 8
MIN_SPIN_SPAN_S = .28
MIN_MAGNUS_DEVIANCE_GAIN = 5.991  # Approximate 95% likelihood-ratio cutoff for two added components.


@dataclass(frozen=True)
class SpinBounce:
    time_s: float
    position_px: Point
    camera: Camera
    sigma_px: float


def spin_axis(velocity: np.ndarray) -> np.ndarray:
    """Positive rotation about this axis deflects the ball downwards."""
    vx, vy = velocity[..., 0], velocity[..., 1]
    axis = np.stack((-vy, vx, np.zeros_like(vx)), axis=-1)
    return axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)


def _evidence(reason: str | None = None) -> Evidence:
    return Evidence(method="trajectory_3d_spin", model=SPIN_MODEL, reason=reason)


def withhold_spin(reason: str) -> dict:
    return dict(spin_rpm=None, spin=ShotSpin(evidence=_evidence(reason)),
                sidespin_rpm=None, sidespin=ShotSpin(evidence=_evidence(reason)))


def _component(value, variance, axis, *, lateral=False):
    rpm = float(value * RPM_PER_UNIT)
    margin = INTERVAL_K * np.hypot(RPM_PER_UNIT * np.sqrt(max(variance, 0.)), LIFT_RPM_FRACTION * rpm)
    if abs(rpm) <= margin:
        return None, ShotSpin(evidence=_evidence("spin_sign_unresolved"))
    kind = "sidespin" if lateral else ("topspin" if rpm > 0 else "backspin")
    bounds = rpm - margin, rpm + margin
    return rpm, ShotSpin(kind=kind, range_rpm=bounds, axis_court_xyz=tuple(map(float, axis)), evidence=_evidence(),
                         rate_uncertainty=interval(bounds, "magnus_fit_with_lift_model_allowance", SYNTHETIC_FLIGHT))


def fit_spin(times, pixels, cameras, sigma_px, *, image_size, frame_period_s,
             start_state=None, bounce: SpinBounce | None = None, hitter_m: Point | None = None,
             contact_height_band_m=HEIGHT_BOUNDS) -> dict:
    """Compare nested drag and Magnus fits on identical pre-bounce pixels.

    A measured bounce can constrain the depth at the end of the arc.
    A model-predicted bounce can delimit the pixels, but supplies no constraint.
    """
    if len(times) < MIN_SPIN_DETECTIONS or np.ptp(times) < MIN_SPIN_SPAN_S or times[0] > .10:
        return withhold_spin("spin_insufficient_track")
    if np.max(np.diff(times)) > .15 + 1e-8:
        return withhold_spin("spin_tracking_gap")
    resolution = np.asarray(image_size) / (1280, 720)
    plane_rms = np.asarray([camera.plane_rms_px for camera in cameras])
    if any(camera.focal_from_prior for camera in cameras) or np.max(plane_rms) > 3 * resolution[0]:
        return withhold_spin("spin_camera_uncertain")
    projections = np.stack([camera.projection for camera in cameras])
    sigma = np.hypot(sigma_px, plane_rms[:, None] / np.sqrt(2))
    residual_scale = np.clip(sigma_px / (2 * resolution), 1., 1.5) * resolution
    last = times[-1] if bounce is None else max(times[-1], bounce.time_s + 2 * frame_period_s)
    steps = max(2, ceil(last / .16))
    lo_height, hi_height = contact_height_band_m
    v_min, v_max = SPEED_BOUNDS
    bounce_bound = [2.] if bounce is not None else []
    shared = 7 + len(bounce_bound)
    lower = np.r_[[-12., -12., lo_height], [-v_max] * 3, -3., -np.asarray(bounce_bound), -8., -8.]
    upper = np.r_[[DOUBLES_WIDTH_M + 12, LENGTH_M + 12, hi_height], [v_max] * 3, 3., bounce_bound, 8., 8.]

    def predict(params):
        velocity = params[..., 3:6]
        omega = None
        if params.shape[-1] > shared:
            omega = RAD_S_PER_UNIT * (params[..., -2, None] * spin_axis(velocity)
                                      + params[..., -1, None] * np.array([0., 0., 1.]))
            omega = omega[..., None, :]
        drag = DRAG_PER_M + DRAG_SIGMA_PER_M * params[..., 6, None, None]
        all_times = times
        if bounce is not None:
            at = bounce.time_s + frame_period_s * params[..., 7, None]
            all_times = np.concatenate((np.broadcast_to(times, (*params.shape[:-1], len(times))), at), axis=-1)
        return integrate(params[..., None, :3], velocity[..., None, :], all_times,
                         steps=steps, drag=drag, omega_rad_s=omega)[0]

    def residual(params):
        xyz = predict(params)
        coords = xyz[..., :len(times), :]
        uv, depth = project(projections, coords)
        errors = ((uv - pixels) / sigma).reshape(*params.shape[:-1], -1)
        speed = np.linalg.norm(params[..., 3:6], axis=-1)
        priors = [params[..., 6], np.maximum(0., np.maximum(v_min - speed, speed - v_max)) * 10]
        if hitter_m is not None:
            offset = params[..., :2] - hitter_m
            priors.extend((offset[..., 0] / HITTER_FOOT_SIGMA_M, offset[..., 1] / HITTER_FOOT_SIGMA_M,
                           30 * np.maximum(0., np.linalg.norm(offset, axis=-1) - MAX_HITTER_DISTANCE_M)))
        if bounce is not None:
            ground = xyz[..., -1, :]
            at_pixel, at_depth = project(bounce.camera.projection, ground)
            offset = (at_pixel - bounce.position_px) / bounce.sigma_px
            priors.extend((params[..., 7] / .85, ground[..., 2] / .12, offset[..., 0], offset[..., 1],
                           10 * np.minimum(at_depth - .1, 0.)))
        return np.concatenate((errors, np.stack(priors, axis=-1), 10 * np.minimum(depth - .1, 0.)), axis=-1)

    def optimize(seed):
        lo, hi = lower[:len(seed)], upper[:len(seed)]

        def jacobian(params):
            step = 1e-5 * np.maximum(abs(params), 1.)
            values = residual(np.vstack((params + np.diag(step), params - np.diag(step))))
            return ((values[:len(step)] - values[len(step):]) / (2 * step[:, None])).T

        return least_squares(residual, np.clip(seed, lo + 1e-5, hi - 1e-5), jac=jacobian,
                             bounds=(lo, hi), loss="huber", f_scale=1.5, x_scale="jac", max_nfev=60)

    if start_state is None:
        rays = projections[:, :2, :] - pixels[..., None] * projections[:, 2:3, :]
        seeds = (_ray_seed(rays, times), _height_seed(rays, times, 1.5, hitter_m))
    else:
        seeds = (start_state,)
    null = min((optimize(np.r_[seed, np.zeros(shared - 6)]) for seed in seeds), key=lambda fit: fit.cost)
    full = optimize(np.r_[null.x, 0., 0.])
    if not null.success or not full.success:
        return withhold_spin("spin_fit_residual")
    xyz = predict(full.x)
    coords = xyz[:len(times)]
    predicted, depth = project(projections, coords)
    rms = np.sqrt(np.mean(np.sum(((predicted - pixels) / residual_scale)**2, axis=1)))
    speed = np.linalg.norm(full.x[3:6])
    if (np.any(depth <= .1) or coords[:, 2].min() < -.12 or rms > MAX_RMS_PX
            or not v_min <= speed <= v_max or np.linalg.norm(full.x[3:5]) < 3.
            or (hitter_m is not None and np.linalg.norm(full.x[:2] - hitter_m) > MAX_HITTER_DISTANCE_M)
            or (bounce is not None and abs(xyz[-1, 2]) > .35)):
        return withhold_spin("spin_fit_residual")

    # Huber deviance difference, calibrated on the synthetic backtest.
    if 2 * (null.cost - full.cost) <= MIN_MAGNUS_DEVIANCE_GAIN:
        return withhold_spin("spin_not_supported")
    if np.any(full.active_mask):
        return withhold_spin("spin_ambiguous_fit")
    _, singular, vh = np.linalg.svd(full.jac, full_matrices=False)
    if singular[-1] < 1e-7 * singular[0]:
        return withhold_spin("spin_ambiguous_fit")
    scale = max(1., np.minimum(full.fun[:pixels.size]**2, 9.).sum() / (pixels.size - len(full.x)))
    variances = (vh.T**2) @ (scale / singular**2)
    rpm, pitch = _component(full.x[-2], variances[-2], spin_axis(full.x[3:6]))
    side_rpm, side = _component(full.x[-1], variances[-1], (0., 0., 1.), lateral=True)
    return dict(spin_rpm=rpm, spin=pitch, sidespin_rpm=side_rpm, sidespin=side)
