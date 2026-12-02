"""Report a launch-speed range with an allowance for unmodeled aerodynamics."""

from dataclasses import dataclass
from math import ceil, hypot

import numpy as np
from scipy.optimize import least_squares

from .court import DOUBLES_WIDTH_M, LENGTH_M
from .flight import (
    DRAG_PER_M, HITTER_FOOT_SIGMA_M, MAX_HITTER_DISTANCE_M, MAX_RMS_PX, SPEED_BOUNDS,
    FlightFit, integrate, project,
)
from .spin import DRAG_SIGMA_PER_M, RAD_S_PER_UNIT, SpinBounce, spin_axis

# Relative prediction-error allowance calibrated on simulated mixed-spin
# flights. The geometry gate still uses the original, pre-calibration range.
SPEED_MODEL_MARGIN = .16
SPIN_SIGMA_KRPM = (3., 1.5)
REBOUND_SPIN_RETENTION = .50


def calibrated_launch_speed(fit: FlightFit, center: float | None = None
                            ) -> tuple[float | None, tuple[float, float] | None]:
    speed, interval = fit.speed_kmh, fit.range_kmh
    if speed is None or interval is None:
        return speed, interval
    center = speed if center is None else center
    low, high = interval
    margin = SPEED_MODEL_MARGIN * center
    return center, (min(low, center - hypot(speed - low, margin)),
                    max(high, center + hypot(high - speed, margin)))


@dataclass(frozen=True)
class SpeedRefit:
    speed_kmh: float
    loss_gain: float
    drag_per_m: float
    top: float
    side: float


def refit_launch_speed(fit, times, pixels, cameras, sigma_px, *, image_size, frame_period_s, hitter_m,
                       contact_height_band_m, bounce: SpinBounce | None, drag_sigma=DRAG_SIGMA_PER_M,
                       spin_sigma=SPIN_SIGMA_KRPM, rebound_spin=REBOUND_SPIN_RETENTION) -> SpeedRefit | None:
    """Regularize lift and drag while fitting the observations of the selected arc."""
    if len(times) < 8 or times[-1] - times[0] < .28 or any(c.focal_from_prior for c in cameras):
        return None
    projections = np.stack([camera.projection for camera in cameras])
    plane_error = np.asarray([camera.plane_rms_px for camera in cameras])[:, None]
    resolution = np.asarray(image_size) / (1280, 720)
    sigma = np.hypot(sigma_px, plane_error / np.sqrt(2))
    scale = np.clip(sigma_px / (2 * resolution), 1., 1.5) * resolution
    v_min, v_max = SPEED_BOUNDS
    z_min, z_max = contact_height_band_m
    xy_min = [-12., -12.]
    xy_max = [DOUBLES_WIDTH_M + 12, LENGTH_M + 12]
    steps = max(2, ceil(times[-1] / .20))
    arc = fit.arc
    if arc.bounced:
        # Keep the same rebound on this track. Its time locates the transition
        # between the two force models, so a second kink is outside the search.
        dt = max(.035, 1.5 * frame_period_s)
        lo = max(times[2], arc.params[5] - dt)
        hi = min(times[-3], arc.params[5] + dt)
        if lo >= hi:
            return None
        lower = [*xy_min, -v_max, -v_max, -v_max, lo, .45, .55]
        upper = [*xy_max, v_max, v_max, -.25, hi, .90, 1.]
    else:
        lower = [*xy_min, z_min, -v_max, -v_max, -v_max]
        upper = [*xy_max, z_max, v_max, v_max, v_max]
        if bounce is not None:
            lower.append(-2.)
            upper.append(2.)
    n_base = len(lower)
    lower = np.r_[lower, -3., -5., -3.]
    upper = np.r_[upper, 3., 6., 3.]

    def evaluate(params):
        drag = (DRAG_PER_M + params[..., n_base] * drag_sigma)[..., None, None]
        velocity = params[..., 2:5] if arc.bounced else params[..., 3:6]
        top = params[..., n_base + 1, None]
        side = params[..., n_base + 2, None]
        omega = RAD_S_PER_UNIT * (top * spin_axis(velocity) + side * np.array([0., 0., 1.]))
        if arc.bounced:
            at = params[..., 5, None]
            u = np.r_[0., times] - at
            retention = np.stack((params[..., 7], params[..., 7], -params[..., 6]), axis=-1)
            after = u[..., None] > 0
            v0 = np.where(after, velocity[..., None, :] * retention[..., None, :], velocity[..., None, :])
            spin = omega[..., None, :] * np.where(after, rebound_spin, 1.)
            position = np.concatenate((params[..., :2], np.zeros_like(params[..., :1])), axis=-1)
            xyz, velocities = integrate(position[..., None, :], v0, u, steps=steps, drag=drag, omega_rad_s=spin)
            return xyz[..., 1:, :], xyz[..., 0, :], velocities[..., 0, :], position, at[..., 0]
        at = None if bounce is None else bounce.time_s + frame_period_s * params[..., 6, None]
        t = times if at is None else np.concatenate((np.broadcast_to(times, (*params.shape[:-1], len(times))), at), axis=-1)
        xyz, _ = integrate(params[..., None, :3], velocity[..., None, :], t,
                           steps=steps, drag=drag, omega_rad_s=omega[..., None, :])
        return (xyz[..., :len(times), :], params[..., :3], velocity, xyz[..., -1, :],
                at[..., 0] if at is not None else None)

    def residual(params):
        xyz, start, velocity, ground, at = evaluate(params)
        predicted, depth = project(projections, xyz)
        errors = ((predicted - pixels) / sigma).reshape(*params.shape[:-1], -1)
        speed = np.linalg.norm(velocity, axis=-1)
        priors = [params[..., n_base], params[..., n_base + 1] / spin_sigma[0],
                  params[..., n_base + 2] / spin_sigma[1],
                  10 * np.maximum(0., np.maximum(v_min - speed, speed - v_max))]
        if hitter_m is not None:
            offset = start[..., :2] - hitter_m
            priors.extend((offset[..., 0] / HITTER_FOOT_SIGMA_M, offset[..., 1] / HITTER_FOOT_SIGMA_M,
                           30 * np.maximum(0., np.linalg.norm(offset, axis=-1) - MAX_HITTER_DISTANCE_M)))
        if arc.bounced:
            height = start[..., 2]
            priors.extend((40 * np.maximum(0., np.maximum(z_min - height, height - z_max)),
                           (params[..., 6] - .70) / .12, (params[..., 7] - .85) / .12))
        if bounce is not None:
            bounce_px, bounce_depth = project(bounce.camera.projection, ground)
            delta = (bounce_px - bounce.position_px) / bounce.sigma_px
            priors.extend(((at - bounce.time_s) / frame_period_s, ground[..., 2] / .12,
                           delta[..., 0], delta[..., 1], 10 * np.minimum(bounce_depth - .1, 0.)))
        return np.concatenate((errors, np.stack(priors, axis=-1), 10 * np.minimum(depth - .1, 0.)), axis=-1)

    def jacobian(params):
        step = 1e-5 * np.maximum(abs(params), 1.)
        values = residual(np.vstack((params, params + np.diag(step))))
        return ((values[1:] - values[0]) / step[:, None]).T

    seed = np.clip(np.r_[arc.params, np.zeros(len(lower) - len(arc.params))], lower + 1e-5, upper - 1e-5)
    result = least_squares(residual, seed, jac=jacobian, bounds=(lower, upper), loss="huber", f_scale=1.5,
                           x_scale="jac", max_nfev=40, ftol=3e-4)
    if not result.success:
        return None
    xyz, start, velocity, ground, _ = evaluate(result.x)
    predicted, depth = project(projections, xyz)
    speed = np.linalg.norm(velocity)
    rms = np.sqrt(np.mean(np.sum(((predicted - pixels) / scale)**2, axis=1)))
    if (not v_min <= speed <= v_max or not z_min - .005 <= start[2] <= z_max + .005
            or rms > MAX_RMS_PX or np.any(depth <= .1) or xyz[:, 2].min() < -.12
            or (bounce is not None and abs(ground[2]) > .25)
            or (hitter_m is not None and np.linalg.norm(start[:2] - hitter_m) > MAX_HITTER_DISTANCE_M + .005)):
        return None
    errors = abs(residual(seed))
    initial_deviance = np.sum(np.where(errors <= 1.5, errors**2, 3 * errors - 2.25))
    top, side = result.x[-2:]
    return SpeedRefit(float(speed * 3.6), float(initial_deviance - 2 * result.cost),
                      float(DRAG_PER_M + result.x[n_base] * drag_sigma), float(top), float(side))
