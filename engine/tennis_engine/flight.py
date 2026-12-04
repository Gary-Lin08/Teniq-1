"""Robust metric flight fitting from time-indexed monocular ball observations."""

from dataclasses import dataclass, replace
from math import ceil, sqrt

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ndtri
from scipy.stats import qmc

from .camera import Camera
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M
from .schema import Point

GRAVITY = np.array((0., 0., -9.81))
DRAG_PER_M = .00625
BALL_RADIUS_M = .0335
BALL_MASS_KG = .0577
AIR_DENSITY_KG_M3 = 1.225
LIFT_PER_M = AIR_DENSITY_KG_M3 * np.pi * BALL_RADIUS_M**2 / (2 * BALL_MASS_KG)
# A smooth, zero-spin-constrained approximation to the tennis-ball lift data
# of Goodwill, Chin & Haake (2004), J. Wind Eng. Ind. Aerodyn. 92, 935–958,
# “Aerodynamics of spinning and non-spinning tennis balls”. The working
# coefficients (initial slope 0.6, roll-off at S≈1) are approximations.
LIFT_SLOPE = .6
HEIGHT_BOUNDS = (.3, 3.2)
SPEED_BOUNDS = (15 / 3.6, 250 / 3.6)
MIN_DETECTIONS = 6
MIN_SPAN_S = .25
MAX_FLIGHT_S = 3.0
MAX_HITTER_DISTANCE_M = 3.
HITTER_FOOT_SIGMA_M = 1.25
INTERVAL_K = 1.96
MAX_RMS_PX = 3.


@dataclass(frozen=True)
class GroundCrossing:
    time_s: float
    position_m: Point
    covariance_m2: np.ndarray
    time_sigma_s: float
    net_clearance_m: float | None
    observed_rebound: bool


@dataclass(frozen=True)
class FlightArc:
    params: np.ndarray
    bounced: bool
    steps: int

    def positions(self, times: np.ndarray) -> np.ndarray:
        return state(self.params, times, self.bounced, self.steps)[0]


@dataclass(frozen=True)
class FlightFit:
    reason: str | None
    detections: int
    span_s: float
    rms_px: float | None = None
    scaled_rms_px: float | None = None
    start_m: tuple[float, float, float] | None = None
    speed_kmh: float | None = None
    range_kmh: tuple[float, float] | None = None
    crossing: GroundCrossing | None = None
    net_clearance_m: float | None = None
    untracked_detections: int = 0
    outlier_detections: int = 0
    arc: FlightArc | None = None
    posterior: bool = False
    first_s: float | None = None
    last_s: float | None = None
    chord_range_kmh: tuple[float, float] | None = None
    net_clearance_sigma_m: float | None = None
    peak_height_m: float | None = None
    peak_height_sigma_m: float | None = None


def integrate(position: np.ndarray, velocity: np.ndarray, times: np.ndarray, *,
              steps: int, drag: float | np.ndarray = DRAG_PER_M,
              omega_rad_s: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fourth-order Runge–Kutta with fixed, observation-aligned substeps."""
    times = np.asarray(times)
    if (omega_rad_s is None and np.ndim(drag) == 0 and times.size == 1 == position.size // 3 == velocity.size // 3
            and times.dtype == position.dtype == velocity.dtype == np.float64):
        shape = np.broadcast_shapes(position.shape[:-1], velocity.shape[:-1], times.shape)
        p, v = _integrate_single(*position.ravel().tolist(), *velocity.ravel().tolist(),
                                 float(times.ravel()[0]) / steps, steps, float(drag))
        return np.reshape(p, (*shape, 3)), np.reshape(v, (*shape, 3))
    dt = times[..., None] / steps
    shape = np.broadcast_shapes(position.shape[:-1], velocity.shape[:-1], dt.shape[:-1])
    p = np.broadcast_to(position, (*shape, 3))
    v = np.broadcast_to(velocity, p.shape)

    def acceleration(value):
        # The guard bounds exploratory steps during backward integration. It
        # is inactive in the requested physical speed domain.
        speed = np.minimum(np.sqrt(np.sum(value * value, axis=-1, keepdims=True)), 100.)
        acceleration_m_s2 = GRAVITY - drag * speed * value
        if omega_rad_s is not None:
            cross = np.cross(omega_rad_s, value)
            # S uses the spin perpendicular to the instantaneous velocity.
            # Writing lift this way is continuous at zero spin and at rest.
            spin_parameter = BALL_RADIUS_M * np.linalg.norm(cross, axis=-1, keepdims=True) / np.maximum(speed**2, 1e-12)
            acceleration_m_s2 += (LIFT_PER_M * LIFT_SLOPE * BALL_RADIUS_M / (1 + spin_parameter)) * cross
        return acceleration_m_s2

    for _ in range(steps):
        a = acceleration(v)
        v2 = v + .5 * dt * a
        b = acceleration(v2)
        v3 = v + .5 * dt * b
        c = acceleration(v3)
        v4 = v + dt * c
        p = p + dt / 6 * (v + 2*v2 + 2*v3 + v4)
        v = v + dt / 6 * (a + 2*b + 2*c + acceleration(v4))
    return p, v


def _integrate_single(px: float, py: float, pz: float, vx: float, vy: float, vz: float,
                      dt: float, steps: int, drag: float) -> tuple[list[float], list[float]]:
    """The array integrator for one state, in plain floats.

    Root finding and finite differences integrate one time at a time, where
    NumPy call overhead dominates. Every operation keeps the array path's order,
    so both paths return the same bits (see tests/test_flight.py).
    """
    gx, gy, gz = (float(value) for value in GRAVITY)

    def acceleration(x: float, y: float, z: float) -> tuple[float, float, float]:
        speed = sqrt((x * x + y * y) + z * z)
        if speed > 100.:
            speed = 100.
        k = drag * speed
        return gx - k * x, gy - k * y, gz - k * z

    half, sixth = .5 * dt, dt / 6
    for _ in range(steps):
        ax, ay, az = acceleration(vx, vy, vz)
        v2x, v2y, v2z = vx + half * ax, vy + half * ay, vz + half * az
        bx, by, bz = acceleration(v2x, v2y, v2z)
        v3x, v3y, v3z = vx + half * bx, vy + half * by, vz + half * bz
        cx, cy, cz = acceleration(v3x, v3y, v3z)
        v4x, v4y, v4z = vx + dt * cx, vy + dt * cy, vz + dt * cz
        px = px + sixth * (vx + 2 * v2x + 2 * v3x + v4x)
        py = py + sixth * (vy + 2 * v2y + 2 * v3y + v4y)
        pz = pz + sixth * (vz + 2 * v2z + 2 * v3z + v4z)
        dx, dy, dz = acceleration(v4x, v4y, v4z)
        vx = vx + sixth * (ax + 2 * bx + 2 * cx + dx)
        vy = vy + sixth * (ay + 2 * by + 2 * cy + dy)
        vz = vz + sixth * (az + 2 * bz + 2 * cz + dz)
    return [px, py, pz], [vx, vy, vz]


def project(projection: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    homogeneous = np.einsum("...ij,...j->...i", projection[..., :3], xyz) + projection[..., 3]
    depth = homogeneous[..., 2]
    return homogeneous[..., :2] / np.maximum(depth[..., None], .1), depth


@dataclass
class _Candidate:
    params: np.ndarray
    residual: np.ndarray
    cost: float
    jacobian: np.ndarray
    rms: float
    scaled_rms: float
    bounced: bool


def state(params: np.ndarray, times: np.ndarray, bounced: bool, steps: int):
    scalar_time = np.ndim(times) == 0
    times = np.atleast_1d(times)
    if not bounced:
        position, velocity = integrate(params[..., None, :3], params[..., None, 3:6], times, steps=steps)
    else:
        elapsed = times - params[..., 5, None]
        incoming = params[..., None, 2:5]
        restitution = np.stack((params[..., 7], params[..., 7], -params[..., 6]), axis=-1)
        velocity = np.where(elapsed[..., None] > 0, incoming * restitution[..., None, :], incoming)
        ground = np.concatenate((params[..., :2], np.zeros_like(params[..., :1])), axis=-1)
        position, velocity = integrate(ground[..., None, :], velocity, elapsed, steps=steps)
    return (position[..., 0, :], velocity[..., 0, :]) if scalar_time else (position, velocity)


def _ray_seed(ray: np.ndarray, times: np.ndarray) -> np.ndarray:
    # Cross-multiply the projection equations for a gravity-only trajectory.
    # The resulting linear triangulation supplies a seed for the drag fit.
    xyz = ray[..., :3]
    design = np.concatenate((xyz, xyz * times[:, None, None]), axis=-1)
    rhs = -ray[..., 3] - .5 * times[:, None]**2 * (xyz @ GRAVITY)
    return np.linalg.lstsq(design.reshape(-1, 6), rhs.ravel(), rcond=1e-8)[0]


def _height_seed(ray, times, height, hitter) -> np.ndarray:
    # Seed with intersections at a constant height. Use the earliest part of
    # the track so a possible bounce does not dominate initial velocity.
    count = min(len(times), max(4, int(np.searchsorted(times, times[0] + .30))))
    xy = np.linalg.pinv(ray[:count, :, :2]) @ (-ray[:count, :, 3:4] - height * ray[:count, :, 2:3])
    intercept, slope = np.linalg.lstsq(np.c_[np.ones(count), times[:count]], xy[..., 0], rcond=None)[0]
    if hitter is not None and np.linalg.norm(intercept - hitter) > MAX_HITTER_DISTANCE_M:
        intercept = np.asarray(hitter)
    return np.r_[intercept, height, slope, 2.]


def _rebound_seed(ray: np.ndarray, times: np.ndarray, at: float) -> np.ndarray:
    elapsed = times - at
    retention = np.where(elapsed[:, None] > 0, (.85, .85, -.70), 1.)
    xyz = ray[..., :3]
    design = np.concatenate((xyz[..., :2], xyz * (retention * elapsed[:, None])[:, None, :]), axis=-1)
    rhs = -ray[..., 3] - .5 * elapsed[:, None]**2 * (xyz @ GRAVITY)
    state = np.linalg.lstsq(design.reshape(-1, 5), rhs.ravel(), rcond=1e-8)[0]
    return np.r_[state, at, .70, .85]


def _parameter_covariance(candidate: _Candidate, sigma: np.ndarray) -> np.ndarray | None:
    # The Jacobian from least_squares downweights Huber outliers. The
    # observation noise is a floor, even when the residual happens to be tiny.
    jac = candidate.jacobian
    _, singular, vh = np.linalg.svd(jac, full_matrices=False)
    if len(singular) < jac.shape[1] or singular[-1] < singular[0] * 1e-7:
        return None
    dof = max(1, sigma.size - len(singular))
    scale = max(1., np.sum(np.minimum((candidate.residual / sigma).ravel()**2, 9.)) / dof)
    return (vh.T * (scale / singular**2)) @ vh


def _derivative(function, params):
    step = 1e-4 * np.maximum(abs(params), 1.)
    identity = np.diag(step)
    return np.stack([(function(params + d) - function(params - d)) / (2 * h)
                     for d, h in zip(identity, step, strict=True)], axis=-1)


def _ground_time(params, end, steps):
    def height(t):
        return state(params, np.asarray(t), False, steps)[0][2]

    if height(end) >= 0:
        return None
    return brentq(height, 0., end, xtol=1e-5)


def _net_clearance(params, end, bounced, steps):
    def net_offset(t):
        return state(params, np.asarray(t), bounced, steps)[0][1] - NET_Y_M

    if net_offset(0.) * net_offset(end) >= 0:
        return None
    time = brentq(net_offset, 0., end, xtol=1e-5)
    x, _, height = state(params, np.asarray(time), bounced, steps)[0]
    if not 0 <= x <= DOUBLES_WIDTH_M:
        return None
    # Straight-line tape approximation between the centre strap and posts.
    return float(height - (.914 + (1.07 - .914) * abs(2 * x / DOUBLES_WIDTH_M - 1)))


def _peak_height(params, end, bounced, steps):
    """Incoming maximum within the fitted time span."""
    if bounced:
        end = min(end, float(params[5]))
    def at(time):
        return state(params, np.asarray(time), bounced, steps)

    start, velocity = at(0.)
    if velocity[2] <= 0:
        return float(start[2])
    # At an explicit bounce, state() switches velocity to the rebound.
    if bounced and end == params[5]:
        end = np.nextafter(end, 0.)
    finish, velocity = at(end)
    if velocity[2] >= 0:
        return float(finish[2])
    apex = brentq(lambda t: at(t)[1][2], 0., end, xtol=1e-5)
    return float(at(apex)[0][2])


def _height_sigma(evaluate, params, covariance, floor_m):
    def value(trial):
        height = evaluate(trial)
        return np.nan if height is None else height

    gradient = _derivative(value, params)
    if not np.isfinite(gradient).all():
        return None
    return float(np.sqrt(max(0., gradient @ covariance @ gradient) + floor_m**2))


def fit_flight(
    times: np.ndarray, pixels: np.ndarray, cameras: list[Camera | None], sigma_px: np.ndarray, *,
    image_size: tuple[int, int], hitter_m: Point | None = None, learned_bounce_s: float | None = None,
    frame_period_s: float = 1 / 30,
    contact_height_band_m: tuple[float, float] = HEIGHT_BOUNDS,
    allow_rebound: bool = True, reject_outliers: bool = False, anchor_ground: bool = False,
    bound_rebound: bool = False, posterior_side: str | None = None,
    landing_x_bounds: tuple[float, float] = (0., DOUBLES_WIDTH_M),
    crossing_slack_s: float = 0., measure_chord: bool = False,
) -> FlightFit:
    """Fit flight from contact-relative times. Interpolated pixels must be excluded."""
    count = len(times)
    span = float(times[-1] - times[0]) if count else 0.
    if count < MIN_DETECTIONS or span + 1e-9 < MIN_SPAN_S or times[0] > .125:
        return FlightFit("too_few_detections", count, span)
    tracked = np.asarray([camera is not None for camera in cameras])
    missing = count - int(tracked.sum())
    if missing:
        supported = times[tracked]
        if (len(supported) < MIN_DETECTIONS or supported[-1] - supported[0] + 1e-9 < MIN_SPAN_S
                or supported[0] > .125):
            return FlightFit("court_untracked", len(supported),
                             float(np.ptp(supported)) if len(supported) else 0., untracked_detections=missing)
        times, pixels, sigma_px = times[tracked], pixels[tracked], sigma_px[tracked]
        cameras = [camera for camera in cameras if camera is not None]
        count, span = len(times), float(np.ptp(times))

    projections = np.stack([camera.projection for camera in cameras])
    resolution = np.asarray(image_size) / (1280, 720)
    plane_error = np.asarray([camera.plane_rms_px for camera in cameras])[:, None]
    sigma = np.hypot(sigma_px, plane_error / np.sqrt(2))
    residual_scale = np.clip(sigma_px / (2. * resolution), 1., 1.5) * resolution
    end = float(times[-1])
    steps = max(2, ceil((end + .15) / .22))
    tolerance = min(.10, max(.045, 2 * frame_period_s))
    speed_min, speed_max = SPEED_BOUNDS
    bounds_xy = np.array((DOUBLES_WIDTH_M, LENGTH_M))
    low_height, high_height = contact_height_band_m
    low_flight = np.r_[[-12., -12., low_height], [-speed_max] * 3]
    high_flight = np.r_[bounds_xy + 12, high_height, [speed_max] * 3]
    all_times = np.r_[0., times]
    ground_anchor = anchor_ground and learned_bounce_s is not None and not allow_rebound

    def candidate(seed, bounds, bounced):
        lower, upper = bounds

        def residual(params):
            xyz, velocity = state(params, all_times, bounced, steps)
            coords, start = xyz[..., 1:, :], xyz[..., 0, :]
            estimate, depth = project(projections, coords)
            speed = np.linalg.norm(velocity[..., 0, :], axis=-1)
            violation = [np.maximum(0., np.maximum(speed_min - speed, speed - speed_max)) * 10]
            priors = []
            if hitter_m is not None:
                distance = np.linalg.norm(start[..., :2] - hitter_m, axis=-1)
                violation.append(np.maximum(0., distance - MAX_HITTER_DISTANCE_M) * 30)
                # Feet constrain launch depth, with room for a stride and racket reach.
                priors.extend((start[..., axis] - hitter_m[axis]) / HITTER_FOOT_SIGMA_M for axis in (0, 1))
            if bounced:
                z = start[..., 2]
                violation.append(40 * np.maximum(0., np.maximum(low_height - z, z - high_height)))
                priors.extend(((params[..., 6] - .70) / .12, (params[..., 7] - .85) / .12))
                if learned_bounce_s is not None:
                    # Robust timing prior provides limited information without
                    # forcing the crossing onto the learned frame.
                    priors.append(np.clip((params[..., 5] - learned_bounce_s) / frame_period_s, -3., 3.))
            elif ground_anchor:
                position_at_bounce, velocity_at_bounce = state(params, np.asarray(learned_bounce_s), False, steps)
                height_sigma = np.hypot(.10, frame_period_s * velocity_at_bounce[..., 2])
                priors.append(position_at_bounce[..., 2] / height_sigma)
            errors = ((estimate - pixels) / sigma).reshape(*params.shape[:-1], -1)
            return np.concatenate((errors, np.stack(violation + priors, axis=-1),
                                   10 * np.minimum(depth - .1, 0.)), axis=-1)

        def jacobian(params):
            step = np.sqrt(np.finfo(float).eps) * np.maximum(abs(params), 1.)
            step = np.where(params + step > upper, -step, step)
            values = residual(np.vstack((params, params + np.diag(step))))
            return ((values[1:] - values[0]) / step[:, None]).T

        seed = np.clip(seed, lower + 1e-5, upper - 1e-5)
        result = least_squares(residual, seed, jac=jacobian, bounds=bounds, loss="huber", f_scale=1.5,
                               x_scale="jac", max_nfev=45, ftol=3e-4)
        params = result.x
        start, velocity = state(params, np.asarray(0.), bounced, steps)
        speed = np.linalg.norm(velocity)
        if not (low_height - .005 <= start[2] <= high_height + .005
                and speed_min - .01 <= speed <= speed_max + .01):
            return None
        if hitter_m is not None and np.linalg.norm(start[:2] - hitter_m) > MAX_HITTER_DISTANCE_M + .005:
            return None
        coords, _ = state(params, times, bounced, steps)
        if bounced and np.any(coords[:, 2] < -.12):
            return None
        estimated, depths = project(projections, coords)
        if np.any(depths <= .1):
            return None
        error = estimated - pixels
        rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
        scaled = float(np.sqrt(np.mean(np.sum((error / residual_scale)**2, axis=1))))
        prior_start = sigma.size + 1 + int(hitter_m is not None) + int(bounced)
        prior_count = 2 * int(hitter_m is not None) + (2 + int(learned_bounce_s is not None) if bounced else 0)
        prior_count += int(ground_anchor and not bounced)
        jac = np.concatenate((result.jac[:sigma.size], result.jac[prior_start:prior_start + prior_count]))
        return _Candidate(params, error, result.cost, jac, rms, scaled, bounced)

    rays = projections[:, :2, :] - pixels[..., None] * projections[:, 2:3, :]
    seeds = (_ray_seed(rays, times), _height_seed(rays, times, 1.4, hitter_m))
    free = [fit for seed in seeds if (fit := candidate(seed, (low_flight, high_flight), False)) is not None]
    smooth = min(free, key=lambda fit: fit.cost, default=None)
    limit = end + max(tolerance, crossing_slack_s)
    smooth_crossing = _ground_time(smooth.params, limit, steps) if smooth is not None else None

    # Fit a rebound when a straight flight leaves the court plane early, the
    # residual is poor, or an event detector observed a bounce in the track.
    bounced = []
    lo = max(times[2] + .001, .08)
    hi = times[-3] - .001
    if bound_rebound and learned_bounce_s is not None:
        lo = max(lo, learned_bounce_s - tolerance)
        hi = min(hi, learned_bounce_s + tolerance)
    if allow_rebound and hi - lo > .02 and (learned_bounce_s is not None or smooth is None
                          or smooth.scaled_rms > 1.8 or (smooth_crossing is not None and smooth_crossing < hi)):
        proposals = np.linspace(lo, hi, min(25, max(7, ceil((hi - lo) / frame_period_s) * 2)))
        if learned_bounce_s is not None:
            proposals = np.r_[proposals, learned_bounce_s]
        if smooth_crossing is not None:
            proposals = np.r_[proposals, smooth_crossing]
        proposals = np.unique(np.clip(np.asarray(proposals), lo + .001, hi - .001).round(4))
        lower = np.r_[[-8., -8.], [-speed_max, -speed_max, -speed_max], lo, .45, .55]
        upper = np.r_[bounds_xy + 8, [speed_max, speed_max, -.25], hi, .90, 1.]
        initial = np.clip(np.stack([_rebound_seed(rays, times, at) for at in proposals]), lower, upper)
        coords, _ = state(initial, times, True, steps)
        estimate, _ = project(projections, coords)
        scores = np.log1p(((estimate - pixels) / sigma)**2).sum(axis=(1, 2))
        ranked = initial[np.argsort(scores)]
        distinct = [seed for seed in ranked[1:] if abs(seed[5] - ranked[0, 5]) >= frame_period_s]
        for seed in [ranked[0], *distinct[:1]]:
            fit = candidate(seed, (lower, upper), True)
            if fit is not None:
                bounced.append(fit)

    # Penalize the rebound's two extra parameters. A smooth solution that
    # goes underground during the measured track is physically inadmissible.
    admissible = bounced[:]
    smooth_in_air = smooth_crossing is None or smooth_crossing >= end - .25 * frame_period_s
    if ground_anchor:
        smooth_in_air = smooth_crossing is not None and abs(smooth_crossing - learned_bounce_s) <= tolerance
    if (smooth is not None and smooth_in_air
            and (not bound_rebound or learned_bounce_s is None or end <= learned_bounce_s + tolerance)):
        admissible.append(smooth)
    penalty = 2 * np.log(2 * count)
    best = min((item for item in admissible if item.scaled_rms <= MAX_RMS_PX),
               key=lambda item: 2*item.cost + penalty * item.bounced,
               default=None)
    if best is None:
        diagnostic = min(free + bounced, key=lambda fit: fit.cost, default=None)
        if reject_outliers and diagnostic is not None:
            keep = np.linalg.norm(diagnostic.residual / residual_scale, axis=1) <= 1.5 * MAX_RMS_PX
            removed = count - int(keep.sum())
            # A model must explain the continuous flight. Refit only isolated
            # mistracks and keep the original minimum span and RMS gates.
            if (0 < removed <= max(1, int(.15 * count)) and keep[0] and keep[-1]
                    and not np.any(~keep[1:] & ~keep[:-1])):
                trimmed = fit_flight(
                    times[keep], pixels[keep], [c for c, retain in zip(cameras, keep, strict=True) if retain],
                    sigma_px[keep], image_size=image_size, hitter_m=hitter_m, learned_bounce_s=learned_bounce_s,
                    frame_period_s=frame_period_s, contact_height_band_m=contact_height_band_m,
                    allow_rebound=allow_rebound, anchor_ground=anchor_ground, bound_rebound=bound_rebound,
                )
                if trimmed.rms_px is not None and trimmed.reason in (None, "ambiguous_depth"):
                    return replace(trimmed, untracked_detections=missing, outlier_detections=removed)
        return FlightFit("fit_residual", count, span, diagnostic.rms if diagnostic else None,
                         diagnostic.scaled_rms if diagnostic else None, untracked_detections=missing)

    params = best.params
    start, velocity = state(params, np.asarray(0.), best.bounced, steps)
    speed = float(np.linalg.norm(velocity) * 3.6)
    covariance = _parameter_covariance(best, sigma)
    crossing_time = float(params[5]) if best.bounced else smooth_crossing
    net_clearance = _net_clearance(params, crossing_time or end, best.bounced, steps)
    crossing = None
    chord_range = None
    interval = None
    if covariance is not None:
        def launch_speed(trial):
            return np.linalg.norm(state(trial, np.asarray(0.), best.bounced, steps)[1]) * 3.6

        ds = _derivative(launch_speed, params)
        # Calibration error is shared across the observations. For a focal
        # prior, retain an extra 10% relative standard uncertainty.
        camera_fraction = .10 if any(camera.focal_from_prior for camera in cameras) else .02
        half_width = INTERVAL_K * np.sqrt(max(0., ds @ covariance @ ds) + (camera_fraction * speed)**2)
        if half_width <= .15 * speed:
            interval = float(speed - half_width), float(speed + half_width)
        if crossing_time is not None:
            def ground(trial):
                time = (float(trial[5]) if best.bounced else _ground_time(trial, limit + .1, steps))
                if time is None:
                    return np.full(3, np.nan)
                position, _ = state(trial, np.asarray(time), best.bounced, steps)
                return np.r_[position[:2], time]

            dx = _derivative(ground, params)
            ground_cov = dx @ covariance @ dx.T
            p, _ = state(params, np.asarray(crossing_time), best.bounced, steps)
            xy = tuple(map(float, p[:2]))
            rebound = (best.bounced and np.sum(times < crossing_time - .2*frame_period_s) >= 3
                       and np.sum(times > crossing_time + .2*frame_period_s) >= 3
                       and np.min(abs(times - crossing_time)) <= tolerance)
            if np.isfinite(ground_cov).all():
                crossing = GroundCrossing(crossing_time, xy, ground_cov[:2, :2],
                                          float(np.sqrt(max(0., ground_cov[2, 2]))), net_clearance, bool(rebound))
                if measure_chord and not any(camera.focal_from_prior for camera in cameras):
                    def chord(trial):
                        x, y, t = ground(trial)
                        origin = state(trial, np.asarray(0.), best.bounced, steps)[0]
                        return np.array((np.linalg.norm(origin - (x, y, 0.)), t))

                    distance, duration = chord(params)
                    gradients = _derivative(chord, params)
                    # Include joint position/time uncertainty and retain the
                    # independent ±1 frame allowance at each event.
                    gradients = gradients[0] - distance / duration * gradients[1]
                    radius = INTERVAL_K * np.sqrt(max(0., gradients @ covariance @ gradients)
                                                   + (.02 * distance)**2)
                    timing = 2 * frame_period_s
                    if duration > timing and np.isfinite(radius):
                        low = 3.6 * max(0., distance - radius) / (duration + timing)
                        high = 3.6 * (distance + radius) / (duration - timing)
                        if high - low <= .20 * (low + high) / 2:
                            chord_range = float(low), float(high)

    # A similarly likely, substantially different speed exposes modes that a
    # local Jacobian alone cannot see.
    for other in admissible:
        if other is best or other.scaled_rms > MAX_RMS_PX:
            continue
        delta = 2*(other.cost - best.cost) + penalty*(int(other.bounced) - int(best.bounced))
        if delta < 4. and abs(np.linalg.norm(state(other.params, np.asarray(0.), other.bounced, steps)[1])
                              * 3.6 - speed) > .15 * speed:
            interval = None
            crossing = None
            chord_range = None
            break
    posterior = False
    if interval is None and posterior_side is not None and not best.bounced and not any(
            camera.focal_from_prior for camera in cameras):
        posterior_fit = _depth_range(
            best, candidate, (low_flight, high_flight), sigma, projections, pixels, residual_scale,
            times, steps, posterior_side, hitter_m, landing_x_bounds, learned_bounce_s if ground_anchor else None,
            tolerance,
        )
        if posterior_fit is not None:
            interval, params, net_clearance = posterior_fit
            speed = sum(interval) / 2
            start = params[:3]
            if not np.allclose(params, best.params):
                crossing = None  # A selected posterior member needs its own ground covariance.
                chord_range = None
                estimated, _ = project(projections, state(params, times, False, steps)[0])
                error = estimated - pixels
                best.rms = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
                best.scaled_rms = float(np.sqrt(np.mean(np.sum((error / residual_scale)**2, axis=1))))
            posterior = True
    peak = peak_sigma = net_sigma = None
    if interval is not None and not posterior:
        # Require observed support through the net crossing or peak. A
        # predicted net clearance beyond the data retains its legacy value.
        incoming_end = min(end, crossing_time) if crossing_time is not None else end
        peak = _peak_height(params, incoming_end, best.bounced, steps)
        if covariance is not None and not any(camera.focal_from_prior for camera in cameras):
            peak_sigma = _height_sigma(lambda p: _peak_height(p, end, best.bounced, steps), params, covariance, .06)
            if net_clearance is not None and _net_clearance(params, incoming_end, best.bounced, steps) is not None:
                def supported_net(p):
                    stop = min(end, float(p[5])) if best.bounced else incoming_end
                    return _net_clearance(p, stop, best.bounced, steps)

                net_sigma = _height_sigma(supported_net, params, covariance, .08)
    return FlightFit(None if interval is not None else "ambiguous_depth", count, span, best.rms, best.scaled_rms,
                     tuple(map(float, start)), speed if interval is not None else None, interval, crossing,
                     net_clearance if interval is not None else None, untracked_detections=missing,
                     arc=FlightArc(params, best.bounced, steps), posterior=posterior,
                     first_s=float(times[0]), last_s=end, chord_range_kmh=chord_range,
                     net_clearance_sigma_m=net_sigma, peak_height_m=peak, peak_height_sigma_m=peak_sigma)


def _depth_range(best, refit, bounds, sigma, projections, pixels, residual_scale, times, steps,
                 side, hitter, landing_x_bounds, bounce_time, tolerance):
    """Approximate a joint 99% height/speed likelihood region, then truncate by physics."""
    # A fixed-height profile can follow the depth valley farther than a
    # Gaussian around one optimizer, including when it hit a height bound.
    lower, upper = bounds
    profiles = [best]
    for height in np.linspace(max(.3, lower[2]), min(3., upper[2]), 15):
        lo, hi = lower.copy(), upper.copy()
        lo[2], hi[2] = height - .0001, height + .0001
        if (fit := refit(best.params, (lo, hi), False)) is not None:
            profiles.append(fit)

    directions = ndtri(qmc.Sobol(6, scramble=True, seed=21).random_base2(7))
    directions /= np.maximum(1., np.linalg.norm(directions, axis=1, keepdims=True))
    samples = []
    for fit in profiles:
        cov = _parameter_covariance(fit, sigma)
        samples.append(fit.params[None, :])
        if cov is None:
            continue
        # Keep the profile's height fixed and explore the conditional
        # covariance of the remaining parameters, including speed extremes.
        cov = cov - np.outer(cov[:, 2], cov[2, :]) / cov[2, 2]
        values, vectors = np.linalg.eigh(cov)
        root = vectors * np.sqrt(np.maximum(0., values))
        ds = np.r_[np.zeros(3), fit.params[3:] / np.linalg.norm(fit.params[3:])]
        extreme = ds @ root
        extreme /= max(1e-12, np.linalg.norm(extreme))
        offsets = np.vstack((directions, extreme, -extreme)) @ root.T
        samples.append(fit.params + np.sqrt(9.21) * offsets)
    params = np.concatenate(samples)
    speed = 3.6 * np.linalg.norm(params[:, 3:], axis=1)
    start = params[:, :3]
    valid = ((start[:, 2] >= .3) & (start[:, 2] <= 3.) & (speed >= 20.) & (speed <= 220.)
             & ((start[:, 1] >= NET_Y_M) == (side == "near")))
    if hitter is not None:
        valid &= np.linalg.norm(start[:, :2] - hitter, axis=1) <= MAX_HITTER_DISTANCE_M
    params, speed = params[valid], speed[valid]
    if not len(params):
        return None

    positions, _ = state(params, times, False, steps)
    projected, depth = project(projections, positions)
    errors = projected - pixels
    rms = np.sqrt(np.mean(np.sum((errors / residual_scale)**2, axis=-1), axis=-1))

    def deviance(residual):
        r = abs(residual / sigma)
        return np.sum(np.where(r <= 1.5, r*r, 3*r - 2.25), axis=(-2, -1))

    keep = ((rms <= MAX_RMS_PX) & (depth > .1).all(axis=-1)
            & (positions[:, -1, 2] >= -.12) & (deviance(errors) <= deviance(best.residual) + 9.21))
    params, speed = params[keep], speed[keep]
    if not len(params):
        return None

    # Evaluate z=0 and y=net independently for each member. Checking the
    # landing side first guarantees that its horizontal flight crosses net.
    def crossing(axis, value, upper_time, increasing):
        lo, hi = np.zeros_like(upper_time), upper_time.copy()
        for _ in range(16):
            mid = (lo + hi) / 2
            pos = state(params, mid[:, None], False, 14)[0][:, 0]
            beyond = (pos[:, axis] > value) == increasing
            lo, hi = np.where(beyond, lo, mid), np.where(beyond, mid, hi)
        at = (lo + hi) / 2
        return at, state(params, at[:, None], False, 14)[0][:, 0]

    end = np.full(len(params), MAX_FLIGHT_S)
    below = state(params, end[:, None], False, 14)[0][:, 0, 2] < 0
    ground_time, ground = crossing(2, 0., end, False)
    left, right = landing_x_bounds
    keep = (below & (ground_time >= times[-1] - tolerance) & (ground[:, 0] >= left - 3.)
            & (ground[:, 0] <= right + 3.) & (ground[:, 1] >= -3.) & (ground[:, 1] <= LENGTH_M + 3.)
            & ((ground[:, 1] < NET_Y_M) == (side == "near")))
    if bounce_time is not None:
        keep &= abs(ground_time - bounce_time) <= tolerance
    params, speed, ground_time = params[keep], speed[keep], ground_time[keep]
    if not len(params):
        return None

    net_time, net = crossing(1, NET_Y_M, ground_time, side == "far")
    keep = (net[:, 2] >= .914) & (net[:, 2] <= 8.)
    # A geometric bound can make a sparse pre-net track appear precise by
    # cutting off almost the entire depth family. Require the fitted net
    # traversal to be inside the observed flight, or an observed ground anchor.
    if bounce_time is None:
        keep &= net_time <= times[-1]
    if np.count_nonzero(keep) < .15 * len(keep):
        return None
    if np.count_nonzero(keep) < 8:
        return None
    params, speed, net = params[keep], speed[keep], net[keep]
    # Add shared calibration error and allowance for the drag model, the
    # discrete profile grid, and truncation at overconfident physical limits.
    low, high = speed.min() * (1 - .075), speed.max() * (1 + .075)
    midpoint = (low + high) / 2
    if high - low > .20 * midpoint:
        return None
    index = np.argmin(abs(speed - midpoint))
    return (float(low), float(high)), params[index], float(net[index, 2] - .914)
