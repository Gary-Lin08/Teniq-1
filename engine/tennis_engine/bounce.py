"""Detect ground-contact candidates from upward kinks in image-space trajectories."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import sqrt

import numpy as np

from .ball import BallPoint, smooth_trajectory

Pixel = tuple[float, float]
Observation = tuple[int, Pixel, Pixel | None]


@dataclass(frozen=True)
class BounceCandidate:
    frame: int
    vertical_kink_px_per_frame: float


@dataclass(frozen=True)
class BounceLocalization:
    xy: tuple[float, float]
    offset_frames: float = 0.
    covariance_px: np.ndarray | None = None
    fallback_velocities: tuple[np.ndarray, ...] = ()
    reason: str | None = None
    observation_sigma_px: Pixel | None = None


@dataclass(frozen=True)
class _FlightFit:
    coefficients: np.ndarray
    designs: tuple[np.ndarray, np.ndarray]
    residual_variance: np.ndarray
    noise_variance: np.ndarray
    noise_known: bool

    def variance_at(self, time: float, *, observation_noise: bool = True) -> np.ndarray:
        variances = []
        for axis, design in enumerate(self.designs):
            influence = time ** np.arange(design.shape[1]) @ np.linalg.pinv(design)
            noise = self.noise_variance[:, axis] if observation_noise else np.zeros(len(design))
            variances.append(influence**2 @ np.maximum(noise, self.residual_variance[axis]))
        return np.asarray(variances)


def _fit_flight(observations: list[Observation], pixel_scale: float) -> _FlightFit | None:
    if len(observations) < 4:
        return None
    times, points, noise = zip(*observations)
    xy = np.asarray(points)
    design = np.polynomial.polynomial.polyvander(times, 2)
    # Compare full and leave-one-out models on the same trimmed residual statistic.
    def solve(keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coefficients = np.zeros((3, 2))
        for axis, count in enumerate((2, 3)):
            coefficients[:count, axis] = np.linalg.lstsq(design[keep, :count], xy[keep, axis], rcond=None)[0]
        return coefficients, xy - design @ coefficients

    all_rows = np.ones(len(xy), dtype=bool)
    coefficients, residual = solve(all_rows)
    keep = all_rows
    if len(xy) >= 5:
        trimmed = np.sort(np.linalg.norm(residual, axis=1))[:-1]
        best_score = .65 * float(trimmed @ trimmed)
        for omit in range(len(xy)):
            trial = np.arange(len(xy)) != omit
            trial_coefficients, trial_residual = solve(trial)
            score = float(np.sum(trial_residual[trial]**2))
            if (score < best_score and np.linalg.norm(trial_residual[omit])
                    > max(3 * pixel_scale, 3 * sqrt(score / trial.sum()))):
                keep, coefficients, residual = trial, trial_coefficients, trial_residual
                best_score = score
    designs = (design[keep, :2], design[keep])
    if min(abs(design[keep, 1])) > 2 or np.linalg.cond(designs[1]) > 2000:
        return None
    variance = np.sum(residual[keep]**2, axis=0) / (keep.sum() - np.array([2, 3]))
    observed_sigmas = [noise[i] for i in np.flatnonzero(keep)]
    noise_known = all(sigma is not None for sigma in observed_sigmas)
    noise_variance = np.asarray([sigma or (pixel_scale, pixel_scale) for sigma in observed_sigmas])**2
    return _FlightFit(coefficients, designs, variance, noise_variance, noise_known)


def localize_bounce(
    points: Sequence[BallPoint | None], frame: int, xy: Pixel, *,
    pixel_scale: float = 1., start: int = 0, stop: int | None = None,
    observation_sigma: Callable[[BallPoint], Pixel | None] | None = None,
    require_observation_sigma: bool = False,
) -> BounceLocalization:
    """Intersect two image trajectories at a common time near an integer event anchor."""
    stop = len(points) if stop is None else stop

    def observations(indices: range) -> list[Observation]:
        result = []
        for index in indices:
            point = points[index]
            if point is not None and not point.interpolated and np.isfinite(point.xy).all():
                sigma = observation_sigma(point) if observation_sigma is not None else None
                if sigma is not None or not require_observation_sigma:
                    result.append((index - frame, point.xy, sigma))
        return result

    incoming = observations(range(frame - 1, max(start - 1, frame - 7), -1))
    outgoing = observations(range(frame + 1, min(stop, frame + 7)))

    velocities = []
    for side in (incoming, outgoing):
        nearby = [(time, point) for time, point, _ in side if abs(time) <= 3]
        if nearby:
            first, second = nearby[:2] if len(nearby) > 1 else ((0, xy), nearby[0])
            velocities.append((np.asarray(second[1]) - first[1]) / (second[0] - first[0]))

    def fallback(reason: str) -> BounceLocalization:
        return BounceLocalization(xy, fallback_velocities=tuple(velocities), reason=reason)

    left, right = (_fit_flight(side, pixel_scale) for side in (incoming, outgoing))
    if left is None or right is None:
        return fallback("insufficient_trajectory_support" if min(len(incoming), len(outgoing)) < 4
                        else "ill_conditioned_trajectory_fit")

    # Noisy curves rarely meet exactly in both coordinates. Minimize their 2D
    # disagreement at a common time and require a unique, well-separated kink.
    delta = left.coefficients - right.coefficients
    poly = np.polynomial.polynomial
    delta_velocity = poly.polyder(delta, axis=0)
    if np.max(poly.polyval((-1., 1.), delta_velocity[:, 1])) < pixel_scale:
        return fallback("ill_conditioned_trajectory_intersection")
    objective = poly.polyadd(*(poly.polymul(axis, axis) for axis in delta.T))
    derivative = poly.polyder(objective)
    # Drop round-off leading terms (e.g. an x-mismatch that is zero up to 1e-14) so
    # root finding does not depend on how the linear-algebra backend treats them.
    derivative = poly.polytrim(derivative, tol=1e-9 * float(np.max(np.abs(derivative)) or 1.))
    curvature_poly = poly.polyder(derivative)
    roots = poly.polyroots(derivative)
    minima = [float(root.real) for root in roots if abs(root.imag) < 1e-8 and -1 < root.real < 1
              and poly.polyval(root.real, curvature_poly) > 0]
    if len(minima) != 1:
        return fallback("ambiguous_trajectory_intersection" if minima else "intersection_outside_frame_bracket")
    time = minima[0]
    mismatch = poly.polyval(time, delta)
    dv = poly.polyval(time, delta_velocity)
    speed_change_sq = float(dv @ dv)
    curvature = float(poly.polyval(time, curvature_poly)) / 2
    if dv[1] < pixel_scale or curvature < speed_change_sq / 2:
        return fallback("ill_conditioned_trajectory_intersection")
    residual = left.variance_at(time, observation_noise=False) + right.variance_at(time, observation_noise=False)
    if (np.linalg.norm(mismatch) > max(3 * pixel_scale, 2 * sqrt(residual.sum()))
            or sqrt(residual @ (dv / curvature)**2) > .75):
        return fallback("inconsistent_trajectory_intersection")

    average = (left.coefficients + right.coefficients) / 2
    velocity = poly.polyval(time, poly.polyder(average, axis=0))
    # Linearize the common-time solution and the mean position. A remaining
    # separation between the two fitted positions is retained as model error.
    sensitivity = np.outer(velocity, dv / curvature)
    covariance = np.outer(mismatch, mismatch) / 4
    for fit, sign in ((left, -1), (right, 1)):
        jacobian = np.eye(2) / 2 + sign * sensitivity
        covariance += (jacobian * fit.variance_at(time)) @ jacobian.T
    observation_sigma_px = None
    if left.noise_known and right.noise_known:
        observation_sigma_px = tuple(np.sqrt(np.vstack((left.noise_variance, right.noise_variance)).mean(axis=0)))
    return BounceLocalization(tuple(poly.polyval(time, average)), time, covariance, tuple(velocities),
                              observation_sigma_px=observation_sigma_px)


def detect_bounces(
    points: Sequence[BallPoint | None], *, frame_height: int, fps: float | None
) -> list[BounceCandidate]:
    """Find sharp upward velocity changes near a downward-to-upward reversal."""
    xy = smooth_trajectory(points)
    stride = max(1, round((fps or 30) / 15))
    min_kink = 0.003 * frame_height * 30 / (fps or 30)
    refractory = max(1, round(0.16 * (fps or 30)))
    candidates: list[BounceCandidate] = []
    for index in range(stride, len(points) - stride):
        point = points[index]
        if point is None or point.interpolated:
            continue
        window = xy[index - stride:index + stride + 1]
        if not np.isfinite(window).all():
            continue
        before = (window[stride, 1] - window[0, 1]) / stride
        after = (window[-1, 1] - window[stride, 1]) / stride
        kink = float(before - after)
        # Perspective can carry both slopes in one direction despite ground contact.
        reversal = before > 0 and after < 0
        sharp_kink = kink > 2.5 * min_kink and kink > 0.7 * max(abs(before), abs(after))
        if kink >= min_kink and (reversal or sharp_kink):
            candidates.append(BounceCandidate(index, kink))

    selected: list[BounceCandidate] = []
    suppressed: set[int] = set()
    for candidate in sorted(candidates, key=lambda item: -item.vertical_kink_px_per_frame):
        if candidate.frame not in suppressed:
            selected.append(candidate)
            suppressed.update(range(candidate.frame - refractory + 1, candidate.frame + refractory))
    return sorted(selected, key=lambda item: item.frame)
