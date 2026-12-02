"""Link heatmap components into piecewise ballistic image-space tracks."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import exp, hypot, sqrt

import numpy as np

from .ball import BallPoint
from .court import Calibration

CANDIDATE_COUNT = 3
# Selected on games 1–7 for moving-ball F1 within 10 px on frames whose
# strongest peak was rejected. The alternate still has to form a tracklet.
RESTING_PEAK_BONUS = .65


def resting_candidates(
    candidates: Sequence[Sequence[BallPoint]], *, frame_width: int,
    calibration_at: Callable[[int], Calibration | None], static_camera: bool = False,
    min_peak: float = .38,
) -> list[list[BallPoint]]:
    """Find six-frame clusters fixed to the court before linking in-play peaks."""
    calibrations = [calibration_at(i) for i in range(len(candidates))]
    marked: list[set[int]] = [set() for _ in candidates]
    # A six-frame window makes the check local even on a long pan. Overlapping
    # windows mark the entire run, including its first and last observations.
    window = 6
    for start in range(len(candidates) - window + 1):
        pivot = calibrations[start]
        views = calibrations[start:start + window]
        if any(view is None for view in views):
            if not static_camera:
                continue
            transforms = [None] * window
        else:
            transforms = [None if view is pivot else pivot.court_to_image @ view.image_to_court
                          for view in views]
        projected = []
        for offset, transform in enumerate(transforms):
            row = []
            for index, point in enumerate(candidates[start + offset]):
                if (point.interpolated or (point.confidence or 0.) < min_peak
                        or (views[offset] is not None and not views[offset].supports_pixel(point.xy))):
                    continue
                x, y = point.xy
                if transform is not None:
                    x, y, w = transform @ (x, y, 1.)
                    if abs(w) < 1e-8:
                        continue
                    x, y = x / w, y / w
                row.append((index, x, y))
            if not row:
                break
            projected.append(row)
        if len(projected) < window:
            continue
        for index, x, y in projected[0]:
            radius = 3. * frame_width / 1280
            if pivot is not None:
                ground = pivot.project((x, y))
                if ground is not None:
                    # Image footprint of a ground-plane displacement grows
                    # toward the camera. Bound the correction for runoff.
                    far, _, near, _ = pivot.corners_px
                    depth = (y - far[1]) / max(1., near[1] - far[1])
                    radius *= float(np.clip(.65 + .70 * depth, .65, 1.35))
            cluster = [index]
            for row in projected[1:]:
                match, distance = min(((i, hypot(x - u, y - v)) for i, u, v in row),
                                      key=lambda pair: pair[1])
                if distance > radius:
                    break
                cluster.append(match)
            if len(cluster) == window:
                for offset, match in enumerate(cluster):
                    marked[start + offset].add(match)
    return [[point for i, point in enumerate(row) if i in indices]
            for row, indices in zip(candidates, marked, strict=True)]


@dataclass(frozen=True)
class TrajectoryConfig:
    # Motion is measured at 1280 px width and 30 Hz.
    min_peak: float = .38
    peak_offset: float = .63
    max_speed: float = 115.
    max_acceleration: float = 110.
    gravity: float = 1.
    acceleration_scale: float = 6.
    impact_cost: float = .65
    start_cost: float = 1.80
    stationary_cost: float = .65
    gap_cost: float = .23
    max_gap: int = 3


@dataclass(slots=True)
class _Link:
    frame: int
    point: BallPoint
    score: float
    previous: "_Link | None"
    connected: bool
    velocity: tuple[float, float] = (0., 0.)
    residual: float = 0.


def clean_candidates(
    candidates: Sequence[Sequence[BallPoint]], *, frame_width: int, fps: float | None,
    config: TrajectoryConfig = TrajectoryConfig(),
    resting: Sequence[Sequence[BallPoint]] | None = None,
    resting_peak_bonus: float = RESTING_PEAK_BONUS,
) -> list[BallPoint | None]:
    """Find the best sequence of tracklets with skip links and an explicit restart cost.

    States retain the last two observations. A constant vertical acceleration
    prior scores changes in average velocity. A capped cost allows abrupt
    impacts, while a hard limit prevents linking unrelated detections. A
    restart permits recovery after occlusion without filling the outage.
    """
    scale = frame_width / 1280
    time_step = 30 / (fps or 30)
    history: list[list[tuple[BallPoint, list[_Link]]]] = []
    prefixes: list[_Link | None] = []
    best: _Link | None = None
    for frame, peaks in enumerate(candidates):
        previous_best = best
        entries = []
        rejected = resting[frame] if resting is not None else ()
        backup_bonus = resting_peak_bonus if peaks and peaks[0] in rejected else 0.
        # Reserve the previous frame for a skip link or a trajectory break.
        prefix = prefixes[frame - 2] if frame >= 2 else None
        for point in peaks:
            if point in rejected:
                continue
            peak = point.confidence or 0.
            if peak < config.min_peak:
                continue
            emission = 3 * (peak - config.peak_offset) + backup_bonus
            start = _Link(frame, point, (prefix.score if prefix else 0.) + emission - config.start_cost,
                          prefix, False)
            links = [start]
            for earlier in range(max(0, frame - config.max_gap - 1), frame):
                gap = frame - earlier
                dt = gap * time_step
                for left, states in history[earlier]:
                    vx = (point.xy[0] - left.xy[0]) / (scale * dt)
                    vy = (point.xy[1] - left.xy[1]) / (scale * dt)
                    speed = hypot(vx, vy)
                    if speed > config.max_speed:
                        continue
                    cost = config.gap_cost * (gap - 1) + config.stationary_cost * exp(-speed / 2)
                    winner = None
                    for state in states:
                        residual = 0.
                        if state.connected:
                            span = (dt + (earlier - state.previous.frame) * time_step) / 2
                            residual = hypot(vx - state.velocity[0],
                                             vy - state.velocity[1] - config.gravity * span) / span
                            if residual > config.max_acceleration:
                                continue
                        score = state.score + emission - cost - min(
                            config.impact_cost, (residual / config.acceleration_scale) ** 2)
                        if winner is None or score > winner.score:
                            winner = _Link(frame, point, score, state, True, (vx, vy), residual)
                    if winner is not None:
                        links.append(winner)
                        if winner.score > (previous_best.score if previous_best is not None else 0.):
                            previous_best = winner
            entries.append((point, links))
        best = previous_best
        history.append(entries)
        prefixes.append(best)

    result: list[BallPoint | None] = [None] * len(candidates)
    while best is not None:
        left = best.previous if best.connected else None
        if left is None:
            best = best.previous
            continue
        gap = best.frame - left.frame
        speed = hypot(*best.velocity)
        residual = best.residual * scale
        for link in (best, left):
            if result[link.frame] is None:
                peak = link.point.confidence or 0.
                quality = peak * exp(-best.residual / 40) * (.60 + .40 * (1 - exp(-speed / 3)))
                result[link.frame] = BallPoint(link.point.xy, peak, quality=quality, residual_px=residual)
        for offset in range(1, gap):
            fraction = offset / gap
            x = left.point.xy[0] + fraction * (best.point.xy[0] - left.point.xy[0])
            y = left.point.xy[1] + fraction * (best.point.xy[1] - left.point.xy[1])
            y -= .5 * config.gravity * scale * time_step**2 * offset * (gap - offset)
            quality = min(result[left.frame].quality, result[best.frame].quality) / sqrt(gap)
            result[left.frame + offset] = BallPoint((x, y), None, True, quality, residual)
        best = left
    return result
