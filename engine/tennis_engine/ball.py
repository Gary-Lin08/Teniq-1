"""Decode heatmaps and clean a frame-indexed 2D ball trajectory."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class BallPoint:
    xy: Point
    confidence: float | None
    interpolated: bool = False
    quality: float | None = None
    residual_px: float | None = None
    area_px: int | None = None


def decode_heatmap(
    heatmap: np.ndarray,
    output_size: tuple[int, int],
    *,
    threshold: float = 0.5,
    min_area: int = 2,
    max_area: int = 100,
) -> BallPoint | None:
    """Return the strongest compact component, scaled to source pixel coordinates."""
    candidates = decode_candidates(heatmap, output_size, k=1, threshold=threshold,
                                   min_area=min_area, max_area=max_area, max_aspect=3., pixel_centers=False)
    if not candidates:
        return None
    return BallPoint(candidates[0].xy, candidates[0].confidence)


def decode_candidates(
    heatmap: np.ndarray, output_size: tuple[int, int], *, k: int = 3,
    threshold: float = .10, min_area: int = 1, max_area: int | None = None,
    max_aspect: float | None = None, pixel_centers: bool = True,
) -> list[BallPoint]:
    """Decode up to k compact components, in descending peak order."""
    if k < 1:
        raise ValueError("k must be positive")
    height, width = heatmap.shape
    binary = (heatmap >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    offset = .5 if pixel_centers else 0.
    for component in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[component])
        if (area < min_area or (max_area is not None and area > max_area)
                or (max_aspect is not None and max(w, h) > max_aspect * min(w, h))):
            continue
        mask = labels[y:y + h, x:x + w] == component
        ys, xs = np.where(mask)
        scores = heatmap[ys + y, xs + x]
        peak = float(scores.max())
        if peak <= 0:
            continue
        center = (
            float((x + offset + np.average(xs, weights=scores)) * output_size[0] / width),
            float((y + offset + np.average(ys, weights=scores)) * output_size[1] / height),
        )
        candidates.append(BallPoint(center, peak, area_px=area))
    candidates.sort(key=lambda point: point.confidence, reverse=True)
    return candidates[:k]


def interpolate_gaps(points: Sequence[BallPoint | None], max_gap: int) -> list[BallPoint | None]:
    """Fill only short, bracketed gaps and flag every synthetic observation."""
    if max_gap < 0:
        raise ValueError("max_gap must be nonnegative")
    result = list(points)
    previous: tuple[int, BallPoint] | None = None
    for index, point in enumerate(points):
        if point is None:
            continue
        if previous is not None:
            left, start = previous
            span = index - left
            if 1 < span <= max_gap + 1:
                for step in range(1, span):
                    xy = (
                        start.xy[0] + (point.xy[0] - start.xy[0]) * step / span,
                        start.xy[1] + (point.xy[1] - start.xy[1]) * step / span,
                    )
                    result[left + step] = BallPoint(xy, None, interpolated=True)
        previous = index, point
    return result


def clean_trajectory(
    points: Sequence[BallPoint | None], *, frame_width: int, fps: float | None, max_gap: int = 3
) -> list[BallPoint | None]:
    """Reject isolated large jumps and fill physically plausible short gaps."""
    jump = 0.08 * frame_width * (30.0 / fps if fps is not None else 1.0)
    observed = [index for index, point in enumerate(points) if point is not None]
    cleaned = list(points)
    for before, index, after in zip(observed, observed[1:], observed[2:]):
        if max(index - before, after - index) > max_gap + 1:
            continue
        left, current, right = points[before], points[index], points[after]
        if left is None or current is None or right is None:
            continue
        if (dist(left.xy, current.xy) > jump * (index - before)
                and dist(current.xy, right.xy) > jump * (after - index)
                and dist(left.xy, right.xy) <= jump * (after - before)):
            cleaned[index] = None

    filled = interpolate_gaps(cleaned, max_gap)
    retained = [index for index in observed if cleaned[index] is not None]
    for left, right in zip(retained, retained[1:]):
        start, end = cleaned[left], cleaned[right]
        if start is not None and end is not None and dist(start.xy, end.xy) > jump * (right - left):
            filled[left + 1:right] = [None] * (right - left - 1)
    return filled


def smooth_trajectory(points: Sequence[BallPoint | None]) -> np.ndarray:
    """Return lightly smoothed pixel positions for event detection, with NaN at gaps."""
    xy = np.full((len(points), 2), np.nan)
    for index, point in enumerate(points):
        if point is not None:
            xy[index] = point.xy
    if len(xy) >= 3:
        xy[1:-1] = np.where(
            np.isfinite(xy[:-2]) & np.isfinite(xy[2:]),
            (xy[:-2] + 6 * xy[1:-1] + xy[2:]) / 8,
            xy[1:-1],
        )
    return xy
