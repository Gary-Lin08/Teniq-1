"""Attribute sharp image-space direction changes to nearby visible players."""

from collections.abc import Sequence
from math import acos, degrees, hypot

import numpy as np

from .ball import BallPoint, smooth_trajectory
from .players import Player
from .schema import Shot


def nearby_player(point: BallPoint, players: Sequence[Player]) -> int | None:
    x, y = point.xy
    nearby = []
    for player in players:
        x1, y1, x2, y2 = player.detection.box
        height = y2 - y1
        gap_x, gap_y = max(0.0, x1 - x, x - x2), max(0.0, y1 - y, y - y2)
        if height > 0 and hypot(gap_x, gap_y) <= .6 * height:
            distance = hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y) / height
            nearby.append((distance, player.track_id))
    nearby.sort()
    if not nearby or (len(nearby) > 1 and nearby[1][0] - nearby[0][0] < .15):
        return None
    return nearby[0][1]


def detect_shots(
    points: Sequence[BallPoint | None], players: Sequence[Sequence[Player]] | None,
    *, frame_width: int, fps: float | None,
) -> list[Shot]:
    """Detect candidate racket contacts with measured ball positions. None omits the player gate for benchmarks."""
    candidates = shot_candidates(points, frame_width=frame_width, fps=fps)
    return attribute_shots(candidates, points, players, fps=fps)


def shot_candidates(
    points: Sequence[BallPoint | None], *, frame_width: int, fps: float | None,
) -> list[Shot]:
    """Find possible contacts before player gating or temporal suppression."""
    xy = smooth_trajectory(points)
    fps_for_thresholds = fps or 30.0
    stride = max(1, round(fps_for_thresholds / 15))
    min_motion = 0.004 * frame_width * 30 / fps_for_thresholds
    candidates: list[Shot] = []
    for index in range(stride, len(points) - stride):
        point = points[index]
        if point is None or point.interpolated:
            continue
        window = xy[index - stride:index + stride + 1]
        if not np.isfinite(window).all():
            continue
        before, after = (window[stride] - window[0]) / stride, (window[-1] - window[stride]) / stride
        speed_before, speed_after = float(np.linalg.norm(before)), float(np.linalg.norm(after))
        if min(speed_before, speed_after) < min_motion:
            continue
        cosine = float(before @ after) / (speed_before * speed_after)
        angle = degrees(acos(max(-1.0, min(1.0, cosine))))
        if angle < 75:
            continue
        candidates.append(Shot(frame=index, time_s=index / fps if fps is not None else None,
                               player_id=None, position_px=point.xy, reversal_deg=angle))
    return candidates


def attribute_shots(
    candidates: Sequence[Shot], points: Sequence[BallPoint | None],
    players: Sequence[Sequence[Player]] | None, *, fps: float | None,
) -> list[Shot]:
    """Gate contacts with player boxes before suppressing nearby candidates."""
    if players is not None:
        attributed = []
        for shot in candidates:
            point = points[shot.frame]
            if point is not None and (player_id := nearby_player(point, players[shot.frame])) is not None:
                attributed.append(shot.model_copy(update={"player_id": player_id}))
        candidates = attributed
    separation = max(1, round(0.16 * (fps or 30.0)))
    kept: list[Shot] = []
    suppressed: set[int] = set()
    for candidate in sorted(candidates, key=lambda shot: -shot.reversal_deg):
        if candidate.frame not in suppressed:
            kept.append(candidate)
            suppressed.update(range(candidate.frame - separation + 1, candidate.frame + separation))
    return sorted(kept, key=lambda shot: shot.frame)
