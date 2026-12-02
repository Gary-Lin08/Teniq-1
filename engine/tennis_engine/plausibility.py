"""Apply court and player constraints to proposed events."""

from collections.abc import Sequence

from .ball import BallPoint
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration
from .players import Player
from .schema import Shot
from .shots import nearby_player

HIT_SEPARATION_S = .24
BOUNCE_MARGIN_M = 3.


def plausible_bounce(point: BallPoint, fit: Calibration | None) -> bool:
    if fit is None:
        return False
    ground = fit.project(point.xy)
    if ground is None:
        return False
    x, y = ground
    margin = BOUNCE_MARGIN_M
    if not (-margin <= x <= DOUBLES_WIDTH_M + margin and -margin <= y <= LENGTH_M + margin):
        return False
    if fit.support_polygon_px is not None:
        # The crop has already restricted projection to a bounded, observed
        # court patch. A full-width net or the far runoff may be outside it.
        return True
    # The near-side floor lies below the net tape. Far-side bounces can appear
    # above the tape, so bound those by the projected far run-off instead.
    net_left, net_right = fit.unproject((0, NET_Y_M)), fit.unproject((DOUBLES_WIDTH_M, NET_Y_M))
    net_center = fit.unproject((DOUBLES_WIDTH_M / 2, NET_Y_M))
    floor = fit.unproject((x, NET_Y_M if y >= NET_Y_M else -margin))
    if floor is None or net_left is None or net_right is None or net_center is None:
        return False
    # The homography denominator is zero at the ground-plane horizon.
    horizon = fit.image_to_court[2]
    if (horizon @ (*point.xy, 1.)) * (horizon @ (*net_center, 1.)) <= 0:
        return False
    clearance = abs(net_right[0] - net_left[0]) / DOUBLES_WIDTH_M if y >= NET_Y_M else 2.
    return point.xy[1] >= floor[1] - clearance


def plausible_hits(
    shots: Sequence[Shot], points: Sequence[BallPoint | None], players: Sequence[Sequence[Player]] | None,
    *, fps: float | None,
) -> list[Shot]:
    """Verify racket reach when boxes are available and suppress close duplicates."""
    eligible = []
    for shot in shots:
        point = points[shot.frame]
        if point is None:
            continue
        boxes = players[shot.frame] if players is not None else ()
        player = nearby_player(point, boxes) if boxes else None
        if not boxes or player is not None:
            eligible.append(shot.model_copy(update={"player_id": player}))
    separation = max(1, round(HIT_SEPARATION_S * (fps or 30.)))
    suppressed: set[int] = set()
    kept = []
    for shot in sorted(eligible, key=lambda candidate: (
            -(candidate.confidence if candidate.confidence is not None else (candidate.reversal_deg or 0) / 180),
            candidate.frame,
    )):
        if shot.frame in suppressed:
            continue
        kept.append(shot)
        suppressed.update(range(shot.frame - separation + 1, shot.frame + separation))
    return sorted(kept, key=lambda shot: shot.frame)
