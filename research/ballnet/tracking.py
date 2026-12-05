"""Fixed hysteresis tracker; reference constants use 30 fps and 1280-pixel width.

Only actual candidates are returned: weak detections can bridge a gap between
anchors, but missing candidates are never replaced with fabricated coordinates.
"""

import math
from collections import deque
from types import SimpleNamespace

HIGH, LOW, REACH = .5, .3, 3
GATE_BASE, GATE_PER_SPEED = 30., .5
REFERENCE_FPS, REFERENCE_WIDTH = 30., 1280.


def scaled_reach(fps=REFERENCE_FPS):
    """Keep the reference 100 ms neighbourhood, rounded to nearest frame."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return max(1, int(REACH * fps / REFERENCE_FPS + .5))


def expected(anchors, frame, reach=REACH):
    """Position predicted from anchors within reach, and speed in px/frame."""
    before = [f for f in range(frame - 1, frame - reach - 1, -1) if f in anchors]
    after = [f for f in range(frame + 1, frame + reach + 1) if f in anchors]
    if before and after:
        a, b = before[0], after[0]
        pa, pb = anchors[a], anchors[b]
        t = (frame - a) / (b - a)
        speed = math.dist(pa, pb) / (b - a)
        return (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t), speed
    for side in (before, after):
        if len(side) >= 2:
            a, b = side[0], side[1]
            pa, pb = anchors[a], anchors[b]
            vx, vy = (pa[0] - pb[0]) / (a - b), (pa[1] - pb[1]) / (a - b)
            return (pa[0] + vx * (frame - a), pa[1] + vy * (frame - a)), math.hypot(vx, vy)
    return None


def _select(row, anchors, i, fps, width, reach):
    if i in anchors:
        return SimpleNamespace(xy=anchors[i])
    if not row:
        return None
    guess = expected(anchors, i, reach)
    if guess is None:
        return None
    (x, y), speed = guess
    gate = GATE_BASE * width / REFERENCE_WIDTH + GATE_PER_SPEED * speed * (fps / REFERENCE_FPS)
    best = min((c for c in row if c[2] >= LOW),
               key=lambda c: math.hypot(c[0] - x, c[1] - y), default=None)
    if best is not None and math.hypot(best[0] - x, best[1] - y) <= gate:
        return SimpleNamespace(xy=(best[0], best[1]))
    return None


def track_stream(rows, *, fps=REFERENCE_FPS, width=REFERENCE_WIDTH):
    """Yield (candidate row, prediction) with bounded reach-frame lookahead."""
    reach = scaled_reach(fps)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("width must be finite and positive")
    pending, anchors = deque(), {}
    def emit():
        i, row = pending.popleft()
        result = _select(row, anchors, i, fps, width, reach)
        anchors.pop(i - reach, None)
        return row, result
    for i, row in enumerate(rows):
        pending.append((i, row))
        if row and row[0][2] >= HIGH:
            anchors[i] = (row[0][0], row[0][1])
        if len(pending) > reach:
            yield emit()
    while pending:
        yield emit()


def track(rows, *, fps=REFERENCE_FPS, width=REFERENCE_WIDTH):
    """Return the original benchmark protocol at default fps and width."""
    return [prediction for _, prediction in track_stream(rows, fps=fps, width=width)]
