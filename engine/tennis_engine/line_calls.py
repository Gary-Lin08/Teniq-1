"""Line-call thresholds shared with the review UI."""

import json
from importlib.resources import files

_LIMITS = json.loads(files(__package__).joinpath("line_call_limits.json").read_text(encoding="utf-8"))
CLOSE_MARGIN_M = _LIMITS["close_margin_m"]
MAX_HALF_WIDTH_M = _LIMITS["max_half_width_m"]


def is_close_call(distance: float, half_width: float) -> bool:
    return abs(distance) <= CLOSE_MARGIN_M and 0 <= half_width <= MAX_HALF_WIDTH_M
