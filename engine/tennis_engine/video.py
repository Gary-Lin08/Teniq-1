"""Streaming OpenCV video input and nominal frame-rate metadata."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def open_video(
    path: Path, fps_override: float | None = None, *, on_frame_count: Callable[[int], None] | None = None,
    frame_indices: Sequence[int] | None = None,
) -> Iterator[
    tuple[float | None, Iterator[np.ndarray]]
]:
    """Yield BGR frames sequentially or at the supplied ascending, unique indices."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        if on_frame_count is not None:
            estimate = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            on_frame_count(int(estimate) if isfinite(estimate) and estimate > 0 else 0)
        fps = capture.get(cv2.CAP_PROP_FPS) if fps_override is None else fps_override
        if not isfinite(fps) or fps <= 0:
            if fps_override is not None:
                raise ValueError("FPS override must be positive and finite")
            fps = None
        yield fps, _read_frames(capture) if frame_indices is None else _read_selected(capture, frame_indices)
    finally:
        capture.release()


def _read_frames(capture: cv2.VideoCapture) -> Iterator[np.ndarray]:
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame


def _read_selected(capture: cv2.VideoCapture, indices: Sequence[int]) -> Iterator[np.ndarray]:
    # Advance the same decoder without retrieving BGR images for the intervening frames.
    previous = -1
    for index in indices:
        for _ in range(index - previous - 1):
            if not capture.grab():
                return
        ok, frame = capture.read()
        if not ok:
            return
        yield frame
        previous = index
