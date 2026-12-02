"""Confirm an airborne net pass in a stable overhead view with a visible ball shadow."""

from collections.abc import Callable, Sequence
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

from .ball import BallPoint
from .camera import CourtCameras
from .court import DOUBLES_WIDTH_M, NET_Y_M, court_corner_displacement
from .court_track import CourtTrack
from .schema import Bounce
from .video import open_video

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AirborneNetPass:
    shadow_frames: int
    minimum_separation_px: float


def _shadow_candidates(images, pixels, scale):
    """Find small transient dark blobs. The median rejects stationary court marks."""
    height, width = images[0].shape[:2]
    radius = round(240 * scale)
    x1, y1 = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int) - radius)
    x2, y2 = np.minimum((width, height), np.ceil(pixels.max(axis=0)).astype(int) + radius + 1)
    gray = np.stack([cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) for image in images])
    background = np.median(gray, axis=0).astype(np.uint8)
    for image, pixel in zip(gray, pixels, strict=True):
        dark = cv2.subtract(background, image)
        mask = (dark >= 11).astype(np.uint8)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        offsets = centers[1:] + (x1, y1) - pixel
        blob_width, blob_height, area = stats[1:, 2:].T
        lengths = np.linalg.norm(offsets, axis=1)
        small = ((area >= max(3, 4 * scale**2)) & (area <= 95 * scale**2)
                 & (np.maximum(blob_width, blob_height) <= max(5, 15 * scale))
                 & (np.maximum(blob_width, blob_height) <= 4 * np.minimum(blob_width, blob_height)))
        candidates = offsets[small & (lengths >= 27 * scale) & (lengths <= radius)]
        # A crowded difference image provides weak identity evidence.
        yield candidates if len(candidates) <= 24 else np.empty((0, 2))


def _paired_shadow(frames, offsets, scale):
    """Require a single co-moving shadow with support across the event bracket."""
    best = None
    tolerance = 4.5 * scale
    for before in np.flatnonzero((-5 <= frames) & (frames <= -2)):
        for after in np.flatnonzero((2 <= frames) & (frames <= 5)):
            for start in offsets[before]:
                deltas = offsets[after] - start
                for delta in deltas[np.linalg.norm(deltas, axis=1) <= 12 * scale * (frames[after] - frames[before])]:
                    velocity = delta / (frames[after] - frames[before])
                    offset = start - velocity * frames[before]
                    predicted = offset + frames[:, None] * velocity
                    supported = np.array([np.min(np.linalg.norm(row - point, axis=1), initial=np.inf) <= tolerance
                                          for row, point in zip(offsets, predicted, strict=True)])
                    # A fit supported mostly on one side cannot rule out a real
                    # contact in a gap. Check minimum distance through the full
                    # event bracket, including possible late event labels.
                    if (np.count_nonzero(supported & (frames < 0)) < 3
                            or np.count_nonzero(supported & (frames > 0)) < 3
                            or not np.all(supported[np.abs(frames) <= 2])):
                        continue
                    closest = float(np.clip(-offset @ velocity / max(velocity @ velocity, 1e-12), -2.5, 2.5))
                    separation = float(np.linalg.norm(offset + velocity * closest)) - tolerance
                    if separation >= 30 * scale:
                        evidence = AirborneNetPass(int(supported.sum()), separation)
                        if best is None or evidence.shadow_frames > best.shadow_frames:
                            best = evidence
    return best


def airborne_net_pass(
    bounce: Bounce, points: Sequence[BallPoint | None], cameras: CourtCameras, fps: float, *,
    start: int, stop: int, read_frames: Callable[[list[int]], list[np.ndarray]],
) -> AirborneNetPass | None:
    """Reject only a smooth net crossing paired with image evidence of elevation.

    The court-plane projection screens for a crossing. It cannot establish
    height, so it never rejects an event on its own.
    """
    frame = bounce.frame
    court = cameras.court
    calibration = court.calibration_at(frame)
    if calibration is None:
        return None
    center = calibration.project(bounce.position_px)
    if center is None or not (0 < center[0] < DOUBLES_WIDTH_M and abs(center[1] - NET_Y_M) <= 1.5):
        return None
    camera = cameras.at(frame)
    if camera is None or not camera.overhead:
        return None

    indices = list(range(max(start, frame - 5), min(stop, frame + 6)))
    offsets = np.asarray(indices) - frame
    visible = [(i - frame, p.xy) for i in indices if (p := points[i]) is not None
               and not p.interpolated and (p.quality or p.confidence or 0.) >= .4]
    if len(visible) < 8 or len(indices) < 9:
        return None
    times = np.asarray([i for i, _ in visible])
    if np.count_nonzero(times < 0) < 4 or np.count_nonzero(times > 0) < 4:
        return None
    xy = np.asarray([p for _, p in visible])
    scale = min(cameras.image_size[0]/1280, cameras.image_size[1]/720)
    poly = np.polynomial.polynomial
    coefficients = poly.polyfit(times, xy, 2)
    if np.max(np.linalg.norm(poly.polyval(times, coefficients).T - xy, axis=1)) > 3 * scale:
        return None
    boundary_pixels = poly.polyval((-2.5, 2.5), coefficients).T
    ground = [calibration.project(tuple(pixel)) for pixel in boundary_pixels]
    if any(p is None for p in ground):
        return None
    a, b = (p[1] - NET_Y_M for p in ground)
    if a * b >= 0 or min(abs(a), abs(b)) < .12 or abs(a - b) * fps / 5 < 5.:
        return None

    # Background subtraction requires a static view, including the frames
    # where the bright ball is occluded by the net.
    for index in indices:
        other = court.calibration_at(index)
        if other is None or court_corner_displacement(calibration, other) > 3 * scale:
            return None
    images = read_frames(indices)
    if len(images) != len(indices):
        return None
    projected = poly.polyval(offsets, coefficients).T
    return _paired_shadow(offsets, list(_shadow_candidates(images, projected, scale)), scale)


def exclude_airborne_net_passes(
    video: Path, bounces: list[Bounce], points: Sequence[BallPoint | None], court: CourtTrack, *,
    fps: float | None, image_size: tuple[int, int], hit_frames: Sequence[int], camera_cuts: Sequence[int],
) -> list[Bounce]:
    if fps is None or not bounces:
        return bounces
    cameras = CourtCameras(court, image_size)
    events = sorted(set(hit_frames) | {bounce.frame for bounce in bounces})
    cuts = sorted(camera_cuts)

    def read_frames(indices: list[int]) -> list[np.ndarray]:
        try:
            with open_video(video, frame_indices=indices) as (_, frames):
                return list(frames)
        except (ValueError, cv2.error):
            return []

    retained = []
    for bounce in bounces:
        event = bisect_left(events, bounce.frame)
        scene = bisect_right(cuts, bounce.frame)
        start = max(events[event - 1] + 1 if event else 0, cuts[scene - 1] if scene else 0)
        stop = min(events[event + 1] if event + 1 < len(events) else len(points),
                   cuts[scene] if scene < len(cuts) else len(points))
        evidence = airborne_net_pass(bounce, points, cameras, fps, start=start, stop=stop, read_frames=read_frames)
        if evidence is None:
            retained.append(bounce)
        else:
            logger.info("bounce %d rejected: airborne_net_pass (%d shadow frames, %.1f px separation)",
                        bounce.frame, evidence.shadow_frames, evidence.minimum_separation_px)
    return retained
