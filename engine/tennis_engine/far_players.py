"""Find a supported far-side player track within calibrated playing areas."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import dist, log, sqrt

import cv2
import numpy as np

from .camera import CourtCameras
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration, calibrate
from .court_track import CourtTrack
from .players import Box, Detection, Player, _iou, _linear_box, court_foot, player_keyframes

FAR_SAMPLE_STRIDE = 5
FAR_CROP_SCORE = .12
SEARCH_SIDELINE_M = 3.
SEARCH_RUNOFF_M = 6.5
_FAR_CORNERS = ((0., 0.), (DOUBLES_WIDTH_M, 0.), (DOUBLES_WIDTH_M, NET_Y_M), (0., NET_Y_M))
_COURT_CORNERS = (*_FAR_CORNERS[:2], (DOUBLES_WIDTH_M, LENGTH_M), (0., LENGTH_M))

ReadFrames = Callable[[Sequence[int]], Iterable[tuple[int, np.ndarray]]]
DetectPeople = Callable[..., list[Detection]]


def _landmarks(court: Calibration, points: Sequence[tuple[float, float]]) -> np.ndarray | None:
    projected = [court.unproject(point) for point in points]
    return np.asarray(projected) if all(point is not None for point in projected) else None


def search_calibrations(
    court: CourtTrack, start: int, stop: int, fps: float,
) -> dict[int, Calibration]:
    """Bridge short gaps between agreeing far halves for image search only."""
    search = {i: cal for i in range(start, stop) if (cal := court.calibration_at(i)) is not None}
    calibrated = list(search)
    for first, last in zip(calibrated, calibrated[1:]):
        if not 1 < last - first <= round(2 * fps):
            continue
        a, b = search[first], search[last]
        near_gap = _landmarks(a, _FAR_CORNERS)
        far_gap = _landmarks(b, _FAR_CORNERS)
        if near_gap is None or far_gap is None:
            continue
        span = dist(near_gap[0], near_gap[1])
        if np.linalg.norm(far_gap - near_gap, axis=1).max() > .29 * span:
            continue
        left, right = _landmarks(a, _COURT_CORNERS), _landmarks(b, _COURT_CORNERS)
        if left is None or right is None:
            continue
        guessed = {}
        for i in range(first + 1, last):
            fraction = (i - first) / (last - first)
            try:
                guessed[i] = calibrate(left + fraction * (right - left), source="geometric")
            except (ValueError, np.linalg.LinAlgError):
                break
        else:
            search.update(guessed)
    return search


@dataclass(frozen=True)
class _Region:
    box: tuple[int, int, int, int]
    baseline_px: float


def _region(image: np.ndarray, court: Calibration, *, overhead: bool) -> _Region | None:
    width_span = _landmarks(court, _FAR_CORNERS[:2])
    outline = _landmarks(court, [(x, y) for x in (-SEARCH_SIDELINE_M, DOUBLES_WIDTH_M + SEARCH_SIDELINE_M)
                                 for y in (-SEARCH_RUNOFF_M, NET_Y_M + 1.)])
    if width_span is None or outline is None:
        return None
    span = dist(*width_span)
    pad = max(18, round(span * (.10 if overhead else .25)))
    xs, ys = outline.T
    height, width = image.shape[:2]
    left, right = max(0, int(min(xs) - 15)), min(width, int(max(xs) + 16))
    top, bottom = max(0, int(min(ys) - pad)), min(height, int(max(ys) + 7))
    if right - left < 16 or bottom - top < 16:
        return None
    return _Region((left, top, right, bottom), span)


def _source_boxes(
    image: np.ndarray, crop_box: tuple[int, int, int, int], detect: DetectPeople,
    *, scale: float, minimum: float, rotation: int = 0, reject_crop_edges: bool = True,
) -> Iterable[Detection]:
    left, top, right, bottom = crop_box
    crop = image[top:bottom, left:right]
    height, width = crop.shape[:2]
    if rotation:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if rotation > 0 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    for item in detect(crop, minimum, scale=1.01 if abs(scale - 1.) < .009 else scale):
        x1, y1, x2, y2 = item.box
        if rotation > 0:
            x1, y1, x2, y2 = y1, height - x2, y2, height - x1
        elif rotation < 0:
            x1, y1, x2, y2 = width - y2, x1, width - y1, x2
        if reject_crop_edges and ((x1 < 1 and left > 0) or (x2 >= width - 1 and right < image.shape[1])
                                  or (y1 < 1 and top > 0) or (y2 >= height - 1 and bottom < image.shape[0])):
            continue
        yield Detection((left + x1, top + y1, left + x2, top + y2), item.confidence)


def _search_foot(detection: Detection, court: Calibration) -> tuple[float, float] | None:
    foot = court_foot(detection, court)
    if (foot is not None and -SEARCH_SIDELINE_M <= foot[0] <= DOUBLES_WIDTH_M + SEARCH_SIDELINE_M
            and -SEARCH_RUNOFF_M <= foot[1] < NET_Y_M):
        return foot
    return None


def _crop_people(
    image: np.ndarray, court: Calibration, detect: DetectPeople, *, overhead: bool,
) -> list[Detection]:
    region = _region(image, court, overhead=overhead)
    if region is None:
        return []
    left, top, right, bottom = region.box
    w, h = right - left, bottom - top
    scale = min(1.65 if overhead else 1.15, 1360 / max(w, h), sqrt(460_000 / (w * h)))
    detections = [
        person for rotation in ((1, -1, 0) if overhead else (0,))
        for person in _source_boxes(image, region.box, detect, scale=scale, minimum=FAR_CROP_SCORE, rotation=rotation)
        if _search_foot(person, court) is not None
    ]
    if not overhead:
        return detections
    distinct: list[Detection] = []
    for item in sorted(detections, key=lambda item: -item.confidence):
        if all(_iou(item.box, prior.box) < .42 for prior in distinct):
            distinct.append(item)
    return distinct


def _half_image(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def _fixed_overhead(
    search: dict[int, Calibration], samples: Sequence[int], cameras: CourtCameras,
) -> bool:
    if not samples or any(i not in search for i in samples):
        return False
    camera = cameras.at(samples[len(samples) // 2])
    if camera is None or not camera.overhead:
        return False
    reference = _landmarks(search[samples[0]], _FAR_CORNERS)
    if reference is None:
        return False
    for i in samples[1:]:
        points = _landmarks(search[i], _FAR_CORNERS)
        if points is None or np.linalg.norm(points - reference, axis=1).max() > .035 * dist(*reference[:2]):
            return False
    return True


def _foreground(
    image: np.ndarray, background: np.ndarray, court: Calibration,
) -> list[Detection]:
    region = _region(image, court, overhead=True)
    if region is None:
        return []
    left, top, right, bottom = (coord // 2 for coord in region.box)
    pixels = _half_image(image)[top:bottom, left:right].astype(np.float32)
    base = background[top:bottom, left:right]
    # Cast shadows mostly scale all channels together. Reject darkening unless
    # it also changes chromaticity, then require a compact body-sized component.
    gain = np.sum(pixels * base, axis=2) / np.maximum(1, np.sum(base * base, axis=2))
    chroma = np.max(np.abs(pixels - base * gain[:, :, None]), axis=2)
    mask = (((pixels - base).mean(axis=2) > 24) | ((chroma > 13) & (gain > .52))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    detections = []
    span = region.baseline_px
    for x, y, w, h, area in components[1:].tolist():
        edge = (x == 0 and left == 0) or (x + w == right - left and right == background.shape[1])
        if ((not edge and min(w, h) < 9) or not 23 <= area <= .003 * span**2
                or not .014 * span <= max(w, h) <= .12 * span):
            continue
        box = (max(0, 2 * (left + x - 2)), max(0, 2 * (top + y - 2)),
               min(2 * right, 2 * (left + x + w + 2)), min(2 * bottom, 2 * (top + y + h + 2)))
        person = Detection(box, .40)
        foot = _search_foot(person, court)
        if foot is not None and foot[1] >= -3.:
            detections.append(person)
    return detections


def _confirm_foreground(track: dict[int, Detection], read: ReadFrames, detect: DetectPeople) -> bool:
    """Require independent person evidence throughout the foreground track."""
    frames = list(track)
    indices = [frames[i] for i in np.linspace(0, len(frames) - 1, min(17, len(frames))).round().astype(int)]
    confirmed = []
    for i, image in read(indices):
        person = track[i]
        left, top, right, bottom = person.box
        extent = max(right - left, bottom - top)
        pad = round(.45 * extent + 12)
        crop = (max(0, round(left) - pad), max(0, round(top) - pad),
                min(image.shape[1], round(right) + pad), min(image.shape[0], round(bottom) + pad))
        for rotation in (1, -1, 0):
            boxes = _source_boxes(image, crop, detect, scale=min(2.5, 110 / extent), minimum=.60,
                                  rotation=rotation, reject_crop_edges=False)
            if any(_iou(person.box, box.box) >= .29 for box in boxes):
                confirmed.append(i)
                break
    return (len(confirmed) >= max(3, len(indices) // 2)
            and confirmed[0] <= indices[len(indices) // 4]
            and confirmed[-1] >= indices[3 * len(indices) // 4])


def _center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class _Observation:
    frame: int
    detection: Detection
    foot: tuple[float, float]
    extent: float
    score: float
    previous: "_Observation | None" = None


def _track(
    candidates: dict[int, list[Detection]], search: dict[int, Calibration], fps: float, *, overhead: bool,
) -> dict[int, Detection]:
    """Score connected detections and only interpolate between compatible observations."""
    max_gap = max(2, round(.62 * fps))
    nodes: list[_Observation] = []
    recent = 0
    for frame, detections in sorted(candidates.items()):
        court = search[frame]
        while recent < len(nodes) and nodes[recent].frame < frame - max_gap:
            recent += 1
        prior_count = len(nodes)
        for detection in detections:
            foot = _search_foot(detection, court)
            if foot is None:
                continue
            x, y = foot
            left, top, right, bottom = detection.box
            extent = max(bottom - top, right - left) if overhead else bottom - top
            across = _landmarks(court, ((x - .5, y), (x + .5, y)))
            if across is None:
                continue
            ratio = extent / max(dist(*across), 1.)
            if not .55 <= ratio <= 2.95:
                continue
            outside = .14 * max(0., -x, x - DOUBLES_WIDTH_M) + .185 * max(0., -y - 1.5)
            weight = .52 + detection.confidence - outside - .07 * abs(ratio - 1.5)
            node = _Observation(frame, detection, foot, extent, weight)
            for prior in nodes[recent:prior_count]:
                delay = frame - prior.frame
                elapsed = delay / fps
                metres = dist(foot, prior.foot)
                relative = dist(_center(detection.box), _center(prior.detection.box)) / ((extent + prior.extent) / 2)
                if metres > .95 + 11.5 * elapsed and relative > .30 + 3.6 * elapsed:
                    continue
                cost = (.20 * min(metres, 4.) + .22 * min(relative, 3.)
                        + .55 * abs(log(extent / prior.extent)) + .65 * max(0., delay / max_gap - .35))
                score = prior.score + weight - cost
                if score > node.score:
                    node.score, node.previous = score, prior
            nodes.append(node)

    chain = []
    node = max(nodes, key=lambda item: item.score, default=None)
    while node is not None:
        chain.append(node)
        node = node.previous
    if len(chain) < 3 or sum(node.detection.confidence >= .35 for node in chain) < 3:
        return {}

    track = {node.frame: node.detection for node in chain}
    for left, right in zip(chain[:0:-1], chain[-2::-1], strict=True):
        for frame in range(left.frame + 1, right.frame):
            if frame not in search:
                continue
            a, b = left.detection, right.detection
            fraction = (frame - left.frame) / (right.frame - left.frame)
            confidence = min(a.confidence, b.confidence)
            gap_discount = 1. - .35 * min(frame - left.frame, right.frame - frame) / max_gap
            estimate = Detection(_linear_box(a.box, b.box, fraction), confidence * gap_discount)
            if _search_foot(estimate, search[frame]) is not None:
                track[frame] = estimate
    return dict(sorted(track.items()))


# Torch releases the GIL during CPU inference, and each frame's crops are
# independent. PersonDetector gives every calling thread its own model.
_CROP_WORKERS = 3


def _crop_frames(
    frames: Iterable[tuple[int, np.ndarray]], search: dict[int, Calibration], detect: DetectPeople,
    *, overhead: bool,
) -> Iterator[tuple[int, list[Detection]]]:
    """Detect people in each frame's search region, yielding in frame order."""
    pending: deque[tuple[int, Future]] = deque()
    with ThreadPoolExecutor(max_workers=_CROP_WORKERS, thread_name_prefix="far-crops") as pool:
        for index, image in frames:
            pending.append((index, pool.submit(_crop_people, image, search[index], detect, overhead=overhead)))
            if len(pending) > 2 * _CROP_WORKERS:
                index, future = pending.popleft()
                yield index, future.result()
        while pending:
            index, future = pending.popleft()
            yield index, future.result()


def recover_far_players(
    read: ReadFrames, detect: DetectPeople, court: CourtTrack, cameras: CourtCameras,
    count: int, scene_starts: Sequence[int], *, stride: int, fps: float,
) -> dict[int, Detection]:
    result = {}
    sample_stride = min(stride, FAR_SAMPLE_STRIDE, max(1, round(.2 * fps)))
    for start, stop in zip(scene_starts, (*scene_starts[1:], count), strict=True):
        search = search_calibrations(court, start, stop, fps)
        if not search:
            continue
        # A long court gap splits the search so a later candidate cannot erase
        # a valid, independently supported player on the other side of the gap.
        sections: list[list[int]] = []
        for frame in sorted(search):
            if not sections or frame != sections[-1][-1] + 1:
                sections.append([])
            sections[-1].append(frame)
        for section in sections:
            samples = sorted(player_keyframes(section[0], section[-1] + 1, sample_stride))
            midpoint = cameras.at(section[len(section) // 2])
            overhead = midpoint is not None and midpoint.overhead
            if overhead and len(samples) >= 3:
                background_ids = np.linspace(section[0], section[-1], min(len(section), 21)).round().astype(int)
                if _fixed_overhead(search, background_ids.tolist(), cameras):
                    background_frames = [_half_image(image) for _, image in read(background_ids.tolist())]
                    background = np.median(background_frames, axis=0).astype(np.float32)
                    motion = {i: _foreground(image, background, search[i]) for i, image in read(samples)}
                    track = _track(motion, search, fps, overhead=True)
                    if track and _confirm_foreground(track, read, detect):
                        result.update(track)
                        continue
            observed = dict(_crop_frames(read(samples), search, detect, overhead=overhead))
            result.update(_track(observed, search, fps, overhead=overhead))
    return result


def merge_far_players(
    tracks: list[list[Player]], far: dict[int, Detection], court: CourtTrack, scene_starts: Sequence[int],
) -> list[list[Player]]:
    """Replace the far side while retaining the existing near and image-only tracks."""
    next_id = 1 + max((p.track_id for row in tracks for p in row), default=0)
    result = list(tracks)
    for start, stop in zip(scene_starts, (*scene_starts[1:], len(tracks)), strict=True):
        previous = None
        for frame in range(start, stop):
            if (detection := far.get(frame)) is None:
                continue
            if previous is not None and frame > previous + 1:
                next_id += 1
            calibration = court.calibration_at(frame)
            foot = _search_foot(detection, calibration) if calibration is not None else None
            retained = [p for p in tracks[frame]
                        if ((p.foot_m is not None and p.foot_m[1] >= NET_Y_M)
                            or (p.foot_m is None and _iou(p.detection.box, detection.box) < .30))]
            result[frame] = [*retained, Player(next_id, detection, foot, far_side=True)]
            previous = frame
        if previous is not None:
            next_id += 1
    return result
