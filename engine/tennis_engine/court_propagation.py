"""Track calibrated court geometry between painted-line anchors in one camera scene."""

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from tempfile import TemporaryFile

import cv2
import numpy as np

from .court import Calibration, calibrate, project_points
from .court_alignment import (CourtAlignment, PaintDistance, estimate_reprojection, exclusion_mask,
                              paint_mask, refine_alignment)
from .court_partial import partial_alignment, partial_masks
from .court_track import CourtKeyframe, CourtSegment
from .schema import Box, Point


@dataclass(frozen=True)
class CourtObstacles:
    players: Sequence[Box] = ()
    ball: Point | None = None


# OpenCV releases the GIL in mask, distance and flow kernels. A few worker
# threads overlap that work with the sequential tracker without changing it.
_WORKERS = 3
_LOOKAHEAD = 4


class _PaintReader:
    """Load paint distances by frame, starting upcoming frames on worker threads."""

    def __init__(self, load: Callable[[int], PaintDistance], pool: Executor) -> None:
        self.load = load
        self.pool = pool
        self.pending: dict[int, Future] = {}

    def __call__(self, index: int) -> PaintDistance:
        future = self.pending.pop(index, None)
        return self.load(index) if future is None else future.result()

    def ahead(self, indices: Iterable[int]) -> None:
        for index in indices:
            if index not in self.pending:
                self.pending[index] = self.pool.submit(self.load, index)

    def clear(self) -> None:
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()


@dataclass(frozen=True)
class _MotionEstimate:
    matrix: np.ndarray
    residual_px: float


class _Motion:
    """Track static corners at reduced resolution, preferring points on the ground."""

    def __init__(self, size: tuple[int, int]) -> None:
        width, height = size
        self.size = (min(640, width), max(2, round(height * min(1., 640 / width))))
        self.scale = np.asarray(self.size) / size
        self.down = np.diag([*self.scale, 1.])
        self.up = np.diag([*(1 / self.scale), 1.])
        self.previous = None

    def update(self, frame: np.ndarray, obstacles: CourtObstacles) -> _MotionEstimate | None:
        gray = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        boxes = [tuple(np.asarray(box) * np.tile(self.scale, 2)) for box in obstacles.players]
        ball = tuple(np.asarray(obstacles.ball) * self.scale) if obstacles.ball is not None else None
        excluded = exclusion_mask(self.size, boxes, ball, padding=8)
        valid = np.full(gray.shape, 255, np.uint8) if excluded is None else ~excluded
        previous, self.previous = self.previous, (gray, valid)
        if previous is None:
            return None
        prior, prior_valid = previous
        return self._estimate(prior, gray, prior_valid, valid)

    def _estimate(self, prior, gray, prior_valid, valid) -> _MotionEstimate | None:
        width, height = self.size
        for ground_only in (True, False):
            mask = prior_valid.copy()
            if ground_only:
                mask[:round(.29 * height)] = 0
            points = cv2.goodFeaturesToTrack(prior, 120, .006, 10, mask=mask, blockSize=5)
            if points is None or len(points) < 10:
                continue
            tracked, status, _ = cv2.calcOpticalFlowPyrLK(prior, gray, points, None, maxLevel=2)
            returned, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray, prior, tracked, None, maxLevel=2)
            before, after = points[:, 0], tracked[:, 0]
            good = (status[:, 0].astype(bool) & reverse_status[:, 0].astype(bool)
                    & (np.linalg.norm(returned[:, 0] - before, axis=1) < .9)
                    & np.all((after >= 0) & (after < [width, height]), axis=1))
            col, row = after[good].astype(int).T
            good[good] = valid[row, col] != 0
            before, after = before[good], after[good]
            if len(before) < 10:
                continue
            # Small feature displacements can coexist with a few moving
            # foreground points. Avoid turning that noise into a projective
            # warp that grows outside the tracked patch.
            shifts = after - before
            stationary = np.linalg.norm(shifts, axis=1) <= .65
            if stationary.mean() >= .75:
                translation = np.eye(3)
                translation[:2, 2] = np.median(shifts[stationary], axis=0)
                inliers = stationary[:, None]
                if self._supported(translation, inliers, before):
                    return self._result(translation, inliers, before, after)
            matrix, inliers = cv2.findHomography(before, after, cv2.RANSAC, 1.25, maxIters=100)
            if self._supported(matrix, inliers, before):
                return self._result(matrix, inliers, before, after)
            affine, inliers = cv2.estimateAffinePartial2D(before, after, ransacReprojThreshold=1.25)
            if affine is not None:
                matrix = np.vstack((affine, [0., 0., 1.]))
                if self._supported(matrix, inliers, before):
                    return self._result(matrix, inliers, before, after)
        return None

    def _result(self, matrix, inliers, before, after) -> _MotionEstimate:
        keep = inliers[:, 0] != 0
        error = (project_points(before[keep], matrix) - after[keep]) / self.scale
        residual = np.sqrt(np.mean(np.sum(error ** 2, axis=1)))
        return _MotionEstimate(self.up @ matrix @ self.down, float(residual))

    def _supported(self, matrix, inliers, source) -> bool:
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return False
        accepted = source[inliers[:, 0] != 0]
        width, height = self.size
        if len(accepted) < max(10, .55 * len(source)) or np.any(np.ptp(accepted, axis=0) < [.25 * width, .13 * height]):
            return False
        probes = np.array([[0., 0.], [width, 0.], [width, height], [0., height]])
        warped = project_points(probes, matrix)
        return bool(np.all(np.linalg.norm(warped - probes, axis=1) < .11 * width)
                    and np.linalg.det(matrix) > 1e-5)


def _advance(fit: Calibration, motion: _MotionEstimate | None, *, reverse: bool) -> Calibration:
    if motion is None:
        return fit
    try:
        transform = np.linalg.inv(motion.matrix) if reverse else motion.matrix
        corners = project_points(np.asarray(fit.corners_px), transform)
        advanced = calibrate(corners, fit.corner_lines, source=fit.source, reprojection_rms_px=fit.reprojection_rms_px)
        return replace(advanced, support_polygon_px=()) if fit.support_polygon_px is not None else advanced
    except (ValueError, np.linalg.LinAlgError):
        return fit


def _measure(fit: Calibration, paint: PaintDistance) -> tuple[Calibration, CourtAlignment]:
    if fit.support_polygon_px is not None:
        return partial_alignment(fit, paint)
    return fit, paint.measure(fit.court_to_image,
                              singles_only=fit.source == "geometric" and fit.corner_lines == "singles")


class _GeometricTracker:
    """Carry one accepted hypothesis and verify any competing track frame by frame."""

    def __init__(self, seed: Calibration) -> None:
        self.fit = seed
        self.pending: Calibration | None = None
        self.streak = 0

    def update(
        self, paint: PaintDistance, motion: _MotionEstimate | None, anchor: Calibration | None,
        *, reverse: bool = False,
    ) -> tuple[Calibration, CourtAlignment]:
        limit = max(8., 3. * motion.residual_px) if motion is not None else 8.
        estimate = _advance(self.fit, motion, reverse=reverse)
        local, alignment = refine_alignment(estimate, paint)
        distant = []
        if paint.displacement(local, estimate) > limit:
            if alignment.automatic:
                distant.append(local)
            local, alignment = _measure(estimate, paint)
        if anchor is not None and (anchor.support_polygon_px is None or estimate.support_polygon_px is not None):
            anchor, quality = _measure(anchor, paint)
            if quality.automatic:
                if paint.displacement(anchor, estimate) > limit:
                    if anchor.support_polygon_px is None:
                        distant.append(anchor)
                elif not alignment.automatic or paint.rank(anchor, estimate) > paint.rank(local, estimate):
                    local, alignment = anchor, quality

        pending = None
        if self.pending is not None:
            prediction = _advance(self.pending, motion, reverse=reverse)
            continuation, quality = refine_alignment(prediction, paint, max_update_px=limit)
            if quality.automatic and paint.displacement(continuation, prediction) <= limit:
                pending = continuation
                if paint.displacement(pending, estimate) > limit:
                    distant.append(pending)
        if distant:
            challenger = max(distant, key=lambda fit: paint.rank(fit, estimate))
            baseline = max(paint.support(estimate), paint.support(local))
            if paint.support(challenger) >= baseline + .05:
                same = pending is not None and paint.displacement(challenger, pending) <= limit
                self.streak = self.streak + 1 if same else 1
                self.pending = challenger
                if self.streak == 5:
                    self.pending, self.streak = None, 0
                    self.fit = challenger
                    return _measure(challenger, paint)
            else:
                self.pending, self.streak = None, 0
        else:
            self.pending, self.streak = None, 0

        self.fit = local if alignment.automatic or alignment.trackable else estimate
        return local, alignment


def _group_frames(
    start: int, end: int, keys: Mapping[int, CourtKeyframe], anchors: Mapping[int, Calibration],
    motions: Sequence[_MotionEstimate | None], read_paint: Callable[[int], PaintDistance],
    *, breaks: set[int] | None = None, pool: Executor | None = None,
) -> Iterator[CourtSegment]:
    cursor = start
    while cursor <= end:
        tracked = cursor in keys
        stop = cursor + 1
        while stop <= end and (stop in keys) == tracked and (not breaks or stop not in breaks):
            stop += 1
        if tracked:
            keyframes = []
            legacy_rms = []
            estimates: dict[int, tuple[Calibration, CourtAlignment, list[np.ndarray]]] = {}
            for index in range(cursor, stop):
                key = keys[index]
                fit = key.calibration
                # Keep the prior segment RMS for landmark-based callers,
                # including flight. Geometric line calls use their own frame.
                if fit.reprojection is None and fit.reprojection_rms_px is not None:
                    legacy_rms.append(fit.reprojection_rms_px)
                if fit.source == "geometric":
                    adjacent = [i for i in (index - 1, index + 1) if cursor <= i < stop]
                    transforms = [motions[max(i, index) - start] for i in adjacent]
                    neighbors = [keys[i].calibration.court_to_image for i in adjacent]
                    if transforms and all(motion is not None for motion in transforms):
                        for j, (i, motion) in enumerate(zip(adjacent, transforms, strict=True)):
                            warp = motion.matrix if i < index else np.linalg.inv(motion.matrix)
                            neighbors[j] = warp @ neighbors[j]
                    elif len(neighbors) == 1:
                        neighbors = []
                    # With no complete flow bracket, use the unwarped midpoint.
                    # Constant image velocity cancels without comparing across a gap.
                    if key.alignment.automatic:
                        estimates[index] = fit, key.alignment, neighbors
                    else:
                        key = replace(key, calibration=replace(fit, reprojection_rms_px=None, reprojection=None))
                keyframes.append(key)

            # Each estimate depends only on its own frame and the input keys.
            def estimate(job: tuple[int, tuple[Calibration, CourtAlignment, list[np.ndarray]]]) -> Calibration:
                index, (fit, alignment, neighbors) = job
                return estimate_reprojection(fit, alignment, read_paint(index), neighbors=neighbors)

            updates = (pool.map if pool is not None else map)(estimate, estimates.items())
            for (index, (fit, _, _)), updated in zip(estimates.items(), updates, strict=True):
                position = index - cursor
                if fit.support_polygon_px is None or updated.reprojection is not None:
                    fit = updated
                keyframes[position] = replace(keyframes[position], calibration=fit)
            accepted = sum(index in anchors and anchors[index].source != "manual" for index in range(cursor, stop))
            yield CourtSegment(cursor, stop - 1, tuple(keyframes),
                               float(np.median(legacy_rms)) if legacy_rms else None, accepted)
        else:
            yield CourtSegment(cursor, stop - 1, (), tracking_gap=True)
        cursor = stop


def _track_partial(
    sites: Sequence[int], anchors: Mapping[int, Calibration],
    motions: Sequence[_MotionEstimate | None], start: int, stop: int,
    read_paint: Callable[[int], PaintDistance], max_span: int,
) -> dict[int, CourtKeyframe]:
    """Publish only paint-verified frames within a short motion chain from an anchor."""
    keys = {}
    boundaries = [start, *((left + right) // 2 + 1 for left, right in pairwise(sites)), stop]
    for offset, index in enumerate(sites):
        paint = read_paint(index)
        fit, alignment = partial_alignment(anchors[index], paint)
        fit = estimate_reprojection(fit, alignment, paint)
        if fit.reprojection is None:
            continue
        keys[index] = CourtKeyframe(index, fit, alignment)
        for step, boundary in ((1, boundaries[offset + 1]), (-1, boundaries[offset] - 1)):
            previous = fit
            missing = 0
            for frame in range(index + step, boundary, step):
                if abs(frame - index) > max_span:
                    break
                motion = motions[max(frame, frame - step) - start]
                paint = read_paint(frame)
                if motion is None or motion.residual_px > max(2., .0025 * max(paint.width, paint.height)):
                    break
                predicted = _advance(previous, motion, reverse=step < 0)
                if predicted is previous:
                    break
                refined, quality = refine_alignment(predicted, paint, max_update_px=6.)
                refined = estimate_reprojection(refined, quality, paint)
                if refined.reprojection is None:
                    # A short occlusion may preserve motion without supplying
                    # publishable paint. Resume only after the same checks pass.
                    missing += 1
                    if missing > 2:
                        break
                    previous = predicted
                    continue
                keys[frame] = CourtKeyframe(frame, refined, quality)
                previous, missing = refined, 0
    return keys


def _partial_breaks(keys: Mapping[int, CourtKeyframe], motions: Sequence[_MotionEstimate | None],
                    start: int, width: int, height: int) -> set[int]:
    """Avoid subframe interpolation across independently fitted, incompatible anchors."""
    breaks = set()
    for left, right in pairwise(sorted(keys)):
        if right != left + 1:
            continue
        motion = motions[right - start]
        before, after = keys[left].calibration, keys[right].calibration
        if motion is None or before.corner_lines != after.corner_lines:
            breaks.add(right)
            continue
        support = np.asarray(before.support_polygon_px)
        projected = project_points(support, motion.matrix)
        actual = project_points(project_points(support, before.image_to_court), after.court_to_image)
        delta = np.linalg.norm(projected - actual, axis=1)
        if not np.isfinite(delta).all() or np.quantile(delta, .95) > max(6., .006 * max(width, height)):
            breaks.add(right)
    return breaks


def _publishable_keys(keys: Mapping[int, CourtKeyframe], width: int, height: int) -> dict[int, CourtKeyframe]:
    # A small locally consistent grid can fit stadium rails and lettering.
    # Require an observed region of meaningful size before publishing a crop.
    minimum_area = .04 * width * height
    return {frame: key for frame, key in keys.items()
            if key.calibration.support_polygon_px is None
            or cv2.contourArea(np.asarray(key.calibration.support_polygon_px, np.float32)) >= minimum_area}


def propagate_court(
    frames: Iterable[np.ndarray], count: int, scene_starts: Sequence[int], anchors: Mapping[int, Calibration],
    obstacles_at: Callable[[int], CourtObstacles], *, on_frame: Callable[[int], None] | None = None,
    partial_max_span: int | None = None,
) -> list[CourtSegment]:
    """Decode once and propagate court fits using adjacent-frame camera motion."""
    result: list[CourtSegment] = []
    anchors = {index: replace(fit, reprojection_rms_px=None, reprojection=None)
               if fit.reprojection is not None else fit for index, fit in anchors.items()}
    ordered_anchors = sorted(anchors)
    frame_iter = iter(frames)
    with ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="court-paint") as pool:
        for first, stop in zip(scene_starts, [*scene_starts[1:], count], strict=True):
            _propagate_scene(first, stop, zip(range(first, stop), frame_iter), anchors, ordered_anchors,
                             obstacles_at, on_frame, partial_max_span, pool, result)
    return result


def _propagate_scene(
    first: int, stop: int, scene_frames: Iterable[tuple[int, np.ndarray]], anchors: Mapping[int, Calibration],
    ordered_anchors: Sequence[int], obstacles_at: Callable[[int], CourtObstacles],
    on_frame: Callable[[int], None] | None, partial_max_span: int | None, pool: Executor,
    result: list[CourtSegment],
) -> None:
    sites = [index for index in ordered_anchors if first <= index < stop]
    if not sites:
        for _ in scene_frames:
            pass
        result.append(CourtSegment(first, stop - 1, (), tracking_gap=True))
        return
    # Store one bit per pixel on disk so backward tracking can reuse the same
    # decode and memory stays bounded even for a long single camera take.
    motions: list[_MotionEstimate | None] = []
    motion = None
    keys: dict[int, CourtKeyframe] = {}
    provisional: dict[int, CourtKeyframe] = {}
    confirmed_anchors: dict[int, Calibration] = {}
    with TemporaryFile() as masks, TemporaryFile() as dark_masks:
        conventional = [index for index in sites if anchors[index].support_polygon_px is None]
        if len(conventional) >= 2:
            sites = conventional
        need_net = any(anchors[index].support_polygon_px is not None for index in sites)

        def pack(frame: np.ndarray) -> tuple[bytes, bytes | None]:
            if need_net:
                paint, dark = partial_masks(frame)
                return np.packbits(paint).tobytes(), np.packbits(dark).tobytes()
            return np.packbits(paint_mask(frame)).tobytes(), None

        def store(packed: Future) -> None:
            paint, dark = packed.result()
            masks.write(paint)
            if dark is not None:
                dark_masks.write(dark)

        packing: deque[Future] = deque()
        for index, frame in scene_frames:
            if motion is None:
                height, width = frame.shape[:2]
                motion = _Motion((width, height))
                packed_size = (width * height + 7) // 8
            elif frame.shape[:2] != (height, width):
                raise ValueError("Video frame dimensions changed during court tracking")
            packing.append(pool.submit(pack, frame))
            motions.append(motion.update(frame, obstacles_at(index)))
            if len(packing) > _LOOKAHEAD:
                store(packing.popleft())
            if on_frame is not None:
                on_frame(index)
        while packing:
            store(packing.popleft())
        masks.flush()
        dark_masks.flush()
        decoded_stop = first + len(motions)
        sites = [index for index in sites if index < decoded_stop]

        def unpack(file, index: int) -> np.ndarray:
            # Positional reads let worker threads share the file.
            packed = np.frombuffer(os.pread(file.fileno(), packed_size, (index - first) * packed_size), np.uint8)
            return np.unpackbits(packed, count=width * height).reshape(height, width) * 255

        def load_paint(index: int) -> PaintDistance:
            dark = unpack(dark_masks, index) if need_net else None
            return PaintDistance.from_mask(unpack(masks, index), obstacles_at(index).players, net_floor=dark)

        read_paint = _PaintReader(load_paint, pool)

        def sweep(indices: range) -> Iterator[int]:
            """Yield frames in tracking order while the next frames load."""
            try:
                for index in indices:
                    read_paint.ahead(indices[indices.index(index) + 1:][:_LOOKAHEAD])
                    yield index
            finally:
                read_paint.clear()

        def record(index: int, fit: Calibration, alignment: CourtAlignment) -> bool:
            accepted = alignment.automatic if fit.source == "geometric" else alignment.accepted
            if accepted and fit.support_polygon_px is not None:
                fit = estimate_reprojection(fit, alignment, read_paint(index))
                accepted = fit.reprojection is not None
            if accepted:
                keys[index] = CourtKeyframe(index, fit, alignment)
            elif fit.source == "geometric" and alignment.trackable and fit.support_polygon_px is None:
                provisional[index] = CourtKeyframe(index, fit, alignment)
            return accepted

        def refine(index: int, estimate: Calibration) -> Calibration:
            fit, alignment = refine_alignment(estimate, read_paint(index))
            if record(index, fit, alignment):
                return fit
            return estimate

        if partial_max_span is not None:
            keys = _track_partial(sites, anchors, motions, first, decoded_stop, read_paint, partial_max_span)
            keys = _publishable_keys(keys, width, height)
            breaks = _partial_breaks(keys, motions, first, width, height)
            result.extend(_group_frames(first, stop - 1, keys, anchors, motions, read_paint, breaks=breaks,
                                        pool=pool))
            return

        if any(anchors[index].source == "geometric" for index in sites):
            index = sites[0]
            seed, alignment = refine_alignment(anchors[index], read_paint(index))
            if record(index, seed, alignment):
                confirmed_anchors[index] = anchors[index]
            tracker = _GeometricTracker(seed)
            for j in sweep(range(index + 1, decoded_stop)):
                anchor = anchors.get(j)
                fit, alignment = tracker.update(read_paint(j), motions[j - first], anchor)
                if (record(j, fit, alignment) and anchor is not None
                        and fit.court_to_image is anchor.court_to_image):
                    confirmed_anchors[j] = anchor
            tracker = _GeometricTracker(seed)
            for j in sweep(range(index - 1, first - 1, -1)):
                fit, alignment = tracker.update(read_paint(j), motions[j + 1 - first], None, reverse=True)
                record(j, fit, alignment)
        else:
            boundaries = [first, *((a + b) // 2 + 1 for a, b in pairwise(sites)), decoded_stop]
            for offset, index in enumerate(sites):
                seed = refine(index, anchors[index])
                if index in keys:
                    confirmed_anchors[index] = anchors[index]
                fit = seed
                for j in sweep(range(index + 1, boundaries[offset + 1])):
                    fit = refine(j, _advance(fit, motions[j - first], reverse=False))
                fit = seed
                for j in sweep(range(index - 1, boundaries[offset] - 1, -1)):
                    fit = refine(j, _advance(fit, motions[j + 1 - first], reverse=True))
        # A baseline junction can be occluded temporarily. Bound the
        # distance to a confirmed fit and check the paint on each frame.
        for left, right in pairwise(sorted(keys)):
            keys.update((index, provisional[index]) for index in range(left + 1, right)
                        if min(index - left, right - index) <= 12 and index in provisional)
        keys = _publishable_keys(keys, width, height)
        result.extend(_group_frames(first, stop - 1, keys, confirmed_anchors, motions, read_paint, pool=pool))
