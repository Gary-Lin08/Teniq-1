"""Frame-indexed court calibration with bounded interpolation within camera segments."""

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .court import COURT_KEYPOINTS, Calibration, CourtReprojection, calibrate, project_points
from .court_alignment import CourtAlignment
from .court_keypoints import CourtFit
from .schema import Analysis, Point

COURT_STRIDE = 6
COURT_MAX_GAP = 5
COURT_NOT_TRACKED = "Measurement unreliable — court not tracked here"


@dataclass(frozen=True)
class CourtKeyframe:
    frame: int
    calibration: Calibration
    alignment: CourtAlignment | None = None


@dataclass(frozen=True)
class CourtSegment:
    start_frame: int
    end_frame: int  # inclusive
    keyframes: tuple[CourtKeyframe, ...]
    inlier_rms_px: float | None = None
    accepted_fits: int = 0
    tracking_gap: bool = False


class CourtTrack:
    """Look up calibrated frames without carrying geometry across cuts or long gaps."""

    def __init__(self, segments: Sequence[CourtSegment] = ()) -> None:
        self.segments = tuple(segments)
        self._starts = [segment.start_frame for segment in segments]
        self._frames = [[key.frame for key in segment.keyframes] for segment in segments]

    @classmethod
    def from_analysis(cls, report: Analysis) -> "CourtTrack":
        """Reconstruct the frame lookup from a validated report."""
        center = np.array([report.video.width_px, report.video.height_px]) / 2
        return cls([
            CourtSegment(
                segment.start_frame, segment.end_frame,
                tuple(CourtKeyframe(key.frame, Calibration(
                    key.corners_px, np.asarray(key.image_to_court), np.asarray(key.court_to_image),
                    key.source, key.corner_lines,
                    key.reprojection.rms_px if key.reprojection is not None else None,
                    CourtReprojection(center, key.reprojection.paint_rms_px, key.reprojection.jitter_rms_px,
                                      np.asarray(key.reprojection.warp_factor)) if key.reprojection else None,
                    key.support_polygon_px,
                ), CourtAlignment(key.alignment.median_px, key.alignment.within_4px,
                                  key.alignment.visible_samples, True) if key.alignment else None)
                      for key in segment.keyframes),
                segment.quality.median_inlier_rms_px, segment.quality.accepted_fits,
                segment.quality.tracking_gap is True,
            )
            for segment in report.court_segments
        ])

    def segment_at(self, frame: int) -> CourtSegment | None:
        index = bisect_right(self._starts, frame) - 1
        if index < 0 or frame > self.segments[index].end_frame:
            return None
        return self.segments[index]

    def calibration_at(self, frame: float) -> Calibration | None:
        index = bisect_right(self._starts, frame) - 1
        if index < 0:
            return None
        segment = self.segments[index]
        if frame > segment.end_frame or not segment.keyframes:
            return None
        if len(segment.keyframes) == 1:
            return segment.keyframes[0].calibration
        position = bisect_right(self._frames[index], frame) - 1
        if position < 0:
            return None
        left = segment.keyframes[position]
        if left.frame == frame:
            return left.calibration
        if position == len(segment.keyframes) - 1:
            return None
        right = segment.keyframes[position + 1]
        weight = (frame - left.frame) / (right.frame - left.frame)
        right_corners = np.asarray(right.calibration.corners_px)
        if left.calibration.corner_lines != right.calibration.corner_lines:
            landmarks = COURT_KEYPOINTS[:4] if left.calibration.corner_lines == "doubles" else COURT_KEYPOINTS[4:8]
            right_corners = project_points(np.asarray(landmarks), right.calibration.court_to_image)
        corners = (1 - weight) * np.asarray(left.calibration.corners_px) + weight * right_corners
        try:
            fit = calibrate(corners, left.calibration.corner_lines, source=left.calibration.source)
        except (ValueError, np.linalg.LinAlgError):
            return None
        polygons = [key.calibration.support_polygon_px for key in (left, right)
                    if key.calibration.support_polygon_px is not None]
        if len(polygons) == 2:
            area, points = cv2.intersectConvexConvex(*[np.asarray(poly, np.float32) for poly in polygons])
            if area <= 0:
                return None
            polygons = [tuple(map(tuple, points.reshape(-1, 2).astype(float)))]
        return replace(fit, support_polygon_px=polygons[0]) if polygons else fit

    def geometric_rms_at(self, frame: float, ground: Point) -> float | None:
        """Use the exact paint estimate or the worse of two subframe brackets."""
        segment = self.segment_at(frame)
        if segment is None or segment.tracking_gap or not segment.keyframes:
            return None
        index = bisect_right(self._starts, frame) - 1
        left = bisect_right(self._frames[index], frame) - 1
        if left < 0:
            return None
        keys = segment.keyframes[left:left + 1]
        if len(segment.keyframes) > 1 and keys[0].frame != frame:
            if left + 1 == len(segment.keyframes):
                return None
            keys += (segment.keyframes[left + 1],)
        errors = []
        for key in keys:
            fit = key.calibration
            if fit.source != "geometric" or fit.reprojection is None:
                return None
            pixel = fit.unproject(ground)
            if pixel is None:
                return None
            errors.append(float(fit.reprojection.rms_at(np.asarray([pixel]))[0]))
        return max(errors, default=None)

    def homography_at(self, frame: int, *, inverse: bool = False) -> np.ndarray | None:
        """Return the source-pixel to court-metre transform for a frame."""
        calibration = self.calibration_at(frame)
        if calibration is None or calibration.support_polygon_px is not None:
            return None
        return calibration.court_to_image if inverse else calibration.image_to_court


def smooth_segment(
    start: int, end: int, observations: Sequence[tuple[int, CourtFit]],
    size: tuple[int, int], *, max_gap: int = COURT_MAX_GAP, radius: int = 3, keyframe_step: int = 3,
    sampled_spans: set[tuple[int, int]] | None = None,
) -> list[CourtSegment]:
    """Smooth corner tracks with local linear fits, preserving steady camera motion."""
    if not observations:
        return [CourtSegment(start, end, ())]
    frames = np.asarray([t for t, _ in observations])
    corners = np.asarray([fit.calibration.corners_px for _, fit in observations])
    tolerance = .018 * np.hypot(*size)
    valid = np.ones(len(frames), dtype=bool)
    for i in range(1, len(frames) - 1):
        left, right = frames[i] - frames[i - 1], frames[i + 1] - frames[i]
        if max(left, right) > max_gap + 1:
            continue
        predicted = (right * corners[i - 1] + left * corners[i + 1]) / (left + right)
        error = np.linalg.norm(corners[i] - predicted, axis=1).max()
        # A bad neighbour also creates a residual. Reject only isolated jumps
        # whose bracketing observations are consistent with the local motion.
        flank_speed = np.linalg.norm(corners[i + 1] - corners[i - 1], axis=1).max() / (left + right)
        if error > max(tolerance, 2 * flank_speed * max(left, right)):
            valid[i] = False
    indices = np.flatnonzero(valid)
    result: list[CourtSegment] = []
    cursor = start
    gaps = []
    for offset, (left, right) in enumerate(zip(indices, indices[1:]), start=1):
        a, b = frames[left], frames[right]
        step = np.linalg.norm(corners[right] - corners[left], axis=1).max()
        if ((b - a > max_gap + 1 and (a, b) not in (sampled_spans or ()))
                or step > tolerance * max(2, b - a)):
            gaps.append(offset)
    for group in np.split(indices, gaps):
        if not len(group):
            continue
        times, values = frames[group], corners[group]
        first, last = int(times[0]), int(times[-1])
        if cursor < first:
            result.append(CourtSegment(cursor, first - 1, ()))
        keyframes: list[CourtKeyframe] = []
        for frame in sorted(set(range(first, last + 1, keyframe_step)) | {last}):
            lo = int(times.searchsorted(frame - radius, side="left"))
            hi = int(times.searchsorted(frame + radius, side="right"))
            offsets = times[lo:hi] - frame
            if len(offsets) < 2 or not (offsets[0] <= 0 <= offsets[-1]):
                xy = np.array([np.interp(frame, times, column) for column in values.reshape(-1, 8).T])
            else:
                weights = 1 / (1 + np.abs(offsets))
                design = np.column_stack((np.ones(len(offsets)), offsets))
                xy = np.linalg.lstsq(design * weights[:, None],
                                     values[lo:hi].reshape(-1, 8) * weights[:, None], rcond=None)[0][0]
            try:
                calibration = calibrate(xy.reshape(4, 2), source="learned")
            except (ValueError, np.linalg.LinAlgError):
                continue
            keyframes.append(CourtKeyframe(frame, calibration))
        if keyframes:
            first_key = keyframes[0].frame
            if first < first_key:
                result.append(CourtSegment(first, first_key - 1, ()))
            result.append(CourtSegment(first_key, keyframes[-1].frame, tuple(keyframes),
                                       float(np.median([observations[i][1].rms_px for i in group])),
                                       len(group)))
            cursor = keyframes[-1].frame + 1
        else:
            cursor = first
    if cursor <= end:
        result.append(CourtSegment(cursor, end, ()))
    return result


class CameraCuts:
    """Detect hard scene changes using thumbnail and colour-distribution differences."""

    def __init__(self) -> None:
        self.previous: tuple[np.ndarray, np.ndarray] | None = None
        self.moving = False

    def update(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        hist /= hist.sum()
        previous = self.previous
        self.previous = small, hist
        if previous is None:
            return False
        differences = cv2.absdiff(small, previous[0])
        difference = float(differences.mean()) / 255
        # Median of spatial tile differences discounts local motion from players.
        tiles = differences.reshape(4, 9, 4, 16, 3).mean(axis=(1, 3, 4))
        self.moving = bool(np.median(tiles) > .018 * 255)
        appearance = cv2.compareHist(hist, previous[1], cv2.HISTCMP_BHATTACHARYYA)
        return difference > .38 or (difference > .19 and appearance > .42)


class BackgroundMotion:
    """Find coherent camera movement from sparse feature tracks on 320x180 frames."""

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.transform = np.eye(3)
        self.detected = False

    def update(self, index: int, frame: np.ndarray, *, cut: bool = False) -> None:
        if self.detected:
            return
        if cut:
            self.previous = None
            self.transform = np.eye(3)
        if index % 6:
            return
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        if previous is None:
            return
        corners = cv2.goodFeaturesToTrack(previous, maxCorners=96, qualityLevel=.01, minDistance=12)
        if corners is None or len(corners) < 12:
            return
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None)
        if tracked is None or status is None:
            return
        valid = status.ravel().astype(bool)
        before, after = corners[valid, 0], tracked[valid, 0]
        if len(before) < 12:
            return
        affine, inliers = cv2.estimateAffinePartial2D(before, after, ransacReprojThreshold=1.)
        if affine is None or inliers is None:
            return
        background = before[inliers.ravel().astype(bool)]
        if len(background) < max(12, .65 * len(before)) or np.any(np.ptp(background, axis=0) < [120, 45]):
            return
        self.transform = np.vstack((affine, [0, 0, 1])) @ self.transform
        probes = np.array([[64, 36, 1], [256, 36, 1], [64, 144, 1], [256, 144, 1]])
        shift = probes @ (self.transform - np.eye(3)).T
        self.detected = bool(np.median(np.linalg.norm(shift, axis=1)) >= 2.5)


class CourtSampler:
    """Skip learned fits only during stable geometry and revisit uncertain gaps."""

    def __init__(
        self, stride: int, size: tuple[int, int], infer: Callable[[np.ndarray], CourtFit | None],
        on_fit: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self.stride = stride
        self.infer = infer
        self.on_fit = on_fit
        self.tolerance = .004 * np.hypot(*size)
        self.observations: list[tuple[int, CourtFit]] = []
        self.sampled_spans: set[tuple[int, int]] = set()
        self.pending: list[tuple[int, np.ndarray]] = []
        self.last: tuple[int, CourtFit] | None = None
        self.stable = 0
        self.motion_until = -1

    def _consistent(self, fit: CourtFit | None) -> bool:
        return fit is not None and self.last is not None and (
            np.linalg.norm(np.asarray(fit.calibration.corners_px)
                           - self.last[1].calibration.corners_px, axis=1).max() <= self.tolerance
        )

    def _record(self, index: int, frame: np.ndarray, fit: CourtFit | None) -> None:
        self.stable = self.stable + 1 if self._consistent(fit) else int(fit is not None)
        self.last = (index, fit) if fit is not None else None
        if self.last is not None:
            self.observations.append(self.last)
            if self.on_fit is not None:
                self.on_fit(index, frame)

    def _probe(self, index: int, frame: np.ndarray, *, force_dense: bool = False) -> None:
        fit = self.infer(frame)
        if self.pending:
            if not force_dense and self._consistent(fit):
                self.sampled_spans.add((self.last[0], index))
            else:
                for earlier, image in self.pending:
                    self._record(earlier, image, self.infer(image))
            self.pending.clear()
        self._record(index, frame, fit)

    def update(self, index: int, frame: np.ndarray, moving: bool) -> None:
        if moving:
            self.motion_until = index + 2
        if self.stride == 1 or index <= self.motion_until or self.stable < 4:
            self._probe(index, frame, force_dense=True)
        elif index - self.last[0] < self.stride:
            self.pending.append((index, frame))
        else:
            self._probe(index, frame)

    def finish(self, start: int, end: int, size: tuple[int, int], *, min_fits: int = 1) -> list[CourtSegment]:
        if self.pending:
            index, frame = self.pending.pop()
            self._probe(index, frame)
        segments = smooth_segment(start, end, self.observations, size, sampled_spans=self.sampled_spans)
        return [segment if segment.accepted_fits >= min(min_fits, end - start + 1)
                else CourtSegment(segment.start_frame, segment.end_frame, ()) for segment in segments]
