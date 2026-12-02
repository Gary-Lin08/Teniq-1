"""Measure and refine projected court lines against visible paint in source pixels."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .court import (COURT_KEYPOINTS, NET_Y_M, Calibration, CourtReprojection, calibrate, court_lines,
                    image_warp_jacobian, project_points, sidelines)

_LINES = court_lines().astype(float)
_FRACTIONS = np.linspace(0, 1, 60)[None, :, None]
_SAMPLES = (_LINES[:, :1] + _FRACTIONS * (_LINES[:, 1:] - _LINES[:, :1])).reshape(-1, 2)
_SINGLES_SAMPLES = _SAMPLES.copy()
_left, _right = sidelines("singles")
_SINGLES_SAMPLES[:2 * _FRACTIONS.shape[1], 0] = np.tile(
    np.linspace(_left, _right, _FRACTIONS.shape[1]), 2)
_LINE_INDEX = np.repeat(np.arange(len(_LINES)), _FRACTIONS.shape[1])
_HORIZONTAL = np.array([0, 1, 6, 7])
_LONGITUDINAL = np.array([2, 3, 4, 5, 8])
_MIN_SAMPLES = 60
_ROBUST_SCALE_PX = 6.
_RIDGES = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
_CORNERS = np.asarray(COURT_KEYPOINTS[:4])
_TRACK_POINTS = np.concatenate((np.asarray(COURT_KEYPOINTS), _SAMPLES))
_COURT_REGION_MARGIN_PX = 12.
_PAINT_REPROJECTION_FLOOR_PX = 1.5
_STRIPE_CENTER_NOISE_PX = np.sqrt(3.) / 2
_NORMAL_OFFSETS = np.arange(-9., 9.5, .5)


@dataclass(frozen=True)
class CourtAlignment:
    median_px: float | None
    within_4px: float
    visible_samples: int
    supported_lines: bool
    court_evidence: bool = False
    painted_alley: bool = False
    matched_fraction: float = 0.
    net_ground: bool = False

    @property
    def accepted(self) -> bool:
        return (self.visible_samples >= _MIN_SAMPLES and self.median_px is not None
                and self.median_px <= 3. and self.within_4px >= .55 and self.supported_lines)

    @property
    def automatic(self) -> bool:
        return (self.visible_samples >= _MIN_SAMPLES and self.median_px is not None
                and self.median_px <= 3. and self.within_4px >= .55 and self.court_evidence)

    @property
    def trackable(self) -> bool:
        return (self.visible_samples >= _MIN_SAMPLES and self.median_px is not None
                and self.median_px <= 3. and self.within_4px >= .65 and self.matched_fraction >= .60)


def paint_contrast(frame: np.ndarray) -> np.ndarray:
    """Measure how much brighter each pixel is than its local background."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _RIDGES, borderType=cv2.BORDER_CONSTANT)


def paint_mask(frame: np.ndarray) -> np.ndarray:
    """Find light, low-chroma ridges with a brightness threshold adapted to the frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # The lower part of a court view avoids bright sky deciding the exposure threshold.
    values = hsv[frame.shape[0] // 3::8, ::8, 2]
    brightness = max(20, int(np.percentile(values, 45)) - 12)
    contrast = paint_contrast(frame)
    neutral = cv2.inRange(hsv, (0, 0, brightness), (179, 145, 255))
    tinted = cv2.inRange(hsv, (0, 0, brightness), (179, 185, 255))
    paint = ((neutral & cv2.inRange(contrast, 6, 255)) |
             (tinted & cv2.inRange(contrast, 15, 255)))
    # Painted stripes occupy a small fraction of an image. If weak ridges
    # alone cover a large area, the distance transform mostly measures
    # proximity to surface texture and shadow edges. Use stronger ridges
    # for both proposals and tracking in that regime.
    weak = neutral & cv2.inRange(contrast, 6, 14)
    if cv2.countNonZero(weak) > .12 * weak.size:
        paint &= cv2.inRange(contrast, 20, 255)
    return paint


def exclusion_mask(
    size: tuple[int, int], boxes: Sequence[tuple[float, float, float, float]],
    ball: tuple[float, float] | None = None, *, padding: int = 0,
) -> np.ndarray | None:
    """Rasterize player boxes and, if supplied, the ball at the working resolution."""
    if not boxes and ball is None:
        return None
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for left, top, right, bottom in boxes:
        cv2.rectangle(mask, (int(np.floor(left)) - padding, int(np.floor(top)) - padding),
                      (int(np.ceil(right)) + padding, int(np.ceil(bottom)) + padding), 255, -1)
    if ball is not None:
        cv2.circle(mask, tuple(round(v) for v in ball), max(4, padding), 255, -1)
    return mask


class PaintDistance:
    """Reuse one frame's distance transform for scoring and bounded optimization."""

    def __init__(self, paint: np.ndarray, excluded: np.ndarray | None = None, *,
                 net_floor: np.ndarray | None = None) -> None:
        self.paint = paint if excluded is None else paint & ~excluded
        self.distance = cv2.distanceTransform(255 - self.paint, cv2.DIST_L2, cv2.DIST_MASK_3)
        self.excluded = excluded
        self.height, self.width = paint.shape
        self._paint_points = None
        self.net_floor = net_floor

    @classmethod
    def from_mask(cls, paint: np.ndarray, player_boxes: Sequence[tuple[float, float, float, float]], *,
                  net_floor: np.ndarray | None = None) -> "PaintDistance":
        return cls(paint, exclusion_mask(paint.shape[::-1], player_boxes, padding=3), net_floor=net_floor)

    def visible(self, points: np.ndarray) -> np.ndarray:
        x, y = points.T
        visible = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        if self.excluded is not None:
            col, row = points[visible].astype(int).T
            visible[visible] = self.excluded[row, col] == 0
        return visible

    def sample(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = np.clip(points, 0, [self.width - 1, self.height - 1]).T
        col, row = x.astype(int), y.astype(int)
        next_col, next_row = np.minimum(col + 1, self.width - 1), np.minimum(row + 1, self.height - 1)
        dx, dy = x - col, y - row
        a = self.distance[row, col]
        horizontal = self.distance[row, next_col] - a
        vertical = self.distance[next_row, col] - a
        mixed = self.distance[next_row, next_col] - a - horizontal - vertical
        return (a + horizontal * dx + vertical * dy + mixed * dx * dy,
                horizontal + mixed * dy, vertical + mixed * dx)

    def coverage(self, homography: np.ndarray, *, singles_only: bool = False) -> float:
        """Score model samples and paint in the projected court region."""
        points = project_points(_SINGLES_SAMPLES if singles_only else _SAMPLES, homography)
        visible = self.visible(points)
        model_lines = np.ones(len(_LINES), dtype=bool)
        if singles_only:
            model_lines[[2, 3]] = False
            visible &= model_lines[_LINE_INDEX]
        corners = project_points(_CORNERS, homography)
        if visible.sum() < _MIN_SAMPLES or not np.isfinite(corners).all():
            return 0.
        hits = self.sample(points[visible])[0] <= 4.
        considered = np.bincount(_LINE_INDEX[visible], minlength=len(_LINES))
        supported = np.bincount(_LINE_INDEX[visible][hits], minlength=len(_LINES))
        missing = np.count_nonzero((considered >= 18) & (supported < .25 * considered))
        recall = float(hits.mean())
        if recall == 0:
            return 0.

        if self._paint_points is None:
            # Sampling foreground pixels directly keeps the reverse check
            # bounded and preserves thin stripes regardless of their image row.
            y, x = np.nonzero(self.paint)
            stride = max(1, (len(x) + 11999) // 12000)
            self._paint_points = np.column_stack((x[::stride], y[::stride]))
        pixels = self._paint_points
        margin = _COURT_REGION_MARGIN_PX
        lower, upper = corners.min(axis=0) - margin, corners.max(axis=0) + margin
        pixels = pixels[np.all((pixels >= lower) & (pixels <= upper), axis=1)]
        inside = np.ones(len(pixels), dtype=bool)
        for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            dx, dy = end - start
            inside &= dx * (pixels[:, 1] - start[1]) - dy * (pixels[:, 0] - start[0]) >= -margin * np.hypot(dx, dy)
        pixels = pixels[inside]
        if not len(pixels):
            return 0.
        hit = np.zeros(len(pixels), dtype=bool)
        for start, end in points.reshape(len(_LINES), -1, 2)[model_lines][:, [0, -1]]:
            delta = end - start
            offset = pixels - start
            fraction = np.clip((offset[:, 0] * delta[0] + offset[:, 1] * delta[1])
                               / max(1e-8, delta @ delta), 0., 1.)
            error = offset - fraction[:, None] * delta
            hit |= (error[:, 0] ** 2 + error[:, 1] ** 2) <= 16.
        # The reverse direction distinguishes an aligned grid from one that
        # leaves extra paint in the boxes. Nets and markings can also add paint.
        return .75 * recall + .25 * float(hit.mean()) - .025 * missing

    def support(self, fit: Calibration) -> float:
        full = self.coverage(fit.court_to_image)
        if fit.source == "geometric" and fit.corner_lines == "singles":
            # A genuine singles court may lack both alleys. Keep the same
            # paint region and prefer a complete model when support is close.
            return max(full, self.coverage(fit.court_to_image, singles_only=True) - .06)
        return full

    def displacement(self, fit: Calibration, previous: Calibration) -> float:
        """Measure corner motion in view, using visible line samples for a crop."""
        now = project_points(_CORNERS, fit.court_to_image)
        before = project_points(_CORNERS, previous.court_to_image)
        bounds = [self.width, self.height]
        if ((now >= 0) & (now < bounds) & (before >= 0) & (before < bounds)).all():
            return float(np.linalg.norm(now - before, axis=1).max())
        # Far-offscreen corners can move a long way under tiny changes to a
        # homography. Test the visible footage for a discontinuity instead.
        now = project_points(_TRACK_POINTS, fit.court_to_image)
        before = project_points(_TRACK_POINTS, previous.court_to_image)
        visible = ((now >= 0) & (now < bounds)).all(axis=1) | ((before >= 0) & (before < bounds)).all(axis=1)
        shifts = np.linalg.norm(now[visible] - before[visible], axis=1)
        return float(shifts.max()) if len(shifts) and np.isfinite(shifts).all() else np.inf

    def rank(self, fit: Calibration, previous: Calibration | None) -> tuple[float, float]:
        shift = self.displacement(fit, previous) if previous is not None else 0.
        return self.support(fit) - .01 * min(1., shift / 8.), -shift

    def measure(self, homography: np.ndarray, *, singles_only: bool = False) -> CourtAlignment:
        points = project_points(_SINGLES_SAMPLES if singles_only else _SAMPLES, homography)
        visible = self.visible(points)
        if singles_only:
            visible &= ~np.isin(_LINE_INDEX, [2, 3])
        if not visible.any():
            return CourtAlignment(None, 0., 0, False)
        distances, _, _ = self.sample(points[visible])
        near = distances <= 4.
        lines = _LINE_INDEX[visible]
        considered = np.bincount(lines, minlength=len(_LINES))
        hits = np.bincount(lines[near], minlength=len(_LINES))
        # A good aggregate can hide a misplaced baseline or sideline.
        well_visible = considered >= 18
        supported = bool(hits[_HORIZONTAL].sum() >= 18 and hits[_LONGITUDINAL].sum() >= 18
                         and np.all(hits[well_visible] >= .45 * considered[well_visible]))
        matched = well_visible & (hits >= .50 * considered)
        median = float(np.median(distances))
        within = float(near.mean())
        if (median > 3. or within < .55 or matched.sum() < max(4, .60 * well_visible.sum())
                or not np.isfinite(points).all()):
            return CourtAlignment(median, within, len(distances), supported)
        # Nearby clutter is common in nets and fences. A stripe should be more
        # prominent along its own axis than on either side of it.
        sample_hits = np.zeros(len(_SAMPLES), dtype=bool)
        endpoints = points.reshape(len(_LINES), -1, 2)[:, [0, -1]]
        tangent = endpoints[:, 1] - endpoints[:, 0]
        normal = tangent[:, ::-1] * [-1, 1] / np.maximum(1., np.linalg.norm(tangent, axis=1)[:, None])
        on_line = points[visible]
        offsets = normal[lines]
        flanks = []
        for separation in (7., 12.):
            left, _, _ = self.sample(on_line + separation * offsets)
            right, _, _ = self.sample(on_line - separation * offsets)
            flanks.append(np.minimum(left, right))
        sample_hits[visible] = near & (np.maximum(*flanks) >= 2.)
        # Require actual baseline/sideline joins, and oppose two baselines or
        # trace both sides of a complete half from its baseline towards the net.
        line_hits = sample_hits.reshape(len(_LINES), -1)
        baseline = matched[:2] & (hits[:2] >= 14)
        raw = np.zeros(len(_SAMPLES), dtype=bool)
        raw[visible] = near
        raw = raw.reshape(len(_LINES), -1)
        half = np.stack((raw[2:6, :30], raw[2:6, 30:]))
        sides = (half.sum(axis=2) >= 18) & (half[:, :, :8].sum(axis=2) >= 3) & (
            half[:, :, -8:].sum(axis=2) >= 3)
        left, right = (2, 3) if singles_only else (0, 1)
        edge = np.stack((line_hits[2:6, :10], line_hits[2:6, -10:])).sum(axis=2) >= 4
        at_left, at_right = line_hits[:2, :9], line_hits[:2, -9:]
        corners = endpoints[:2].reshape(-1, 2)
        corner_visible = np.all((corners >= -3.) & (corners < [self.width + 3, self.height + 3]), axis=1)
        corner_visible &= self.sample(corners)[0] <= 4.
        if self.excluded is not None:
            x, y = np.clip(corners, 0, [self.width - 1, self.height - 1]).astype(int).T
            corner_visible &= self.excluded[y, x] == 0
        # A service line can cross a sideline but cannot terminate it. Check
        # beyond the corner along the sideline to identify true end lines.
        direction = tangent[[left + 2, right + 2]]
        direction /= np.maximum(1., np.linalg.norm(direction, axis=1)[:, None])
        outward = np.concatenate((-direction, direction))
        beyond = corners[:, None] + outward[:, None] * np.linspace(10., 32., 8)[None, :, None]
        flat = beyond.reshape(-1, 2)
        outside = self.visible(flat).reshape(4, -1)
        continuing = (self.sample(flat)[0].reshape(4, -1) <= 3.) & outside
        ends_here = (outside.sum(axis=1) < 4) | (continuing.sum(axis=1) < .65 * outside.sum(axis=1))
        boundary = (corner_visible & ends_here).reshape(2, 2)
        joins = ((edge[:, left] & boundary[:, 0] & (at_left.sum(axis=1) >= 4))
                 | (edge[:, right] & boundary[:, 1] & (at_right.sum(axis=1) >= 4)))
        dominant_baseline = np.argmax(np.linalg.norm(tangent[:2], axis=1))
        complete_half = (baseline & joins & (hits[:2] >= 24) & matched[6:8]
                         & sides[:, [0, 2]].any(axis=1) & sides[:, [1, 3]].any(axis=1))
        singles_marking = True
        if singles_only:
            # Without painted alleys, the centre service line is needed to
            # disambiguate a singles court from a strip cut out of a larger grid.
            service_t = (line_hits[[6, 7], 23:37].sum(axis=1) >= 5)
            centre_ends = np.array([line_hits[8, :12].sum(), line_hits[8, -12:].sum()])
            centre_direction = tangent[8] / max(1., np.linalg.norm(tangent[8]))
            beyond_t = endpoints[8, :, None] + (
                np.array([-1, 1])[:, None, None] * np.linspace(8., 25., 7)[None, :, None] * centre_direction
            )
            flat = beyond_t.reshape(-1, 2)
            seen_t = self.visible(flat).reshape(2, -1)
            through_t = (self.sample(flat)[0].reshape(2, -1) <= 3.) & seen_t
            ends_at_service = through_t.sum(axis=1) <= 3
            singles_marking = bool(
                line_hits[8].sum() >= 16 and np.any(service_t & (centre_ends >= 5) & ends_at_service)
            )
        evidence = ((supported or singles_only)
                    and singles_marking
                    and ((baseline.all() and joins[dominant_baseline]
                          and line_hits[dominant_baseline].sum() >= 12) or complete_half.any()))
        alley = (edge[:, 0] & edge[:, 2]) | (edge[:, 1] & edge[:, 3])
        return CourtAlignment(median, within, len(distances), supported, bool(evidence), bool(alley.any()),
                              float(matched.sum() / max(1, well_visible.sum())))


def measure_alignment(
    frame: np.ndarray, court_to_image: np.ndarray,
    player_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> CourtAlignment:
    """Report median chamfer distance and the fraction within four source pixels."""
    return PaintDistance.from_mask(paint_mask(frame), player_boxes).measure(court_to_image)


def _restrict_to_support(fit: Calibration, points: np.ndarray, visible: np.ndarray) -> None:
    if fit.support_polygon_px == ():
        visible[:] = False
    elif fit.support_polygon_px is not None:
        polygon = np.asarray(fit.support_polygon_px, dtype=np.float32)
        visible[visible] = [cv2.pointPolygonTest(polygon, tuple(p), True) >= -2.
                            for p in points[visible]]


def _stripe_profiles(paint: PaintDistance, points: np.ndarray, normals: np.ndarray,
                     on_net: np.ndarray, *, max_offset: float = 5., scale: float = 1.
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the centre of the nearest isolated stripe along its image normal."""
    profiles = points[:, None] + scale * _NORMAL_OFFSETS[None, :, None] * normals[:, None]
    indices = np.rint(profiles).astype(int)
    col, row = np.clip(indices, 0, [paint.width - 1, paint.height - 1]).transpose(2, 0, 1)
    inside = np.all((indices >= 0) & (indices < [paint.width, paint.height]), axis=(1, 2))
    if paint.excluded is not None:
        inside &= ~np.any(paint.excluded[row, col], axis=1)
    stripes = paint.paint[row, col] != 0
    if on_net.any():
        stripes[on_net] = paint.net_floor[row[on_net], col[on_net]] != 0
    nearest = np.abs(_NORMAL_OFFSETS) + (~stripes) * 100.
    peak = nearest.argmin(axis=1)
    offsets = np.arange(len(_NORMAL_OFFSETS))
    left = np.max(np.where(~stripes & (offsets < peak[:, None]), offsets, -1), axis=1)
    right = np.min(np.where(~stripes & (offsets > peak[:, None]), offsets, len(offsets)), axis=1)
    residual = scale * ((left + right) * .25 + _NORMAL_OFFSETS[0])
    inlier = (inside & (left >= 0) & (right < len(offsets))
              & ((right - left) * .5 <= 11.) & (nearest.min(axis=1) <= 4.)
              & (np.abs(residual) <= max_offset))
    return inside, inlier, residual


def center_singles_alignment(fit: Calibration, paint: PaintDistance) -> Calibration | None:
    """Fit to stripe centres, where distance to the paint mask alone is flat."""
    projected = project_points(_SINGLES_SAMPLES, fit.court_to_image)
    endpoints = projected.reshape(len(_LINES), -1, 2)[:, [0, -1]]
    tangent = endpoints[:, 1] - endpoints[:, 0]
    normals = tangent[:, ::-1] * [-1, 1] / np.maximum(1., np.linalg.norm(tangent, axis=1)[:, None])
    visible = paint.visible(projected) & ~np.isin(_LINE_INDEX, [2, 3])
    junctions = project_points(np.asarray(COURT_KEYPOINTS), fit.court_to_image)
    visible &= np.all(np.linalg.norm(projected[:, None] - junctions, axis=2) > 10., axis=1)
    points, lines = projected[visible], _LINE_INDEX[visible]
    _, keep, residual = _stripe_profiles(paint, points, normals[lines], np.zeros(len(lines), bool), max_offset=7.)
    counts = np.bincount(lines[keep], minlength=len(_LINES))
    keep &= counts[lines] >= 12
    points, lines, residual = points[keep], lines[keep], residual[keep]
    center = np.array([paint.width, paint.height]) / 2
    design = np.einsum("pi,pij->pj", normals[lines], image_warp_jacobian(points, center))
    return _fit_stripe_centers(fit, center, points, design, residual, 1. / counts[lines],
                               max_update_px=12., residual_limit_px=1.5)


def _fit_stripe_centers(fit, center, points, design, residual, base_weights, *,
                        max_update_px: float, residual_limit_px: float) -> Calibration | None:
    weights = base_weights
    for _ in range(5):
        root = np.sqrt(weights)
        delta, _, rank, singular = np.linalg.lstsq(design * root[:, None], residual * root, rcond=None)
        if rank < 8 or singular[-1] <= 1e-4 * singular[0]:
            return None
        error = design @ delta - residual
        weights = base_weights / (1. + (error / residual_limit_px)**2)

    # The normal fit is only meaningful if the observed stripe centres
    # agree with one projective grid.
    if np.quantile(np.abs(error), .90) > residual_limit_px:
        return None
    scale = max(center)
    tx, ty, xx, xy, yx, yy, px, py = delta / scale
    denormalize = np.array([[scale, 0., center[0]], [0., scale, center[1]], [0., 0., 1.]])
    warp = denormalize @ np.array([[1 + xx, xy, tx], [yx, 1 + yy, ty], [px, py, 1.]]) @ np.linalg.inv(denormalize)
    if np.quantile(np.linalg.norm(project_points(points, warp) - points, axis=1), .95) > max_update_px:
        return None
    try:
        return calibrate(project_points(np.asarray(fit.corners_px), warp), fit.corner_lines, source=fit.source)
    except (ValueError, np.linalg.LinAlgError):
        return None


def _visible_stripe_samples(
    fit: Calibration, paint: PaintDistance, endpoints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points, lines = [], []
    for index, (start, end) in enumerate(endpoints):
        if fit.corner_lines == "singles" and index in (2, 3):
            continue
        clipped, left, right = cv2.clipLine((0, 0, paint.width, paint.height),
                                            tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)))
        direction = end - start
        length = np.linalg.norm(direction)
        if not clipped or length < 1.:
            continue
        direction /= length
        distances = (np.array([left, right]) - start) @ direction
        if np.ptp(distances) < 25.:
            continue
        samples = start + np.linspace(*distances, _FRACTIONS.shape[1])[:, None] * direction
        visible = paint.visible(samples)
        _restrict_to_support(fit, samples, visible)
        points.extend(samples[visible])
        lines.extend([index] * np.count_nonzero(visible))
    return np.asarray(points).reshape(-1, 2), np.asarray(lines, dtype=int)


def _reprojection_stripes(fit: Calibration, alignment: CourtAlignment, paint: PaintDistance, *,
                          include_world: bool = False):
    """Measure isolated normal profiles with support along both court axes."""
    singles = fit.corner_lines == "singles"
    world = _SINGLES_SAMPLES if singles else _SAMPLES
    line_index = _LINE_INDEX
    horizontal = _HORIZONTAL
    net_index = len(_LINES)
    if alignment.net_ground and paint.net_floor is not None:
        left, right = sidelines(fit.corner_lines)
        x = np.linspace(left, right, _FRACTIONS.shape[1])
        world = np.vstack((world, np.column_stack((x, np.full_like(x, NET_Y_M)))))
        line_index = np.r_[line_index, np.full(len(x), net_index)]
        horizontal = np.r_[horizontal, net_index]
    projected = project_points(world, fit.court_to_image)
    visible = paint.visible(projected)
    if singles:
        visible &= ~np.isin(line_index, [2, 3])
    _restrict_to_support(fit, projected, visible)
    endpoints = projected.reshape(-1, _FRACTIONS.shape[1], 2)[:, [0, -1]]
    tangent = endpoints[:, 1] - endpoints[:, 0]
    length = np.linalg.norm(tangent, axis=1)
    normals = tangent[:, ::-1] * [-1, 1] / np.maximum(1., length[:, None])
    if fit.support_polygon_px is not None:
        # Sample clipped segments uniformly in image space. A near sideline
        # can occupy hundreds of pixels while covering very few world samples.
        points, lines = _visible_stripe_samples(fit, paint, endpoints)
        scale = max(1., max(paint.width, paint.height) / 960)
    else:
        points, lines = projected[visible], line_index[visible]
        scale = 1.
    # Exclude junctions, where a crossing stripe can dominate the normal profile.
    junctions = project_points(np.asarray(COURT_KEYPOINTS), fit.court_to_image)
    away = np.all(np.linalg.norm(points[:, None] - junctions, axis=2) > 9. * scale, axis=1)
    points, lines = points[away], lines[away]
    inside, inlier, residual = _stripe_profiles(
        paint, points, normals[lines], lines == net_index, max_offset=5. * scale, scale=scale)
    considered = np.bincount(lines[inside], minlength=len(endpoints))
    counts = np.bincount(lines[inlier], minlength=len(endpoints))
    supported = (counts >= 12) & (counts >= .50 * considered)
    if supported[horizontal].sum() < 2 or supported[_LONGITUDINAL].sum() < 2:
        return None
    keep = inlier & supported[lines]
    points, lines, residual = points[keep], lines[keep], residual[keep]
    center = np.array([paint.width, paint.height]) / 2
    # Dense samples on one painted stripe share systematic errors. Give
    # each supported stripe one unit of information, with its samples
    # supplying the geometry along the stripe.
    # The bottom of a net is less sharply defined than the centre of a
    # painted stripe. Allow twice the localization noise for that evidence.
    weights = np.where(lines == net_index, .25, 1.) / counts[lines]
    design = np.einsum("pi,pij->pj", normals[lines], image_warp_jacobian(points, center))
    matched_world = None
    if include_world:
        matched_world = (project_points(points, fit.image_to_court) if fit.support_polygon_px is not None
                         else world[visible][away][keep])
    return center, points, design, residual, weights, matched_world


def center_supported_alignment(
    fit: Calibration, alignment: CourtAlignment, paint: PaintDistance,
) -> Calibration | None:
    """Refit a hypothesis to the centers of its supported stripes."""
    stripes = _reprojection_stripes(fit, alignment, paint)
    if stripes is None:
        return None
    center, points, design, residual, weights, _ = stripes
    partial = fit.support_polygon_px is not None
    scale = max(1., max(paint.width, paint.height) / 960) if partial else 1.
    return _fit_stripe_centers(fit, center, points, design, residual, weights,
                               max_update_px=8. if partial else 12., residual_limit_px=1.5 * scale)


def estimate_reprojection(
    fit: Calibration, alignment: CourtAlignment, paint: PaintDistance, *,
    neighbors: Sequence[np.ndarray] = (),
) -> Calibration:
    """Attach uncertainty after choosing a geometric hypothesis."""
    fit = replace(fit, reprojection_rms_px=None, reprojection=None)
    if not alignment.automatic or fit.support_polygon_px == ():
        return fit
    stripes = _reprojection_stripes(fit, alignment, paint, include_world=bool(neighbors))
    if stripes is None:
        return fit
    center, points, design, residual, weights, matched_world = stripes
    residual_rms = float(np.sqrt(np.average(residual**2, weights=weights)))
    _, singular, basis = np.linalg.svd(design * np.sqrt(weights[:, None]), full_matrices=False)
    if singular[-1] <= 1e-4 * singular[0]:
        return fit
    # Allow half a pixel in each image coordinate and another half across
    # the thresholded stripe edge when localizing its centre.
    factor = basis.T * (np.hypot(_STRIPE_CENTER_NOISE_PX, residual_rms) / singular)
    jitter = 0.
    if neighbors:
        expected = np.mean([project_points(matched_world, matrix) for matrix in neighbors], axis=0)
        motion_error = np.linalg.norm(points - expected, axis=1)
        if not np.isfinite(motion_error).all():
            return fit
        jitter = float(np.sqrt(np.average(motion_error**2, weights=weights)))
    model = CourtReprojection(center, max(_PAINT_REPROJECTION_FLOOR_PX, np.sqrt(2) * residual_rms),
                              jitter, factor)
    return replace(fit, reprojection_rms_px=float(np.median(model.rms_at(points))), reprojection=model)


def refine_alignment(
    fit: Calibration, paint: PaintDistance, *, max_update_px: float = 16.,
) -> tuple[Calibration, CourtAlignment]:
    """Minimize a robust chamfer cost with damped, bounded projective updates."""
    singles_only = fit.source == "geometric" and fit.corner_lines == "singles"
    options = {"singles_only": True} if singles_only else {}
    partial = fit.support_polygon_px is not None
    if partial:
        # Imported here because the cropped validator shares PaintDistance.
        from .court_partial import partial_alignment

        fit, initial = partial_alignment(fit, paint)
        if not initial.automatic:
            return fit, initial
    else:
        initial = paint.measure(fit.court_to_image, **options)
    points = project_points(_SINGLES_SAMPLES if singles_only else _SAMPLES, fit.court_to_image)
    visible = paint.visible(points)
    if singles_only:
        visible &= ~np.isin(_LINE_INDEX, [2, 3])
    _restrict_to_support(fit, points, visible)
    if visible.sum() < _MIN_SAMPLES:
        return fit, initial
    # Freeze sample membership and keep optimization away from exclusion boundaries.
    # Otherwise stepping off the image or into a box can spuriously lower the objective.
    clearance = max_update_px + 1
    valid = visible & np.all((points >= clearance)
                             & (points < [paint.width - clearance, paint.height - clearance]), axis=1)
    if paint.excluded is not None:
        radius = int(np.ceil(clearance))
        expanded = cv2.dilate(paint.excluded, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
        col, row = points[valid].astype(int).T
        valid[valid] = expanded[row, col] == 0
    if valid.sum() < _MIN_SAMPLES:
        return fit, initial

    center = np.array([paint.width, paint.height]) / 2
    scale = max(center)
    source = points[valid]
    x, y = ((source - center) / scale).T
    ones, zeros = np.ones_like(x), np.zeros_like(x)
    u = np.column_stack((ones, zeros, x, y, zeros, zeros, zeros, zeros))
    v = np.column_stack((zeros, ones, zeros, zeros, x, y, zeros, zeros))
    denominator_jac = np.column_stack((zeros, zeros, zeros, zeros, zeros, zeros, x, y)) / scale
    norm_points = np.column_stack((x, y))
    check_points = points[visible]
    regularization = len(source) * np.array([.0005, .0005, .001, .001, .001, .001, .003, .003])
    lines = _LINE_INDEX[valid]
    line_weights = np.sqrt(np.minimum(2., 48. / np.bincount(lines)[lines]))

    def evaluate(parameters):
        denominator = 1 + denominator_jac @ parameters
        warped = (norm_points * scale + np.column_stack((u @ parameters, v @ parameters))) / denominator[:, None]
        distances, gx, gy = paint.sample(warped + center)
        scaled = np.square(distances / _ROBUST_SCALE_PX)
        weights = line_weights / np.sqrt(1. + scaled)
        cost = (np.square(line_weights) @ np.log1p(scaled)) * _ROBUST_SCALE_PX**2
        cost += (regularization * parameters) @ parameters
        jacobian = (gx[:, None] * (u - warped[:, :1] * denominator_jac)
                    + gy[:, None] * (v - warped[:, 1:] * denominator_jac)) / denominator[:, None]
        return cost, distances * weights, jacobian * weights[:, None]

    def warp(parameters):
        tx, ty, xx, xy, yx, yy, px, py = parameters / scale
        normalize = np.array([[1 / scale, 0, -center[0] / scale],
                              [0, 1 / scale, -center[1] / scale], [0, 0, 1.]])
        denormalize = np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1.]])
        return denormalize @ np.array([[1 + xx, xy, tx], [yx, 1 + yy, ty], [px, py, 1.]]) @ normalize

    parameters = np.zeros(8)
    cost, residual, jacobian = evaluate(parameters)
    for _ in range(8):
        delta = np.linalg.solve(jacobian.T @ jacobian + np.diag(regularization),
                                -jacobian.T @ residual - regularization * parameters)
        if np.linalg.norm(delta) < .12:
            break
        for fraction in (1., .5, .25):
            candidate = parameters + fraction * delta
            update = warp(candidate)
            displacement = project_points(check_points, update) - check_points
            if not np.all(np.linalg.norm(displacement, axis=1) <= max_update_px):
                continue
            new_cost, new_residual, new_jacobian = evaluate(candidate)
            if new_cost < cost - .01:
                parameters, cost = candidate, new_cost
                residual, jacobian = new_residual, new_jacobian
                break
        else:
            break

    if not parameters.any():
        return fit, initial
    corners = project_points(np.asarray(fit.corners_px), warp(parameters))
    try:
        rms = fit.reprojection_rms_px if fit.reprojection is None else None
        refined = calibrate(corners, fit.corner_lines, source=fit.source, reprojection_rms_px=rms)
    except (ValueError, np.linalg.LinAlgError):
        return fit, initial
    if partial:
        refined, result = partial_alignment(refined, paint)
    else:
        result = paint.measure(refined.court_to_image, **options)
    if (result.median_px is None or result.median_px > initial.median_px + .5
            or result.within_4px < initial.within_4px - .02 or (initial.accepted and not result.accepted)
            or (initial.automatic and not result.automatic)):
        return fit, initial
    return refined, result
