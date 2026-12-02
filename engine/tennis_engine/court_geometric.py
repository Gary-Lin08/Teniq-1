"""Fit the painted tennis court as two projective pencils of image lines."""

from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np

from .camera import recover_camera
from .court import DOUBLES_WIDTH_M, LENGTH_M, Calibration, calibrate, court_lines, project_points
from .court_alignment import CourtAlignment, PaintDistance, estimate_reprojection, paint_contrast, refine_alignment

from .court_partial import partial_masks, partial_seeds

_LINES = court_lines() / np.array([DOUBLES_WIDTH_M, LENGTH_M], dtype=np.float32)
_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
_X_PAIRS = np.array(list(combinations(sorted(set(_LINES[[2, 3, 4, 5, 8], 0, 0])), 2)))
_Y_PAIRS = np.array(list(combinations(sorted(set(_LINES[[0, 1, 6, 7], 0, 1])), 2)))
_NET_PAIRS = np.array([[float(_LINES[6, 0, 1]), .5], [.5, float(_LINES[7, 0, 1])]])
_FRACTIONS = np.linspace(.04, .96, 10, dtype=np.float32)[None, :, None]
_SAMPLES = (_LINES[:, :1] + _FRACTIONS * (_LINES[:, 1:] - _LINES[:, :1])).reshape(-1, 2)
_INTERIOR = np.array([(x, y) for x in (.11, .23, .39, .61, .77, .89)
                      for y in (.12, .32, .44, .56, .68, .88)], dtype=np.float32)
_PROBES = np.column_stack((np.concatenate((_CORNERS, _SAMPLES, _INTERIOR)),
                           np.ones(4 + len(_SAMPLES) + len(_INTERIOR), dtype=np.float32)))
_SINGLE_LINES = [0, 1, 4, 5, 6, 7, 8]
_SINGLES = _CORNERS.copy()
_SINGLES[:, 0] = _LINES[[4, 5, 5, 4], 0, 0]
_LSD = cv2.LSD_REFINE_STD


@dataclass(frozen=True)
class GeometricCourt:
    calibration: Calibration
    alignment: CourtAlignment


def _segments(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge the two edges of each painted stripe and reconnect paint through gaps."""
    raw = cv2.createLineSegmentDetector(_LSD).detect(mask)[0]
    if raw is None:
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0)
    ends = raw.reshape(-1, 2, 2)
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    clusters: list[list[np.ndarray]] = []
    models: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i in np.argsort(-lengths):
        if lengths[i] < max(14, .022 * max(mask.shape)):
            break
        edge = ends[i]
        vector = (edge[1] - edge[0]) / lengths[i]
        for j, (center, normal, _) in enumerate(models):
            if abs(vector @ normal) < .035 and np.max(np.abs((edge - center) @ normal)) < 4.5:
                clusters[j].append(edge)
                points = np.concatenate(clusters[j])
                weights = np.repeat(np.linalg.norm(np.diff(clusters[j], axis=1)[:, 0], axis=1), 2)
                center = np.average(points, axis=0, weights=weights)
                covariance = (points - center).T @ ((points - center) * weights[:, None])
                normal = np.linalg.eigh(covariance)[1][:, 0]
                models[j] = (center, normal, sum(weights) / 2)
                break
        else:
            clusters.append([edge])
            models.append((edge.mean(axis=0), np.array([-vector[1], vector[0]]), lengths[i]))
    if not models:
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0)
    # Disconnected support still contributes, while repeated stripe edges do
    # not let one line monopolize the proposal budget.
    ranked = sorted(zip(models, clusters), key=lambda item: item[0][2], reverse=True)[:55]
    centers, lines, weights = [], [], []
    for (center, normal, support), edges in ranked:
        points = np.concatenate(edges)
        tangent = normal[::-1] * [-1, 1]
        extent = np.ptp(points @ tangent)
        centers.append(center)
        lines.append((*normal, -normal @ center))
        weights.append(min(extent, support))
    return np.asarray(lines), np.asarray(centers), np.asarray(weights)


def _pencils(lines: np.ndarray, centers: np.ndarray, weights: np.ndarray) -> list[np.ndarray]:
    """Rank finite and infinite vanishing points by angular consensus."""
    pairs = np.array(list(combinations(range(len(lines)), 2)))
    vps = np.cross(lines[pairs[:, 0]], lines[pairs[:, 1]])
    directions = vps[:, None, :2] - vps[:, None, 2:] * centers
    error = np.abs(vps @ lines.T) / np.maximum(1e-7, np.linalg.norm(directions, axis=2))
    members = error < .012
    # Discount weak short fragments. A pencil with only two unmistakable lines
    # can still seed a cropped court, where scoring must supply the other evidence.
    scores = (np.maximum(0, 1 - (error / .017)**2) * np.sqrt(weights)).sum(axis=1)
    groups: list[np.ndarray] = []
    bins = np.zeros(12, dtype=int)
    image_center = np.average(centers, axis=0, weights=weights)
    axes = vps[:, :2] - vps[:, 2:] * image_center
    angle = np.arctan2(axes[:, 1], axes[:, 0]) % np.pi
    angular_bin = (angle * len(bins) / np.pi).astype(int) % len(bins)
    for index in np.argsort(-scores):
        choices = np.flatnonzero(members[index])
        if len(choices) < 2 or bins[angular_bin[index]] >= 3:
            continue
        choices = choices[np.argsort(-weights[choices], kind="stable")][:8]
        if any(len(np.intersect1d(choices, group)) >= .80 * max(len(choices), len(group))
               for group in groups):
            continue
        groups.append(choices)
        bins[angular_bin[index]] += 1
        if len(groups) == 14:
            break
    return groups


def _grid_homographies(crossings: np.ndarray, xpairs: np.ndarray, ypairs: np.ndarray) -> np.ndarray:
    """Map ordered pencil intersections to each model line pair, without per-grid DLT."""
    # The image axes are the two vanishing points. The third column is their
    # finite origin, at the intersection of the first line from each pencil.
    a, b, c, d = np.moveaxis(crossings, 1, 0)
    xvp = np.cross(np.cross(a, b), np.cross(d, c))
    yvp = np.cross(np.cross(a, d), np.cross(b, c))
    xvp *= (-np.sum(np.cross(a, b) * np.cross(xvp, b), axis=1)
            / np.maximum(1e-20, np.sum(np.cross(xvp, b)**2, axis=1)))[:, None]
    yvp *= (-np.sum(np.cross(a, d) * np.cross(yvp, d), axis=1)
            / np.maximum(1e-20, np.sum(np.cross(yvp, d)**2, axis=1)))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_column = xvp[:, None, :] / np.diff(xpairs)[None, :, :]
        y_column = yvp[:, None, :] / np.diff(ypairs)[None, :, :]
        x_column, y_column = np.broadcast_arrays(x_column[:, :, None], y_column[:, None, :])
        origin = (a[:, None, None] - x_column * xpairs[None, :, None, :1]
                  - y_column * ypairs[None, None, :, :1])
    return np.stack((x_column, y_column, origin), axis=-1).reshape(-1, 3, 3)


def _grids(lines: np.ndarray, groups: list[np.ndarray], size: np.ndarray, weights: np.ndarray):
    """Yield convex intersections from separate pencils, including parallel grids."""
    seen = set()
    for group_a, group_b in combinations(groups, 2):
        if len(np.intersect1d(group_a, group_b)) >= min(len(group_a), len(group_b)) / 2:
            continue
        grids = []
        for pair_a in combinations(sorted(group_a), 2):
            for pair_b in combinations(sorted(group_b), 2):
                if set(pair_a) & set(pair_b):
                    continue
                pair = tuple(sorted((pair_a, pair_b)))
                if pair not in seen:
                    grids.append(pair)
                    seen.add(pair)
        if not grids:
            continue
        indices = np.asarray(grids)
        a, b = np.moveaxis(lines[indices], 1, 0)
        crossings = np.cross(a[:, None], b[:, :, None]).reshape(-1, 4, 3)[:, [0, 1, 3, 2]]
        with np.errstate(divide="ignore", invalid="ignore"):
            points = crossings[..., :2] / crossings[..., 2:]
            edges = np.roll(points, -1, axis=1) - points
            turns = edges[..., 0] * np.roll(edges[..., 1], -1, axis=1) - edges[..., 1] * np.roll(edges[..., 0], -1, axis=1)
        # Seed intersections may be outside a crop, but should occupy real area
        # at plausible scale rather than converge along an image horizon.
        valid = np.all(np.isfinite(turns), axis=1)
        area = np.zeros(len(turns))
        area[valid] = np.abs(turns[valid].sum(axis=1))
        keep = (valid & (np.all(turns > 0, axis=1) | np.all(turns < 0, axis=1))
                & np.all(np.abs(points - size / 2) < size * 1.6, axis=(1, 2))
                & (area > .006 * np.prod(size)))
        if keep.any():
            strength = np.sqrt(weights[indices[keep]]).sum(axis=(1, 2))
            yield crossings[keep][np.argsort(-strength, kind="stable")[:48]]


def _net_grids(lines, centers, weights, dark_lines, dark_centers, dark_weights, size):
    """Pair long dark net-foot candidates with painted transverse stripes."""
    long_paint = np.flatnonzero(weights >= .065 * min(size))[:35]
    for dark, center, weight in zip(dark_lines[:10], dark_centers[:10], dark_weights[:10], strict=True):
        if weight < .18 * min(size):
            continue
        # Require the two transverse strokes to be separate, approximately
        # parallel locally, and in the court-bearing part of the frame.
        transverse = long_paint[(np.abs(lines[long_paint, :2] @ dark[:2]) > .94)
                                & (np.abs(lines[long_paint, :2] @ center + lines[long_paint, 2]) > 18.)]
        longitudinal = long_paint[np.abs(lines[long_paint, :2] @ dark[:2]) < .98]
        if len(transverse) == 0 or len(longitudinal) < 2:
            continue
        a, b = np.array(list(combinations(longitudinal, 2))).T
        for cross in transverse[:10]:
            b_lines = np.stack((dark, lines[cross]))
            crossings = np.cross(lines[np.stack((a, b), axis=1)][:, None], b_lines[:, None, :])
            crossings = crossings.reshape(-1, 4, 3)[:, [0, 1, 3, 2]]
            with np.errstate(divide="ignore", invalid="ignore"):
                xy = crossings[..., :2] / crossings[..., 2:]
            keep = (np.all(np.abs(xy - size / 2) < 1.5 * size, axis=(1, 2))
                    & (np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1) >= 30.))
            grid = crossings[keep]
            for start in range(0, len(grid), 24):
                chunk = grid[start:start + 24]
                yield np.concatenate((chunk, chunk[:, [3, 2, 1, 0]]))


def _score(matrix: np.ndarray, paint: PaintDistance, size: np.ndarray, surface: np.ndarray):
    """Score every template line and check that the interior resembles a playing surface."""
    corners = matrix @ _PROBES[:4].T
    depth = corners[:, 2]
    okay = (depth.min(axis=1) * depth.max(axis=1) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corners = (corners[:, :2] / corners[:, 2:]).transpose(0, 2, 1)
        edges = np.roll(corners, -1, axis=1) - corners
        area = np.abs((corners[..., 0] * np.roll(corners[..., 1], -1, axis=1)
                       - corners[..., 1] * np.roll(corners[..., 0], -1, axis=1)).sum(axis=1)) / 2
    ratio = abs(depth).max(axis=1) / np.maximum(1e-12, abs(depth).min(axis=1))
    okay &= (np.all(np.abs(corners - size / 2) < [2.3, 1.02] * size, axis=(1, 2))
             & (ratio < 9) & (area > .042 * np.prod(size)) & (area < 2.5 * np.prod(size))
             & (corners[..., 1].max(axis=1) > .53 * size[1])
             & (np.linalg.norm(edges, axis=2).min(axis=1) > .035 * max(size))
             & (area > .044 * np.square(np.ptp(corners, axis=1)).max(axis=1)))
    interior = matrix[okay] @ _PROBES[-len(_INTERIOR):].T
    depth = interior[:, 2]
    # Weight by projected area, so compressed background near a vanishing
    # point cannot outweigh the closer and more legible part of the court.
    area_weights = (np.abs(depth).min(axis=1, keepdims=True) / np.abs(depth)) ** 3
    interior = (interior[:, :2] / depth[:, None]).transpose(0, 2, 1)
    inside = np.all((interior >= 0) & (interior < size), axis=2)
    x, y = interior[inside].astype(int).T
    smooth = np.zeros(inside.shape, dtype=bool)
    smooth[inside] = surface[y, x]
    smooth_fraction = (smooth * area_weights).sum(axis=1) / np.maximum(1e-8, (inside * area_weights).sum(axis=1))
    foreground = (area_weights * inside * (interior[..., 1] >= .40 * size[1])).sum(axis=1)
    side_crop = np.abs(corners[okay, :, 0] - size[0] / 2).max(axis=1) > .95 * size[0]
    good = ((inside.sum(axis=1) >= 15) & (smooth_fraction >= np.where(side_crop, .38, .54))
            & (foreground >= .42 * (area_weights * inside).sum(axis=1)))
    okay[okay] = good
    corners = corners[okay]
    points = matrix[okay] @ _PROBES[4:4 + len(_SAMPLES)].T
    points = (points[:, :2] / points[:, 2:]).transpose(0, 2, 1)
    visible = np.all((points >= 0) & (points < size), axis=2)
    if paint.excluded is not None:
        x, y = points[visible].astype(int).T
        visible[visible] = paint.excluded[y, x] == 0
    distance = np.full(visible.shape, 14., dtype=np.float32)
    x, y = points[visible].astype(int).T
    distance[visible] = paint.distance[y, x]
    shape = (-1, len(_LINES), _FRACTIONS.shape[1])
    hits = (distance <= 3.5).reshape(shape).sum(axis=2)
    seen = visible.reshape(shape).sum(axis=2)
    strength = (np.maximum(0, 1. - distance / 7.) * visible).reshape(shape).sum(axis=2)
    matched = (seen >= 3) & (hits >= .45 * seen)
    size_bonus = .22 * np.sqrt(np.minimum(.7, area[okay] / np.prod(size)))
    size_bonus += .22 * inside[good].mean(axis=1)
    size_bonus += .13 * smooth_fraction[good]
    for singles in (False, True):
        selection = _SINGLE_LINES if singles else slice(None)
        support = matched[:, selection].sum(axis=1)
        visible_count = seen[:, selection].sum(axis=1)
        near = hits[:, selection].sum(axis=1)
        keep = ((near >= .44 * visible_count) & (visible_count >= 30)
                & (support >= 4) & matched[:, :2].any(axis=1))
        # Propose well-centred seeds for the local optimizer. Final ranking
        # uses bidirectional support measured on the source image.
        chamfer = strength[:, selection].sum(axis=1) / np.maximum(1, visible_count)
        scores = chamfer + .022 * support + .0009 * visible_count + size_bonus
        indices = np.flatnonzero(keep)
        for i in indices[np.argsort(-scores[keep])[:10]]:
            yield float(scores[i]), corners[i], singles


def _oriented(corners: np.ndarray) -> np.ndarray:
    """Choose a consistent image-facing orientation among symmetric court labels."""
    direction = corners[2:].mean(axis=0) - corners[:2].mean(axis=0)
    principal_axis = np.argmax(np.abs(direction))
    far, near = np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1)
    if far > 1.12 * near or (near <= 1.12 * far and direction[principal_axis] < 0):
        corners = corners[[3, 2, 1, 0]]
    if cv2.contourArea(corners.astype(np.float32), oriented=True) < 0:
        corners = corners[[1, 0, 3, 2]]
    return corners


def fit_geometric(
    frame: np.ndarray, paint: np.ndarray, distance: PaintDistance, *, previous: Calibration | None = None,
    allow_partial: bool = True,
) -> GeometricCourt | None:
    """Propose from reduced-resolution line evidence, then score and refine in source pixels."""
    fit = _fit_geometric(frame, paint, distance, previous)
    if fit is not None:
        return fit
    # Resampling can shift 8-bit intensities by one or two levels. Near the
    # liberal paint threshold, that can turn background texture into ridges.
    # Retry with stronger paint and apply the same geometric acceptance checks.
    strong_paint = paint & cv2.inRange(paint_contrast(frame), 8, 255)
    if not np.array_equal(strong_paint, paint):
        strong_distance = PaintDistance(strong_paint, distance.excluded)
        fit = _fit_geometric(frame, strong_paint, strong_distance, previous)
        if fit is not None:
            return fit
    if not allow_partial:
        return None
    cropped_paint, dark = partial_masks(frame)
    cropped_distance = PaintDistance(cropped_paint, distance.excluded, net_floor=dark)
    return _fit_geometric(frame, cropped_paint, cropped_distance, previous, partial=True)


def _fit_geometric(
    frame: np.ndarray, paint: np.ndarray, distance: PaintDistance, previous: Calibration | None,
    *, partial: bool = False,
) -> GeometricCourt | None:
    height, width = paint.shape
    scale = min(1., 960 / max(width, height))
    size = np.rint(np.array([width, height]) * scale).astype(int)
    working = cv2.resize(paint, size, interpolation=cv2.INTER_AREA)
    working = np.where(working >= 48, 255, 0).astype(np.uint8)
    excluded = (cv2.resize(distance.excluded, size, interpolation=cv2.INTER_NEAREST)
                if distance.excluded is not None else None)
    if excluded is not None:
        working &= ~excluded
    gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    detail = cv2.blur(cv2.absdiff(gray, cv2.blur(gray, (5, 5))), (13, 13))
    surface = (cv2.blur(working, (13, 13)) < 37) & (detail <= 6)
    if excluded is not None:
        surface &= excluded == 0
    lines, centers, weights = _segments(working)
    if len(lines) < 4:
        return None
    offsets = np.linspace(-.32, .32, 9)
    tangent = lines[:, [1, 0]] * [-1, 1]
    along = centers[:, None] + tangent[:, None] * (offsets * weights[:, None])[..., None]
    flank = along[:, :, None] + lines[:, None, None, :2] * np.array([-8., 8.])[None, None, :, None]
    cols, rows = np.clip(flank, 0, size - 1).astype(int).transpose(3, 0, 1, 2)
    weights *= .52 + .48 * surface[rows, cols].mean(axis=(1, 2))
    pencils = _pencils(lines, centers, weights)
    coarse = PaintDistance(working, excluded)
    ranked = []
    if partial:
        dark = cv2.resize(distance.net_floor, size, interpolation=cv2.INTER_AREA)
        dark = cv2.inRange(dark, 52, 255)
        if excluded is not None:
            dark &= ~excluded
        dark_lines, dark_centers, dark_weights = _segments(dark)
        candidates = _net_grids(lines, centers, weights, dark_lines, dark_centers, dark_weights, size)
    else:
        candidates = ()
    # Normalize the homogeneous grid algebra to keep near-parallel pencils stable.
    unit = float(max(size))
    normalization = np.diag(np.array([1 / unit, 1 / unit, 1.], dtype=np.float32))
    denormalization = np.diag(np.array([unit, unit, 1.], dtype=np.float32))
    for grids in candidates:
        matrix = denormalization @ _grid_homographies(grids @ normalization, _X_PAIRS, _NET_PAIRS)
        ranked.extend(partial_seeds(matrix, coarse, surface, with_net=True))
    for grids in _grids(lines, pencils, size, weights):
        grids = grids @ normalization
        for order in ((0, 1, 2, 3), (0, 3, 2, 1)):
            for start in range(0, len(grids), 64):
                matrix = denormalization @ _grid_homographies(grids[start:start + 64, order], _X_PAIRS, _Y_PAIRS)
                if partial:
                    ranked.extend(partial_seeds(matrix, coarse, surface, with_net=bool(len(dark_lines))))
                else:
                    ranked.extend(_score(matrix, coarse, size, surface))
    if partial:
        return _fit_partial(ranked, distance, size)
    best = None
    chosen = []
    best_score = (-np.inf, -np.inf)
    for coarse_score, corners, singles in sorted(ranked, key=lambda item: item[0], reverse=True):
        corners = _oriented(corners) * (np.array([width, height]) / size)
        if any(singles == kind and np.linalg.norm(corners - chosen_corners, axis=1).max() < 5 / scale
               for chosen_corners, kind in chosen):
            continue
        chosen.append((corners, singles))
        options = [(corners, singles)]
        if singles:
            transform = cv2.getPerspectiveTransform(_CORNERS, corners.astype(np.float32))
            singles_corners = project_points(_SINGLES, transform)
            # A singles proposal may have used the outside edges of a painted
            # doubles court. Evaluate both labels for the observed quadrilateral.
            options = [(singles_corners, True), (singles_corners, False)]
        for observed, singles_only in options:
            try:
                seed = calibrate(observed, "singles" if singles_only else "doubles", source="geometric")
                fit, alignment = refine_alignment(seed, distance, max_update_px=12.)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if (not alignment.automatic or not alignment.supported_lines
                    or alignment.within_4px < (.74 if singles_only else .82)
                    or not (singles_only or alignment.painted_alley)):
                continue
            camera = recover_camera(fit.court_to_image, (width, height))
            if camera is None:
                continue
            pose_error = camera.plane_rms_px / np.hypot(width, height)
            # Strong paint can justify extra tolerance for crop or lens
            # distortion, but cannot rescue a grossly inconsistent pose.
            if pose_error <= .026 or (pose_error <= .05 and alignment.within_4px >= .95):
                coverage, proximity = distance.rank(fit, previous)
                score = (coverage + .05 * coarse_score, proximity)
                if score > best_score:
                    best, best_score = GeometricCourt(fit, alignment), score
        if len(chosen) == 48:
            break
    if best is None:
        return None
    return replace(best, calibration=estimate_reprojection(best.calibration, best.alignment, distance))


def _fit_partial(ranked, paint: PaintDistance, size: np.ndarray) -> GeometricCourt | None:
    """Refuse distinct explanations of the same cropped evidence."""
    width, height = paint.width, paint.height
    best = None
    best_support = -np.inf
    seen = set()
    for _, corners, kind in sorted(ranked, key=lambda item: item[0], reverse=True):
        corners = _oriented(corners) * (np.array([width, height]) / size)
        # Quantization combines sub-stripe jitter. Distinct court assignments
        # still reach the independent checks below.
        key = kind, *np.floor(corners.ravel() / 2).astype(int)
        if key in seen:
            continue
        seen.add(key)
        try:
            if kind == "singles":
                transform = cv2.getPerspectiveTransform(_CORNERS, corners.astype(np.float32))
                corners = project_points(_SINGLES, transform)
            seed = replace(calibrate(corners, kind, source="geometric"), support_polygon_px=())
            # Refinement uses the same painted-line distance objective as the
            # full court, then repeats the finite-stripe checks.
            updated, quality = refine_alignment(seed, paint, max_update_px=8.)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not quality.automatic:
            continue
        camera = recover_camera(updated.court_to_image, (width, height))
        if camera is None or camera.plane_rms_px > .026 * np.hypot(width, height):
            continue
        updated = estimate_reprojection(updated, quality, paint)
        if updated.reprojection is None:
            continue
        if best is not None and _different_partial_court(best.calibration, updated, (width, height)):
            return None
        support = paint.support(updated)
        if support > best_support:
            best, best_support = GeometricCourt(updated, quality), support
    return best


def _different_partial_court(first: Calibration, second: Calibration, size: tuple[int, int]) -> bool:
    if first.corner_lines != second.corner_lines:
        return True
    world = np.vstack((_SAMPLES, _INTERIOR)) * [DOUBLES_WIDTH_M, LENGTH_M]
    a = project_points(world, first.court_to_image)
    b = project_points(world, second.court_to_image)
    delta = np.linalg.norm(a - b, axis=1)
    supported = np.array([first.supports_pixel(p) and second.supports_pixel(q) for p, q in zip(a, b, strict=True)])
    # Slightly different stripe centres are the same explanation if the
    # disagreement fits inside their local errors. Extrapolated corners are
    # deliberately not used to compare near-equivalent fits.
    if supported.sum() < 12:
        return True
    errors = np.maximum(first.reprojection.rms_at(a[supported]), second.reprojection.rms_at(b[supported]))
    cap = max(6., .016 * max(size))
    difference = delta[supported]
    return bool(np.quantile(difference / np.clip(2. * errors, 5., cap), .95) > 1
                or difference.max() > 1.5 * cap)
