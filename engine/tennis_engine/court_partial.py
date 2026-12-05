"""Validate cropped courts from finite painted stripes and their junctions."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .camera import recover_camera
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration, court_lines, project_points, sidelines
from .court_alignment import CourtAlignment, PaintDistance, paint_mask

# The longitudinal stripes are split at the net so nearby paint cannot
# supply support for a distant or excluded stretch of the same stripe.
_LINES = court_lines().astype(float)
_GUIDES = np.concatenate((_LINES, _LINES[2:6], _LINES[8:9]))
_GUIDES[2:6, 1, 1] = NET_Y_M
_GUIDES[9:13, 0, 1] = NET_Y_M
_GUIDES[8, 1, 1] = _GUIDES[13, 0, 1] = NET_Y_M
_SINGLES = _GUIDES.copy()
_SINGLES[:2, :, 0] = sidelines("singles")
_FULL_INDICES = np.arange(len(_GUIDES))
_SINGLE_INDICES = np.array([0, 1, 4, 5, 6, 7, 8, 11, 12, 13])
_T = _LINES[8]
_CORNERS = np.array([[0, 0], [DOUBLES_WIDTH_M, 0], [DOUBLES_WIDTH_M, LENGTH_M], [0, LENGTH_M]])
_SCALE = np.array([DOUBLES_WIDTH_M, LENGTH_M])
# Fast proposal scoring uses model-space samples. The final check clips each
# stripe in image space before sampling, even when most of it is offscreen.
_COARSE_WORLD = (_GUIDES[:, :1] + np.linspace(.02, .98, 22)[None, :, None] *
                 (_GUIDES[:, 1:] - _GUIDES[:, :1])) / _SCALE
_COARSE_POINTS = np.concatenate((_CORNERS / _SCALE, _COARSE_WORLD.reshape(-1, 2)))
_COARSE_POINTS = np.column_stack((_COARSE_POINTS, np.ones(len(_COARSE_POINTS))))


def partial_seeds(matrix: np.ndarray, paint: PaintDistance, surface: np.ndarray, *,
                  with_net: bool, net_seed: bool = False, junction_seed: bool = False):
    """Rank grid assignments with two cross-court lines and an observable service T."""
    bounds = np.array([paint.width, paint.height])
    homogeneous = (matrix @ _COARSE_POINTS.T).transpose(0, 2, 1)
    depth = homogeneous[:, :4, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = homogeneous[..., :2] / homogeneous[..., 2:]
        corners = xy[:, :4]
        contour = np.roll(corners, -1, axis=1) - corners
        x, y = np.moveaxis(contour, -1, 0)
        area = np.abs(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
                      + x[:, 2] * y[:, 3] - x[:, 3] * y[:, 2]) / 2
    valid = ((np.min(depth, axis=1) * np.max(depth, axis=1) > 0)
             & (np.abs(depth).max(axis=1) < 18 * np.abs(depth).min(axis=1))
             & np.all(np.abs(corners - bounds / 2) < 8 * bounds, axis=(1, 2))
             & (area >= .055 * np.prod(bounds)))
    if not valid.any():
        return
    corners, xy = corners[valid], xy[valid, 4:]
    seen = np.all((xy >= 3) & (xy < bounds - 3), axis=2)
    x, y = xy[seen].astype(int).T
    if paint.excluded is not None:
        seen[seen] = paint.excluded[y, x] == 0
        x, y = xy[seen].astype(int).T
    hits = np.zeros_like(seen)
    hits[seen] = paint.distance[y, x] <= 3.
    seen = seen.reshape(len(xy), len(_GUIDES), -1).sum(axis=2)
    hits = hits.reshape(len(xy), len(_GUIDES), -1).sum(axis=2)
    matched = (seen >= 3) & (hits >= .57 * seen)
    sides = matched[:, [4, 5, 11, 12]].any(axis=1)
    transverse = matched[:, [0, 1, 6, 7]].sum(axis=1)
    service = matched[:, 6:8].any(axis=1) & sides
    pattern = (transverse >= (1 if with_net else 2)) & service & matched[:, [8, 13]].any(axis=1)
    if net_seed:
        pattern |= service
    for kind, indices in (("doubles", _FULL_INDICES), ("singles", _SINGLE_INDICES)):
        useful = np.broadcast_to(np.isin(_FULL_INDICES, indices), matched.shape).copy()
        if with_net:
            near = matched[:, 7] & (~matched[:, 6] | (hits[:, 7] >= hits[:, 6]))
            useful[near[:, None] & np.isin(_FULL_INDICES, [0, 2, 3, 4, 5, 6, 8])] = False
            useful[~near[:, None] & np.isin(_FULL_INDICES, [1, 7, 9, 10, 11, 12, 13])] = False
        total = (seen * useful).sum(axis=1)
        found = (hits * useful).sum(axis=1)
        recall = found / np.maximum(1, total)
        ally = ((matched[:, [2, 3, 9, 10]] & matched[:, [4, 5, 11, 12]]).any(axis=1)
                if kind == "doubles" else
                (matched[:, [4, 11]].any(axis=1) & matched[:, [5, 12]].any(axis=1)))
        if junction_seed and kind == "doubles":
            # An alley can be foreshortened into only one or two coarse
            # samples. The full pass still checks the finite painted arms.
            ally |= (matched[:, 6:8] & matched[:, [8, 13]] & matched[:, :2]).any(axis=1)
        keep = np.flatnonzero(pattern & ally & (total >= 30) & (recall >= .60))
        scores = recall + .018 * matched[:, indices].sum(axis=1) + .0006 * found
        for i in keep[np.argsort(-scores[keep], kind="stable")[:12]]:
            # A genuine court must still have an unobstructed, low-texture interior.
            quads = (xy[i].reshape(len(_GUIDES), -1, 2)[[4, 5, 11, 12]]
                     + xy[i].reshape(len(_GUIDES), -1, 2)[8]) / 2
            inside = np.all((quads >= 0) & (quads < bounds), axis=2)
            x, y = quads[inside].astype(int).T
            if with_net or (len(x) >= 12 and surface[y, x].mean() >= .57):
                yield float(scores[i]), corners[i], kind


@dataclass(frozen=True)
class _Stripe:
    points: np.ndarray
    hits: np.ndarray
    clean: np.ndarray
    span: float

    @property
    def matched(self) -> bool:
        return self.span >= 25 and self.hits.sum() >= 14 and self.hits.mean() >= .77


def _stripe(paint: PaintDistance, segment: np.ndarray, mesh: np.ndarray | None = None) -> _Stripe:
    delta = segment[1] - segment[0]
    length = np.linalg.norm(delta)
    if length < 1:
        return _Stripe(np.empty((0, 2)), np.empty(0, bool), np.empty(0, bool), 0.)
    normal = delta[::-1] * [-1, 1] / length
    # clipLine is just used to bound sample density; keep the original line's
    # subpixel centre by projecting its integer clip endpoints onto the line.
    intersects, left, right = cv2.clipLine((4, 4, paint.width - 8, paint.height - 8),
                                          *map(tuple, np.rint(segment).astype(int)))
    if not intersects:
        return _Stripe(np.empty((0, 2)), np.empty(0, bool), np.empty(0, bool), 0.)
    offsets = np.clip((np.array([left, right]) - segment[0]) @ delta / length, 0, length)
    span = float(np.ptp(offsets))
    points = segment[0] + np.linspace(*offsets, num=max(2, min(140, int(span / 2))))[:, None] * delta / length
    points = points[paint.visible(points)]
    if mesh is not None and len(points):
        points = points[[cv2.pointPolygonTest(mesh, tuple(p), False) < 0 for p in points]]
    tolerance = max(3.2, .0037 * max(paint.width, paint.height))
    hits = paint.sample(points)[0] <= tolerance
    scale = max(1., max(paint.width, paint.height) / 960)
    sides = np.maximum(*[np.minimum(paint.sample(points - gap * scale * normal)[0],
                                   paint.sample(points + gap * scale * normal)[0]) for gap in (6., 10.)])
    return _Stripe(points, hits, hits & (sides >= 2.5), span)


def partial_masks(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Measure thin paint and net-foot ridges at a consistent image scale."""
    height, width = frame.shape[:2]
    scale = min(1., 960 / max(width, height))
    small = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return tuple(cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                 for mask in (paint_mask(small), cv2.inRange(dark, 14, 255)))


def _net_mesh(fit: Calibration, paint: PaintDistance) -> np.ndarray | None:
    if paint.net_floor is None:
        return None
    size = (paint.width, paint.height)
    camera = recover_camera(fit.court_to_image, size)
    if camera is None or camera.plane_rms_px > .016 * np.hypot(*size):
        return None
    # Tape is elevated. Compare it to an elevated camera projection rather
    # than treating its pixels as a line on the playing surface.
    left, right = sidelines(fit.corner_lines)
    x = np.linspace(left - .914, right + .914, 45)
    height = .914 + .156 * np.abs((x - DOUBLES_WIDTH_M / 2) / (x[-1] - x[0]) * 2)
    ground = project_points(np.column_stack((x, np.full(len(x), NET_Y_M))), fit.court_to_image)
    world = np.column_stack((x, np.full(len(x), NET_Y_M), height, np.ones(len(x))))
    top = world @ camera.projection.T
    top = top[:, :2] / top[:, 2:]
    separation = np.linalg.norm(top - ground, axis=1)
    visible = paint.visible(top) & paint.visible(ground) & (separation >= 13.)
    if visible.sum() < 12:
        return None
    # Both strokes must run together over a substantial visible width.
    # Do not declare uncovered paint occluded on the strength of one stripe.
    pixel_scale = max(1., max(size) / 960)
    tape = paint.sample(top[visible])[0] <= 7. * pixel_scale
    ground_points = ground[visible]
    direction = ground[-1] - ground[0]
    normal = direction[::-1] * [-1, 1] / np.linalg.norm(direction)
    probe = ground_points[:, None] + normal * np.arange(-1., 2.)[None, :, None] * pixel_scale
    gx, gy = probe.astype(np.float32).transpose(2, 0, 1)
    floor = np.any(cv2.remap(paint.net_floor, gx, gy, cv2.INTER_LINEAR) >= 64, axis=1)
    if tape.mean() < .74 or floor.mean() < .62 or np.mean(tape & floor) < .58:
        return None
    if np.linalg.norm(ground[visible][-1] - ground[visible][0]) < .21 * min(size):
        return None
    return cv2.convexHull(np.vstack((top, ground)).astype(np.float32))


def _arm(paint: PaintDistance, origin: np.ndarray, toward: np.ndarray, *,
         painted: bool, service_end: bool = False) -> bool:
    return bool(_arms(paint, origin[None], toward[None], painted=painted, service_end=service_end)[0])


def _arms(paint: PaintDistance, origins: np.ndarray, towards: np.ndarray, *,
          painted: bool, service_end: bool = False) -> np.ndarray:
    """Probe paint along many arms at once. Each row matches one scalar arm check exactly."""
    vectors = towards - origins
    length = np.linalg.norm(vectors, axis=-1)
    step = np.clip(max(paint.width, paint.height) / 960, .75, 2.)
    extent = (5., 25.) if painted else (20., 42.) if service_end else (15., 36.)
    with np.errstate(divide="ignore", invalid="ignore"):
        points = origins[:, None] + np.linspace(*extent, 11)[None, :, None] * step / length[:, None, None] * vectors[:, None]
    long_enough = length >= 22.
    points[~long_enough] = np.nan
    flat = points.reshape(-1, 2)
    visible = paint.visible(flat)
    counts = visible.reshape(len(origins), -1).sum(axis=1)
    # Past a service endpoint the adjacent sideline can be close to the
    # probe, especially from a low oblique camera. Check for a continuation
    # on the axis of the service stripe itself.
    tolerance = max(2.5, .0025 * max(paint.width, paint.height)) if service_end else max(
        3.2, .0037 * max(paint.width, paint.height))
    hits = np.zeros(len(flat), dtype=bool)
    hits[visible] = paint.sample(flat[visible])[0] <= tolerance
    hit_counts = hits.reshape(len(origins), -1).sum(axis=1)
    enough = long_enough & (counts >= (3 if service_end else 7))
    with np.errstate(divide="ignore", invalid="ignore"):
        share = hit_counts / counts
    return enough & ((share >= .73) if painted else (share <= .22))


def _gate_segments(fit: Calibration, paint: PaintDistance) -> np.ndarray | None:
    """Project the stripe guides once the plane and corners are plausible for a crop."""
    guides = _SINGLES if fit.corner_lines == "singles" else _GUIDES
    homography = fit.court_to_image
    depth = (_CORNERS @ homography[2, :2] + homography[2, 2])
    bounds = np.array([paint.width, paint.height])
    corners = np.asarray(fit.corners_px)
    if (depth.min() * depth.max() <= 0 or np.max(np.abs(depth)) >= 18 * np.min(np.abs(depth))
            or np.any(np.abs(corners - bounds / 2) >= 8 * bounds)):
        return None
    return project_points(guides.reshape(-1, 2), homography).reshape(-1, 2, 2)


def partial_gate(fits: list[Calibration], paint: PaintDistance) -> np.ndarray:
    """Return False for fits that partial_alignment rejects before checking stripes.

    The rejection needs a service T junction or, for a doubles fit with a
    cropped centre, a verified service-line end. Checking every arm of many
    fits together avoids refining proposals that cannot pass.
    """
    passed = np.zeros(len(fits), dtype=bool)
    rows, stacked = [], []
    for i, fit in enumerate(fits):
        segments = _gate_segments(fit, paint)
        if segments is not None:
            rows.append(i)
            stacked.append(segments)
    if not rows:
        return passed
    rows = np.asarray(rows)
    segments = np.stack(stacked)
    singles = np.array([fits[i].corner_lines == "singles" for i in rows])
    centre = segments[:, [8, 13], [0, 1]]
    junction = np.zeros((len(rows), 2), dtype=bool)
    for half in (0, 1):
        origin = centre[:, half]
        junction[:, half] = (_arms(paint, origin, segments[:, 6 + half, 0], painted=True)
                             & _arms(paint, origin, segments[:, 6 + half, 1], painted=True)
                             & _arms(paint, origin, centre[:, 1 - half], painted=True)
                             & _arms(paint, origin, 2 * origin - centre[:, 1 - half], painted=False))
    passed[rows] = junction.any(axis=1)
    pending = ~junction.any(axis=1) & ~singles
    if pending.any():
        hidden = ~paint.visible(centre[pending].reshape(-1, 2)).reshape(-1, 2)
        cropped = np.zeros(pending.sum(), dtype=bool)
        for half in (0, 1):
            for side in (0, 1):
                cross = segments[pending, 6 + half]
                origin, inside = cross[:, side], cross[:, 1 - side]
                inner = segments[pending, 4 + side + 7 * half]
                cropped |= (hidden[:, half]
                            & _arms(paint, origin, inside, painted=True)
                            & _arms(paint, origin, 2 * origin - inside, painted=False, service_end=True)
                            & _arms(paint, origin, inner[:, 1 - half], painted=True))
        passed[rows[pending]] = cropped
    return passed


def partial_alignment(fit: Calibration, paint: PaintDistance) -> tuple[Calibration, CourtAlignment]:
    """Check line identity and missing paint before establishing a support polygon."""
    singles = fit.corner_lines == "singles"
    indices = _SINGLE_INDICES if singles else _FULL_INDICES
    homography = fit.court_to_image
    bounds = np.array([paint.width, paint.height])
    failure = replace(fit, support_polygon_px=()), CourtAlignment(None, 0., 0, False)
    segments = _gate_segments(fit, paint)
    if segments is None:
        return failure
    centre = segments[[8, 13], [0, 1]]
    junctions = [
        half for half in (0, 1)
        if all(_arm(paint, centre[half], toward, painted=True)
               for toward in (*segments[6 + half], centre[1 - half]))
        and _arm(paint, centre[half], 2 * centre[half] - centre[1 - half], painted=False)
    ]
    def service_end(half: int, side: int, *, with_net: bool) -> bool:
        cross = segments[6 + half]
        origin, inside = cross[side], cross[1 - side]
        inner = segments[4 + side + 7 * half]
        return (_arm(paint, origin, inside, painted=True)
                and _arm(paint, origin, 2 * origin - inside, painted=False, service_end=with_net)
                and _arm(paint, origin, inner[1 - half], painted=True))

    centre_visible = paint.visible(centre)
    cropped_ends = set()
    if not junctions:
        if singles:
            return failure
        cropped_ends = {(half, side) for half in (0, 1) if not centre_visible[half]
                        for side in (0, 1) if service_end(half, side, with_net=True)}
        if not cropped_ends:
            return failure
    mesh = _net_mesh(fit, paint)
    if not junctions and mesh is None:
        return failure
    # Most proposals fail on the service and side stripes below. Sample a
    # stripe only when a decision needs it; the others follow on success.
    measured = {}

    def stripe_matched(index: int) -> bool:
        if index not in indices:
            return False
        if index not in measured:
            measured[index] = _stripe(paint, segments[index], mesh)
        found = measured[index]
        return found.matched and found.clean.sum() >= 10

    service_t = [half for half in junctions if stripe_matched(6 + half) and stripe_matched(8 + 5 * half)]

    # A service line ends at a singles stripe. When its centre T is cropped
    # out, a verified net and the termination at a painted alley fix the
    # longitudinal and lateral labels independently.
    service_sides = []
    for half in (0, 1):
        if not stripe_matched(6 + half) or (half not in service_t and (singles or mesh is None)):
            continue
        if half not in service_t and centre_visible[half]:
            continue
        for side in (0, 1):
            outer, inner = 2 + side + 7 * half, 4 + side + 7 * half
            if not stripe_matched(inner) or (not singles and not stripe_matched(outer)):
                continue
            if ((half, side) in cropped_ends
                    or (junctions and service_end(half, side, with_net=mesh is not None))):
                service_sides.append(half)
                break
    if not service_sides or (singles and not ((stripe_matched(4) or stripe_matched(11))
                                              and (stripe_matched(5) or stripe_matched(12)))):
        return failure
    stripes = {i: measured[i] if i in measured else _stripe(paint, segments[i], mesh) for i in indices}
    matched = {i for i, s in stripes.items() if s.matched and s.clean.sum() >= 10}
    if singles and any(_stripe(paint, segments[i], mesh).matched for i in (2, 3, 9, 10)):
        return failure

    # A near-side net fit uses the verified court on that side. Beyond the
    # mesh, require paint as well wherever a substantial stripe is visible.
    for index, stripe in stripes.items():
        if stripe.span < .045 * max(bounds) or len(stripe.hits) < 16:
            continue
        # Broad, exposed baselines tightly constrain the plane. A majority
        # vote can miss a tilted baseline that departs from paint near one end.
        required = .85 if index < 2 and stripe.span >= .25 * min(bounds) else .62
        if stripe.hits.mean() < required:
            return failure

    # Verify a true baseline using paint termination or a centre tick. The
    # tick is independent of the long transverse stroke and of the service T.
    baseline = []
    middle = project_points(np.array([[DOUBLES_WIDTH_M / 2, 0.], [DOUBLES_WIDTH_M / 2, LENGTH_M]]),
                            homography)
    for half in (0, 1):
        if half not in matched:
            continue
        base = segments[half]
        for side in (0, 1):
            edge = (4 if singles else 2) + side + 7 * half
            origin = base[side]
            toward = segments[edge][1 - half]
            if (edge in matched and _arm(paint, origin, base[1 - side], painted=True)
                    and _arm(paint, origin, toward, painted=True)
                    and _arm(paint, origin, 2 * origin - toward, painted=False)):
                baseline.append(half)
                break
        else:
            # Regulation centre mark is short. Allow a few pixels of bleed
            # from the baseline itself, but also require a white-free gap.
            origin = middle[half]
            vector = centre[half] - origin
            distance = np.linalg.norm(vector)
            if distance >= 45.:
                direction = vector / distance
                p = origin + direction * np.array([-.08, -.05, .012, .019, .06, .085])[:, None] * distance
                if paint.visible(p).all():
                    d = paint.sample(p)[0]
                    if d[2:4].max() <= 2. and d[[0, 1, 4, 5]].min() >= 3.:
                        baseline.append(half)
    if not baseline and len(service_t) < 2 and mesh is None:
        return failure

    if mesh is not None and len(service_sides) == 1:
        half = service_sides[0]
        net = project_points(np.array([[0., NET_Y_M], [DOUBLES_WIDTH_M, NET_Y_M]]), homography)
        direction = net[1] - net[0]
        interior = centre[half] - net[0]
        sign = np.sign(direction[0] * interior[1] - direction[1] * interior[0])
        for i in matched:
            points = stripes[i].points - net[0]
            inside = sign * (direction[0] * points[:, 1] - direction[1] * points[:, 0]) >= 0
            stripes[i] = replace(stripes[i], clean=stripes[i].clean & inside)
    hits = [s.points[s.clean] for i, s in stripes.items() if i in matched]
    if mesh is not None:
        left, right = sidelines(fit.corner_lines)
        net_ground = project_points(np.array([[left, NET_Y_M], [right, NET_Y_M]]), homography)
        dark = PaintDistance(paint.net_floor, paint.excluded)
        stroke = _stripe(dark, net_ground)
        hits.append(stroke.points[stroke.clean])
    hits = np.concatenate(hits)
    if len(hits) < 3:
        return failure
    hull = cv2.convexHull(hits.astype(np.float32)).reshape(-1, 2)
    if cv2.contourArea(hull) < max(500., .015 * paint.width * paint.height):
        return failure
    points = np.concatenate([s.points for s in stripes.values()])
    distances = paint.sample(points)[0]
    within = float(np.mean(distances <= 4.))
    median = float(np.median(distances))
    if within < .75 or median > 3.:
        return failure
    return (replace(fit, support_polygon_px=tuple(map(tuple, hull.astype(float)))),
            CourtAlignment(median, within, len(points), True, True, not singles, len(matched) / len(indices), mesh is not None))
