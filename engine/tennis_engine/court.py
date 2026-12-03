"""Planar court calibration from white line segments or named landmarks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import least_squares

from .ball import Point

LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
NET_Y_M = LENGTH_M / 2
SERVICE_DISTANCE_M = 6.40
CourtKind = Literal["singles", "doubles"]
LineCall = Literal["in", "out", "uncertain"]
CourtSource = Literal["hough", "manual", "learned", "geometric"]


def image_warp_jacobian(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Pixel derivative of a near-identity homography in normalized image coordinates."""
    x, y = ((points - center) / max(center)).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    return np.stack((np.column_stack((one, zero, x, y, zero, zero, -x*x, -x*y)),
                     np.column_stack((zero, one, zero, zero, x, y, -x*y, -y*y))), axis=1)


@dataclass(frozen=True)
class CourtReprojection:
    center_px: np.ndarray
    paint_rms_px: float
    jitter_rms_px: float
    warp_factor: np.ndarray

    def rms_at(self, pixels: np.ndarray) -> np.ndarray:
        projected = image_warp_jacobian(pixels, self.center_px) @ self.warp_factor
        # The existing line-call code divides radial RMS by sqrt(2). Use the
        # largest axis so that conversion also covers an anisotropic fit.
        axis_sigma = np.linalg.svd(projected, compute_uv=False)[:, 0]
        return np.hypot(self.jitter_rms_px, np.maximum(self.paint_rms_px, np.sqrt(2) * axis_sigma))


@dataclass(frozen=True)
class Calibration:
    corners_px: tuple[Point, Point, Point, Point]
    image_to_court: np.ndarray
    court_to_image: np.ndarray
    source: CourtSource
    corner_lines: CourtKind
    reprojection_rms_px: float | None = None
    reprojection: CourtReprojection | None = None

    # None means a conventional calibration. An empty polygon identifies a
    # partial hypothesis whose current frame has not been verified.
    support_polygon_px: tuple[Point, ...] | None = None

    def supports_pixel(self, point: Point) -> bool:
        polygon = self.support_polygon_px
        return polygon is None or (len(polygon) >= 3 and np.isfinite(point).all() and cv2.pointPolygonTest(
            np.asarray(polygon, dtype=np.float32), tuple(map(float, point)), False) >= 0)

    def project(self, point: Point) -> Point | None:
        """Map a ground-plane image point into the common doubles coordinate system."""
        return _project_point(point, self.image_to_court) if self.supports_pixel(point) else None

    def unproject(self, point: Point) -> Point | None:
        """Map a point in metres into source video pixels."""
        pixel = _project_point(point, self.court_to_image)
        return pixel if pixel is not None and self.supports_pixel(pixel) else None


def sidelines(kind: CourtKind) -> tuple[float, float]:
    inset = (DOUBLES_WIDTH_M - SINGLES_WIDTH_M) / 2 if kind == "singles" else 0.0
    return inset, DOUBLES_WIDTH_M - inset


def court_corner_displacement(first: Calibration, second: Calibration) -> float:
    """Compare the same physical corners even when fits use different sidelines."""
    corners = np.asarray(COURT_KEYPOINTS[:4])
    shift = project_points(corners, first.court_to_image) - project_points(corners, second.court_to_image)
    return float(np.linalg.norm(shift, axis=1).max())


def calibrate(
    corners: Sequence[Sequence[float]], corner_lines: CourtKind = "doubles",
    *, source: CourtSource = "manual", reprojection_rms_px: float | None = None,
) -> Calibration:
    """Use far-left, far-right, near-right, near-left baseline corners."""
    image = np.asarray(corners, dtype=np.float32)
    if image.shape != (4, 2) or not np.isfinite(image).all():
        raise ValueError("Court calibration requires four finite [x, y] corners")
    if (not cv2.isContourConvex(image) or cv2.contourArea(image) < 1
            or (source == "geometric" and cv2.contourArea(image, oriented=True) < 1)
            or (source != "geometric" and (
                image[0, 0] >= image[1, 0] or image[3, 0] >= image[2, 0]
                or image[:2, 1].mean() >= image[2:, 1].mean()))):
        raise ValueError("Court corners must form an ordered, convex quadrilateral")
    world = np.asarray(COURT_KEYPOINTS[:4] if corner_lines == "doubles" else COURT_KEYPOINTS[4:8],
                       dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(image, world)
    inverse = np.linalg.inv(matrix)
    points = tuple((float(x), float(y)) for x, y in image)
    return Calibration(points, matrix, inverse, source, corner_lines, reprojection_rms_px)


def _project_point(point: Point, matrix: np.ndarray) -> Point | None:
    x, y, scale = matrix @ np.array((*point, 1.0))
    if not np.isfinite((x, y, scale)).all() or abs(scale) < 1e-9:
        return None
    return float(x / scale), float(y / scale)


def call_line(
    point: Point | None, kind: CourtKind, uncertainty_m: float = 0.20
) -> LineCall | None:
    """Classify a ground contact against the outer boundaries of the chosen court."""
    if not np.isfinite(uncertainty_m) or uncertainty_m < 0:
        raise ValueError("Uncertainty band must be finite and nonnegative")
    if point is None:
        return None
    x, y = point
    left, right = sidelines(kind)
    signed_margin = min(x - left, right - x, y, LENGTH_M - y)
    if signed_margin == 0 and uncertainty_m == 0:
        return "in"
    if abs(signed_margin) <= uncertainty_m:
        return "uncertain"
    return "in" if signed_margin > 0 else "out"


_LEFT, _RIGHT = sidelines("singles")
_FAR_SERVICE, _NEAR_SERVICE = NET_Y_M - SERVICE_DISTANCE_M, NET_Y_M + SERVICE_DISTANCE_M
# Far-left, far-right, near-right, near-left in each corner group.
COURT_KEYPOINTS: tuple[Point, ...] = (
    (0, 0), (DOUBLES_WIDTH_M, 0), (DOUBLES_WIDTH_M, LENGTH_M), (0, LENGTH_M),
    (_LEFT, 0), (_RIGHT, 0), (_RIGHT, LENGTH_M), (_LEFT, LENGTH_M),
    (_LEFT, _FAR_SERVICE), (_RIGHT, _FAR_SERVICE),
    (_RIGHT, _NEAR_SERVICE), (_LEFT, _NEAR_SERVICE),
    (DOUBLES_WIDTH_M / 2, _FAR_SERVICE), (DOUBLES_WIDTH_M / 2, _NEAR_SERVICE),
)
COURT_LINE_ENDPOINTS = ((0, 1), (3, 2), (0, 3), (1, 2), (4, 7), (5, 6), (8, 9), (11, 10), (12, 13))
COURT_LANDMARKS = dict(zip((
    "far_left_doubles", "far_right_doubles", "near_right_doubles", "near_left_doubles",
    "far_left_singles", "far_right_singles", "near_right_singles", "near_left_singles",
    "far_left_service", "far_right_service", "near_right_service", "near_left_service",
    "far_service_t", "near_service_t",
), COURT_KEYPOINTS, strict=True))
# The centre strap meets the court plane here. The model has no fixed post bases.
COURT_LANDMARKS["net_centre_ground"] = (DOUBLES_WIDTH_M / 2, NET_Y_M)


def calibrate_landmarks(landmarks: Mapping[str, Point], size: tuple[int, int]) -> Calibration:
    """Fit all marked intersections with normalized DLT and pixel-error refinement."""
    if not isinstance(landmarks, Mapping) or len(landmarks) < 4:
        raise ValueError("Mark at least four different named court landmarks.")
    unknown = landmarks.keys() - COURT_LANDMARKS.keys()
    if unknown:
        raise ValueError(f"Unknown court landmarks: {', '.join(sorted(unknown))}. "
                         f"Available names: {', '.join(COURT_LANDMARKS)}")
    if len(size) != 2 or not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError("Frame dimensions must be positive and finite.")
    world = np.asarray([COURT_LANDMARKS[name] for name in landmarks])
    try:
        image = np.asarray(list(landmarks.values()), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Each landmark must be a finite [x, y] pixel pair.") from exc
    if (image.shape != world.shape or not np.isfinite(image).all()
            or np.any(image < 0) or np.any(image >= size)):
        raise ValueError("Each landmark must be inside the selected frame.")

    def normalize(points):
        center = points.mean(axis=0)
        spread = np.linalg.norm(points - center, axis=1).mean()
        if spread < 1e-6:
            raise ValueError("Spread the marks across the court and use more than one line.")
        scale = np.sqrt(2) / spread
        transform = np.array([[scale, 0., -scale * center[0]], [0., scale, -scale * center[1]], [0., 0., 1.]])
        return project_points(points, transform), transform

    src, world_transform = normalize(world)
    dst, image_transform = normalize(image)
    xyz = np.column_stack((src, np.ones(len(src))))
    zeros = np.zeros_like(xyz)
    equations = np.vstack((np.column_stack((xyz, zeros, -dst[:, :1] * xyz)),
                           np.column_stack((zeros, xyz, -dst[:, 1:] * xyz))))
    _, singular, basis = np.linalg.svd(equations)
    if (singular[7] <= .001 * singular[0]
            or len(np.unique(image, axis=0)) != len(image)
            or cv2.contourArea(cv2.convexHull(src.astype(np.float32))) < .05
            or cv2.contourArea(cv2.convexHull(dst.astype(np.float32))) < .05):
        raise ValueError("Spread the marks across the court and use more than one line.")
    inverse_image_transform = np.linalg.inv(image_transform)
    fixed = int(np.argmax(np.abs(basis[-1])))
    initial = basis[-1] / basis[-1, fixed]

    def matrix(parameters):
        normalized = np.insert(parameters, fixed, 1.).reshape(3, 3)
        return inverse_image_transform @ normalized @ world_transform

    def residual(parameters):
        error = project_points(world, matrix(parameters)) - image
        return np.where(np.isfinite(error), error, 100 * max(size)).ravel()

    parameters = np.delete(initial, fixed)
    refined = least_squares(residual, parameters, method="lm", max_nfev=100)
    forward = matrix(refined.x)
    outer = np.asarray(COURT_KEYPOINTS[:4])
    denominators = np.column_stack((outer, np.ones(4))) @ forward[2]
    corners = project_points(outer, forward)
    if (not (np.all(denominators > 0) or np.all(denominators < 0))
            or not np.isfinite(corners).all()
            or np.max(np.abs(corners / size)) > 12
            or not cv2.isContourConvex(corners.astype(np.float32))
            or cv2.contourArea(corners.astype(np.float32), oriented=True) < 1
            or corners[:2, 1].mean() >= corners[2:, 1].mean()):
        raise ValueError("These marks do not form a court. Check the near, far, left and right labels.")
    rms = float(np.sqrt(np.mean(np.sum(residual(refined.x).reshape(-1, 2) ** 2, axis=1))))
    tolerance = 5. * np.hypot(*size) / np.hypot(1280, 720)
    if not refined.success or not np.isfinite(rms) or rms > tolerance:
        raise ValueError(f"Court landmarks disagree (reprojection RMS {rms:.2f} px; "
                         f"limit {tolerance:.2f} px). Check the labels and pixel coordinates.")
    return Calibration(tuple(map(tuple, corners)), np.linalg.inv(forward), forward, "manual", "doubles", rms)


def court_lines() -> np.ndarray:
    return np.asarray(COURT_KEYPOINTS, dtype=np.float32)[np.asarray(COURT_LINE_ENDPOINTS)]


def project_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a projective transform and preserve non-projectable points as NaN."""
    xyz = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        result = xyz[:, :2] / xyz[:, 2:]
    result[~np.isfinite(result).all(axis=1) | (np.abs(xyz[:, 2]) < 1e-9)] = np.nan
    return result


def white_line_mask(frame: np.ndarray) -> np.ndarray:
    """Find bright, low-chroma ridges while excluding uniformly light surfaces."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((11, 11), np.uint8)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    neutral = cv2.inRange(hsv, (0, 0, 145), (179, 100, 255))
    # Thin lines on clay can pick up colour from neighbouring pixels.
    faded = cv2.inRange(hsv, (0, 0, 125), (179, 150, 255))
    return (neutral & cv2.inRange(contrast, 8, 255)) | (faded & cv2.inRange(contrast, 17, 255))


def _segments(
    raw: np.ndarray, width: int, height: int
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Keep distinct baseline and sideline hypotheses, ordered by segment length."""
    groups: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = ([], [], [])
    lines = raw.reshape(-1, 4).astype(float)
    lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
    for index in np.argsort(-lengths):
        x1, y1, x2, y2 = lines[index]
        dx, dy = x2 - x1, y2 - y1
        slope = abs(dy) / max(abs(dx), 1e-6)
        length = lengths[index]
        midpoint_y = (y1 + y2) / 2
        if slope < 0.12 and length >= width * 0.16 and 0.15 < midpoint_y / height < 0.95:
            group = groups[0]
        elif slope >= 0.18 and abs(dy) >= height * 0.16:
            group = groups[1 if (x1 + x2) / 2 < width / 2 else 2]
        else:
            continue
        line = np.cross([x1, y1, 1], [x2, y2, 1]) / length
        if line[1] < 0 or (line[1] == 0 and line[0] < 0):
            line = -line
        probes = np.array([[width * .35, height * .4, 1], [width * .65, height * .7, 1]])
        if group is groups[0]:
            center = np.array([width / 2, 0, 1])
            y = -(center @ line) / line[1]
            # Keep a bounded number per height band so a thick or cluttered net
            # cannot crowd out the far and near baselines.
            if sum(abs(y + (center @ old) / old[1]) < height * .07 for old in group) >= 4:
                continue
        limit = 18 if group is groups[0] else 9
        if len(group) < limit and all(np.max(np.abs(probes @ (line - old))) > 4 for old in group):
            group.append(line)
    return groups


def detect_court(frame: np.ndarray) -> Calibration | None:
    """Fit outer doubles corners in a static, behind-baseline view using Hough lines."""
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / width)
    if scale < 1:
        frame = cv2.resize(frame, (960, round(height * scale)), interpolation=cv2.INTER_AREA)
    height, width = frame.shape[:2]
    mask = white_line_mask(frame)
    edges = cv2.Canny(mask, 40, 120)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(20, width // 25),
                          minLineLength=max(20, width // 10), maxLineGap=max(8, width // 28))
    if raw is None:
        return None
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(5, width // 64)), np.uint8))
    raw_horizontal = cv2.HoughLinesP(horizontal, 1, np.pi / 360, threshold=max(18, width // 32),
                                     minLineLength=width // 9, maxLineGap=width // 25)
    baselines, left_lines, right_lines = _segments(raw, width, height)
    if raw_horizontal is not None:
        direct = _segments(raw_horizontal, width, height)[0]
        baselines = direct + [line for line in baselines
                              if all(np.linalg.norm(line[:2] - other[:2]) > .012
                                     or abs(line[2] - other[2]) > 5 for other in direct)]
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_3)
    template = court_lines()
    fractions = np.linspace(.04, .96, 30, dtype=np.float32)[None, :, None]
    samples = template[:, :1, :] + fractions * (template[:, 1:, :] - template[:, :1, :])
    samples = np.ascontiguousarray(samples.reshape(-1, 1, 2))
    best_score = 0.0
    best_corners = None
    best_rms = None
    if not left_lines or not right_lines:
        return None
    sides = np.asarray(list(product(left_lines, right_lines)))
    ordered = sorted(baselines, key=lambda line: -(line[0] * width / 2 + line[2]) / line[1])
    # Intersect each baseline with every left/right hypothesis once.
    crossings = np.cross(np.asarray(ordered)[:, None, None, :], sides[None]) if ordered else []
    if not len(crossings):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        positions = crossings[..., :2] / crossings[..., 2:]
    world_corners = np.asarray(COURT_KEYPOINTS[:4], dtype=np.float32)
    for far, near in combinations(positions, 2):
        quads = np.concatenate((far, near[:, ::-1]), axis=1)
        valid = (quads >= 0).all(axis=(1, 2)) & (quads < [width, height]).all(axis=(1, 2))
        quads = quads[valid]
        far_width = quads[:, 1, 0] - quads[:, 0, 0]
        near_width = quads[:, 2, 0] - quads[:, 3, 0]
        depth = quads[:, 2:, 1].mean(axis=1) - quads[:, :2, 1].mean(axis=1)
        valid = ((depth >= height * .22) & (far_width >= width * .16)
                 & (near_width > 1.02 * far_width) & (near_width < 3.6 * far_width))
        for corners in quads[valid].astype(np.float32):
            if not cv2.isContourConvex(corners):
                continue
            matrix = cv2.getPerspectiveTransform(world_corners, corners)
            xy = cv2.perspectiveTransform(samples, matrix).reshape(-1, 2)
            if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= [width, height]):
                continue
            x, y = xy.round().astype(int).T
            x, y = np.minimum(x, width - 1), np.minimum(y, height - 1)
            offsets = distance[y, x].reshape(len(template), -1)
            support = (offsets <= max(2, width / 325)).mean(axis=1)
            if min(support) < .36 or support.mean() < .60:
                continue
            score = float(support.mean() + .35 * min(support)
                          + .12 * np.exp(-offsets / 2).mean())
            if score > best_score:
                best_score, best_corners = score, corners
                inliers = offsets[offsets <= max(2, width / 325)]
                best_rms = float(np.sqrt(np.mean(inliers ** 2)) / scale)
    if best_corners is None:
        return None
    return calibrate(best_corners / scale, source="hough", reprojection_rms_px=best_rms)
