"""Metric pinhole cameras recovered from tracked court homographies."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .court import DOUBLES_WIDTH_M, LENGTH_M
from .court_track import CourtTrack

_COURT_GRID = np.stack(np.meshgrid(np.linspace(0, DOUBLES_WIDTH_M, 5), np.linspace(0, LENGTH_M, 9)),
                       axis=-1).reshape(-1, 2)
_COURT_GRID_H = np.column_stack((_COURT_GRID, np.ones(len(_COURT_GRID))))


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    court_y_sign: int
    projection: np.ndarray
    plane_rms_px: float
    focal_from_prior: bool

    @property
    def overhead(self) -> bool:
        return abs(self.R[2, 2]) >= .94

    def ground_at_height(self, pixel: tuple[float, float], height: float) -> np.ndarray | None:
        """Intersect an image ray with a horizontal plane in metres."""
        ray = self.projection[:2] - np.asarray(pixel)[:, None] * self.projection[2]
        try:
            xy = np.linalg.solve(ray[:, :2], -ray[:, 3] - height * ray[:, 2])
        except np.linalg.LinAlgError:
            return None
        depth = self.projection[2] @ (*xy, height, 1.)
        return xy if np.isfinite(xy).all() and depth > .1 else None


def recover_camera(
    homography: np.ndarray, image_size: tuple[int, int], *, focal_prior_px: float | None = None,
) -> Camera | None:
    """Decompose a court-to-image homography in metres, with +z above the court."""
    h = np.asarray(homography, dtype=float)
    if h.shape != (3, 3) or not np.isfinite(h).all() or abs(h[2, 2]) < 1e-12:
        return None
    h = h / h[2, 2]
    width, height = image_size
    cx, cy = width / 2, height / 2
    a, b = h[:2, :2] - np.outer((cx, cy), h[2, :2])
    c = h[2, :2]
    # r1 · r2 = 0 and |r1|² = |r2|², linear in 1/f².
    lhs = np.array([a[0] * a[1] + b[0] * b[1], np.sum(a*a * (1, -1) + b*b * (1, -1))])
    rhs = np.array([-c[0] * c[1], c[1]**2 - c[0]**2])
    signal = np.linalg.norm(rhs)
    scale = np.sum(a*a + b*b) / width**2
    inverse_f2 = float(lhs @ rhs / (lhs @ lhs)) if np.linalg.norm(lhs) > 1e-12 else 0.
    focal = inverse_f2**-.5 if inverse_f2 > 0 else 0.
    from_prior = (signal < .005 * scale or not .35 * width <= focal <= 8 * width
                  or np.linalg.norm(lhs * inverse_f2 - rhs) > .25 * signal)
    if from_prior:
        focal = float(width if focal_prior_px is None else focal_prior_px)
    if not np.isfinite(focal) or focal <= 0:
        return None
    K = np.array(((focal, 0., cx), (0., focal, cy), (0., 0., 1.)))
    x, y, t = np.linalg.solve(K, h).T
    length = (np.linalg.norm(x) + np.linalg.norm(y)) / 2
    if length <= 1e-12 or np.linalg.norm(np.cross(x, y)) < 1e-8 * length**2:
        return None
    x, y, t = x / length, y / length, t / length
    u, _, vh = np.linalg.svd(np.column_stack((x, y, np.cross(x, y))))
    R = u @ vh
    # Court x points image-right and court y points toward the near baseline.
    # Those axes with +z up can be left-handed. Keep R a proper rotation in
    # (court x, sign * court y, z), and project from the public court axes.
    sign = 1 if (-R.T @ t)[2] > 0 else -1
    R = R * (1, sign, sign)
    if (-R.T @ t)[2] <= 0:
        return None
    projection = K @ np.column_stack((R * (1, sign, 1), t))
    expected = _COURT_GRID_H @ h.T
    predicted = _COURT_GRID_H @ projection[:, (0, 1, 3)].T
    if np.any(predicted[:, 2] <= 0) or np.any(expected[:, 2] <= 0):
        return None
    # Compare only visible landmarks. Extrapolated near corners can be thousands
    # of pixels outside a cropped clip and are irrelevant to the ball residual.
    expected = expected[:, :2] / expected[:, 2:]
    visible = np.all((expected >= 0) & (expected < image_size), axis=1)
    delta = predicted[:, :2] / predicted[:, 2:] - expected
    if visible.sum() >= 6 and np.max(np.abs(delta[visible])) > .25:
        # The SVD is a rotation-space fit. Polish the pose in image space
        # where the court was observed, keeping the recovered focal length.
        world = np.column_stack((_COURT_GRID[visible] * (1, sign), np.zeros(visible.sum())))
        vector, _ = cv2.Rodrigues(R)
        # OpenCV 5 can leave a flat translation vector unchanged. Use its
        # column-vector form at the boundary and keep a flat vector internally.
        vector, refined_t = cv2.solvePnPRefineLM(world, expected[visible], K, None, vector, t.reshape(3, 1).copy())
        refined_R, _ = cv2.Rodrigues(vector)
        refined_t = refined_t.ravel()
        refined = K @ np.column_stack((refined_R * (1, sign, 1), refined_t))
        adjusted = _COURT_GRID_H @ refined[:, (0, 1, 3)].T
        if np.all(adjusted[:, 2] > 0) and (-refined_R.T @ refined_t)[2] > 0:
            R, t, projection = refined_R, refined_t, refined
            delta = adjusted[:, :2] / adjusted[:, 2:] - expected
    if visible.any():
        delta = delta[visible]
    return Camera(K, R, t, sign, projection, float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))), from_prior)


class CourtCameras:
    """Cache decompositions within one analysis, including fractional bounce frames."""

    def __init__(self, court: CourtTrack, image_size: tuple[int, int]) -> None:
        self.court = court
        self.image_size = image_size
        # Cache the homography values rather than frame numbers so a fixed
        # calibration is decomposed only once.
        self._recover = lru_cache(maxsize=512)(self._recover_matrix)

    def __getstate__(self) -> dict:
        # Helper processes rebuild the cache; recovery is deterministic.
        return {"court": self.court, "image_size": self.image_size}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["court"], state["image_size"])

    def _recover_matrix(self, values: tuple[float, ...]) -> Camera | None:
        return recover_camera(np.asarray(values).reshape(3, 3), self.image_size)

    def at(self, frame: float) -> Camera | None:
        segment = self.court.segment_at(frame)
        if segment is None or segment.tracking_gap:
            return None
        calibration = self.court.calibration_at(frame)
        if calibration is None or calibration.support_polygon_px is not None:
            return None
        return self._recover(tuple(calibration.court_to_image.ravel()))
