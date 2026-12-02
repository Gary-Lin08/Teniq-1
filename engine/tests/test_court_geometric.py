import cv2
import numpy as np
import pytest

from tennis_engine.court import COURT_KEYPOINTS, calibrate, court_corner_displacement, court_lines, project_points
from tennis_engine.court_alignment import PaintDistance, paint_mask
from tennis_engine.court_geometric import fit_geometric
from tennis_engine.court_propagation import CourtObstacles, propagate_court
from tennis_engine.court_track import CourtTrack


def render(size, corners, color, *, partial=False):
    frame = np.full((*size[::-1], 3), color, dtype=np.uint8)
    world = np.asarray(COURT_KEYPOINTS[:4], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(world, np.asarray(corners, dtype=np.float32))
    lines = court_lines() if not partial else court_lines()[[4, 6, 8]]
    for start, end in project_points(lines.reshape(-1, 2), matrix).reshape(-1, 2, 2):
        cv2.line(frame, tuple(start.round().astype(int)), tuple(end.round().astype(int)),
                 (212, 226, 228), 3, cv2.LINE_AA)
    return frame, matrix


@pytest.mark.parametrize(("size", "corners", "color"), [
    ((960, 540), [(75, 445), (75, 95), (837, 95), (837, 445)], (67, 87, 61)),
    ((960, 540), [(38, 305), (465, 474), (895, 276), (450, 205)], (131, 105, 66)),
    ((960, 540), [(327, 135), (615, 128), (858, 472), (86, 450)], (57, 106, 163)),
    ((540, 960), [(193, 92), (439, 155), (380, 834), (65, 755)], (126, 102, 67)),
], ids=["top-down", "side", "behind-baseline", "portrait"])
def test_geometric_calibration(size, corners, color):
    frame, truth = render(size, corners, color)
    mask = paint_mask(frame)
    result = fit_geometric(frame, mask, PaintDistance(mask))
    assert result is not None
    assert result.alignment.automatic
    assert result.alignment.median_px <= 3
    assert result.calibration.source == "geometric"
    # The paint is symmetric. Compare the complete unordered set of landmarks.
    world = np.asarray(COURT_KEYPOINTS)
    fitted = project_points(world, result.calibration.court_to_image)
    expected = project_points(world, truth)
    errors = np.linalg.norm(fitted[:, None] - expected[None, :], axis=2)
    assert errors.min(axis=1).max() < 5


def test_geometric_refuses_service_box_without_baseline():
    frame, _ = render((640, 480), [(80, 65), (535, 77), (630, 558), (-85, 540)],
                      (76, 108, 73), partial=True)
    mask = paint_mask(frame)
    assert fit_geometric(frame, mask, PaintDistance(mask)) is None


def test_geometric_refuses_shadow_grid_crossing_faint_court():
    size, clay = (960, 540), (109, 122, 173)
    frame, _ = render(size, [(164, 103), (750, 107), (886, 465), (76, 466)], clay)
    # The actual markings are too faded to localize reliably.
    frame = cv2.addWeighted(frame, .04, np.full_like(frame, clay), .96, 0.)
    # Narrow gaps between pairs of shadows create bright clay ridges. Give
    # the gaps the topology of a court, with perspective a court cannot have.
    shadow_grid = cv2.getPerspectiveTransform(
        np.asarray(COURT_KEYPOINTS[:4], dtype=np.float32),
        np.float32([(172, 111), (627, 123), (811, 455), (297, 350)]),
    )
    lines = project_points(court_lines().reshape(-1, 2), shadow_grid).round().astype(int).reshape(-1, 2, 2)
    lighting = np.full(frame.shape[:2], 255, dtype=np.uint8)
    for width, level in ((15, 133), (3, 255)):
        for start, end in lines:
            cv2.line(lighting, tuple(start), tuple(end), level, width, cv2.LINE_AA)
    frame = (frame * (lighting[..., None] / 255.)).astype(np.uint8)
    mask = paint_mask(frame)
    assert PaintDistance(mask).measure(shadow_grid).within_4px > .95
    assert fit_geometric(frame, mask, PaintDistance(mask)) is None


def test_paint_mask_preserves_stripes_on_dense_clay_texture():
    shape = (240, 320)
    # Alternate small light and dark patches at a contrast below the paint.
    y, x = np.indices(shape)
    texture = ((x // 3 + y // 3) % 2) * 10
    clay = (np.array([109, 122, 173]) + texture[..., None]).astype(np.uint8)
    cv2.line(clay, (24, 122), (295, 122), (205, 215, 220), 3)
    mask = paint_mask(clay)
    assert mask[122, 32:-32].all()
    assert not mask[40:100, 32:-32].any()


def test_propagation_brackets_occluded_joins_but_withholds_frames_without_paint():
    frame, _ = render((640, 480), [(170, 75), (470, 75), (600, 415), (40, 415)],
                      (76, 108, 73))
    mask = paint_mask(frame)
    seed = fit_geometric(frame, mask, PaintDistance(mask))
    assert seed is not None
    blocked_joins = [(x - 20, y - 24, x + 20, y + 20) for x, y in seed.calibration.corners_px]
    frames = [frame, frame, frame, np.full_like(frame, (76, 108, 73)), frame, frame, frame]
    segments = propagate_court(
        frames, len(frames), [0], {0: seed.calibration, 6: seed.calibration},
        lambda index: CourtObstacles(blocked_joins if index == 1 else ()),
    )
    track = CourtTrack(segments)
    assert track.calibration_at(1) is not None
    assert track.calibration_at(1).reprojection_rms_px is None
    assert track.calibration_at(3) is None
    ground = (5., 10.)
    assert track.geometric_rms_at(0, ground) >= 1.5
    assert track.geometric_rms_at(.5, ground) is None
    assert track.geometric_rms_at(3, ground) is None


@pytest.mark.parametrize("duration", [1, 5])
def test_propagation_requires_consecutive_support_for_a_one_sideline_alias(duration):
    size, background = (640, 560), (67, 87, 61)
    corners = np.array([(190, 45), (410, 45), (410, 515), (190, 515)])
    # Shift by one doubles alley so several lines still match the true court.
    shifted = corners + [28, 0]
    court, _ = render(size, corners, background)
    alias, _ = render(size, shifted, background)
    damaged = court.copy()
    damaged[90:465, 185:309] = background
    damaged = np.maximum(damaged, alias)
    for x in (30, 68, 114, 510, 570, 616):
        for y in (106, 173, 221, 284, 371, 418, 492):
            for frame in (court, damaged):
                cv2.circle(frame, (x, y), 3, (30, 49, 28), -1)
    baseline = calibrate(corners, source="geometric")
    challenger = calibrate(shifted, source="geometric")
    paint = PaintDistance(paint_mask(damaged))
    assert paint.measure(challenger.court_to_image).automatic
    assert paint.coverage(challenger.court_to_image) >= paint.coverage(baseline.court_to_image) + .05
    frames = [court, court, *([damaged] * duration), court]
    segments = propagate_court(
        frames, len(frames), [0], {0: baseline, 2: challenger, len(frames) - 1: baseline},
        lambda _: CourtObstacles(),
    )
    track = CourtTrack(segments)
    for index in range(2, min(6, 2 + duration)):
        assert court_corner_displacement(track.calibration_at(index), baseline) < 8.
    if duration == 5:
        assert court_corner_displacement(track.calibration_at(6), challenger) < 8.
