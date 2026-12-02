"""Regression tests for inference scheduling and temporal interpolation."""

import numpy as np
import pytest

from .court import calibrate
from .court_keypoints import CourtFit
from .court_track import BackgroundMotion, CameraCuts, CourtKeyframe, CourtSampler, CourtSegment, CourtTrack
from .players import Detection, PlayerTracker, hit_keyframes, interpolate_players, player_keyframes, sample_players

CORNERS = np.asarray([(60, 40), (260, 40), (300, 200), (20, 200)], dtype=float)


def test_player_anchors_and_interpolation_stay_inside_segments():
    court = calibrate(CORNERS)
    track = CourtTrack([
        CourtSegment(0, 12, (CourtKeyframe(0, court),)),
        CourtSegment(13, 17, ()),
        CourtSegment(18, 29, (CourtKeyframe(18, court),)),
    ])
    anchors = player_keyframes(0, 30, 10)
    assert anchors == {0, 10, 20, 29}
    assert hit_keyframes([6, 18], track, anchors) == {6, 18}
    assert hit_keyframes([10, 14, 29], track, anchors) == {9, 28}
    left = Detection((132, 45, 164, 77), .8)
    right = Detection((148, 51, 180, 83), .9)
    result = interpolate_players({0: [left], 8: [right], 18: [right]}, track, 30, 10, (0, 18))
    middle = result[4][0]
    assert middle.detection.box == (140, 48, 172, 80)
    assert middle.detection.confidence == pytest.approx(.85)
    assert middle.foot_m == pytest.approx(court.project(middle.detection.feet))
    assert result[0][0].track_id == result[8][0].track_id
    assert result[18][0].track_id != result[8][0].track_id
    assert not any(result[9:18])


def test_player_iou_matching_uses_velocity_and_filters_spectators():
    court = calibrate(CORNERS)
    tracker = PlayerTracker(max_missing=10, predict_motion=True)

    def far(x):
        return Detection((x, 50, x + 36, 80), .85)

    near = Detection((143, 125, 175, 170), .9)
    spectator = Detection((0, 4, 18, 19), .99)
    start = tracker.update([far(90), near, spectator], court, 0)
    assert len(start) == 2
    following = tracker.update([near, far(105), spectator], court, 4)
    assert [p.track_id for p in following] == [start[1].track_id, start[0].track_id]
    assert tracker.update([far(135)], court, 12)[0].track_id == start[0].track_id


def test_players_accept_court_runoff_and_favor_persistent_low_boxes_without_calibration():
    court = calibrate(CORNERS)
    positions = [(5, -7), (14, 28), (5, -9), (-5, 15)]
    boxes = [Detection((x - 8, y - 30, x + 8, y), .9)
             for x, y in map(court.unproject, positions)]
    assert np.asarray([p.foot_m for p in PlayerTracker().update(boxes, court, 0)]) == pytest.approx(
        np.asarray(positions[:2]))

    near = Detection((35, 120, 80, 210), .8)
    far = Detection((137, 50, 159, 90), .8)
    spectator = Detection((0, 0, 24, 35), .99)
    passer = Detection((100, 75, 175, 200), .99)
    frames = interpolate_players(
        {0: [spectator, passer, near, far], 4: [spectator, near, far], 8: [spectator, near, far]},
        CourtTrack(), 9, 4, image_only=True,
    )
    assert all([p.detection.box for p in players] == [near.box, far.box] for players in frames)


def test_player_sampling_bisects_when_an_anchor_loses_a_player():
    court = calibrate(CORNERS)
    track = CourtTrack([CourtSegment(0, 8, (CourtKeyframe(0, court),))])
    player = Detection((132, 45, 164, 77), .9)
    observed = sample_players(
        [(i, np.asarray(i)) for i in range(9)], {0, 8}, track,
        lambda frame: [player] if frame < 5 else [],
    )
    assert sorted(observed) == [0, 4, 5, 6, 8]
    assert observed[4] == [player]
    assert observed[5] == []


def test_court_stride_matches_full_rate_through_camera_motion():
    seen = {1: [], 8: []}
    start, end, size = 0, 31, (320, 220)

    def infer(frame, stride):
        index = int(frame)
        seen[stride].append(index)
        shift = max(0, min(index - 14, 4)) * 7
        return CourtFit(calibrate(CORNERS + [shift, 0], source="learned"), 10, 10, .2)

    full = CourtSampler(1, size, lambda frame: infer(frame, 1))
    sparse = CourtSampler(8, size, lambda frame: infer(frame, 8))
    for index in range(end + 1):
        frame = np.asarray(index)
        moving = 15 <= index <= 18
        full.update(index, frame, moving)
        sparse.update(index, frame, moving)
    reference = CourtTrack(full.finish(start, end, size))
    optimized = CourtTrack(sparse.finish(start, end, size))
    assert len(seen[8]) < len(seen[1])
    assert set(range(13, 21)).issubset(seen[8])
    for index in range(end + 1):
        np.testing.assert_allclose(optimized.calibration_at(index).corners_px,
                                   reference.calibration_at(index).corners_px, atol=.25)


def test_camera_motion_ignores_small_local_changes():
    cuts = CameraCuts()
    original = np.full((360, 640, 3), 80, dtype=np.uint8)
    local = original.copy()
    local[50:70, 80:110] = 160
    assert not cuts.update(original)
    assert not cuts.update(local) and not cuts.moving
    assert not cuts.update(local + 12) and cuts.moving


def test_background_motion_detects_slow_pan_and_ignores_local_changes_and_cuts():
    import cv2

    image = np.random.default_rng(4).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    motion = BackgroundMotion()
    motion.update(0, image)
    for index in range(1, 5):
        local = image.copy()
        local[35:60, 18 * index:18 * index + 25] = 255
        motion.update(index * 6, local)
    assert not motion.detected

    def slide(x):
        return cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, 0]]), (320, 180))

    motion.update(30, slide(20), cut=True)
    motion.update(36, slide(21))
    assert not motion.detected
    motion.update(42, slide(22))
    motion.update(48, slide(23))
    assert motion.detected
