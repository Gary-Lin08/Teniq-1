import numpy as np
import pytest

from tennis_engine.analysis import _player_frames
from tennis_engine.court import DOUBLES_WIDTH_M, NET_Y_M, calibrate
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.far_players import (
    _confirm_foreground,
    _source_boxes,
    _track,
    merge_far_players,
    recover_far_players,
    search_calibrations,
)
from tennis_engine.players import Detection, Player


def _calibration(dx=0):
    return calibrate([(200 + dx, 160), (420 + dx, 160), (540 + dx, 520), (90 + dx, 520)])


def _segment(start, end, calibration):
    return CourtSegment(start, end, (CourtKeyframe(start, calibration),))


def _person(court, x=5., y=2., confidence=.9):
    px, py = court.unproject((x, y))
    return Detection((px - 9, py - 36, px + 9, py), confidence)


def test_search_geometry_requires_short_agreeing_brackets_within_scene():
    left, right = _calibration(), _calibration(20)
    court = CourtTrack((_segment(0, 10, left), _segment(17, 20, right), _segment(90, 95, right)))
    search = search_calibrations(court, 0, 96, 30.)
    assert search[13].unproject((5., 3.))[0] == pytest.approx(
        left.unproject((5., 3.))[0] + 20 * (13 - 10) / (17 - 10), abs=.01
    )
    assert court.calibration_at(13) is None
    assert 50 not in search
    assert 13 not in search_calibrations(court, 11, 21, 30.)

    different = CourtTrack((_segment(0, 10, left), _segment(17, 20, _calibration(100))))
    assert 13 not in search_calibrations(different, 0, 21, 30.)


def test_track_rejects_outside_people_and_isolated_weak_detections():
    court = _calibration()
    search = dict.fromkeys(range(21), court)
    samples = {}
    for frame in (0, 5, 10, 15, 20):
        player = _person(court, x=5. + .07 * frame, confidence=.17 if frame == 10 else .85)
        spectators = [_person(court, x=-3.5, confidence=.99), _person(court, y=-7., confidence=.99),
                      _person(court, y=NET_Y_M + 1, confidence=.99)]
        samples[frame] = [*spectators, player]
    chosen = _track(samples, search, 30., overhead=False)
    assert set(chosen) == set(search)
    assert chosen[10].box == samples[10][-1].box
    assert chosen[9].confidence < .17

    weak = {frame: [_person(court, confidence=.18)] for frame in samples}
    assert _track(weak, search, 30., overhead=False) == {}


def test_track_never_extrapolates_or_bridges_long_observation_gaps():
    court = _calibration()
    search = dict.fromkeys(range(80), court)
    samples = {i: [_person(court)] for i in (5, 10, 15, 50, 55, 60)}
    chosen = _track(samples, search, 30., overhead=False)
    assert len(chosen) == 11
    assert 0 not in chosen and 30 not in chosen and 79 not in chosen


def test_recovery_separates_paths_on_either_side_of_cut():
    calibration = _calibration()
    court = CourtTrack((_segment(0, 29, calibration),))
    image = np.zeros((560, 640, 3), dtype=np.uint8)
    requests = []

    def read(indices):
        requests.append(tuple(indices))
        return ((index, image) for index in indices)

    class Cameras:
        @staticmethod
        def at(_):
            return None

    track = recover_far_players(read, lambda *_, **__: [], court, Cameras(), 30, [0, 15], stride=15, fps=30.)
    assert not track
    assert requests == [(0, 5, 10, 14), (15, 20, 25, 29)]


def test_rotated_crop_restores_boxes_and_rejects_artificial_boundary():
    image = np.zeros((150, 180, 3), dtype=np.uint8)

    def detect(crop, minimum, *, scale):
        assert crop.shape[:2] == (100, 80)
        assert minimum == .12
        return [Detection((20, 14, 65, 39), .8), Detection((20, 0, 65, 23), .9)]

    boxes = list(_source_boxes(image, (30, 40, 130, 120), detect, scale=1.5, minimum=.12, rotation=1))
    assert boxes == [Detection((44, 55, 69, 100), .8)]


def test_foreground_confirmation_needs_person_evidence_throughout_track():
    box = Detection((50, 50, 90, 90), .4)
    track = dict.fromkeys(range(17), box)
    image = np.zeros((160, 160, 3), dtype=np.uint8)

    def read(indices):
        return ((index, image) for index in indices)

    def always_person(*_, **__):
        return [Detection((30, 30, 70, 70), .9)]

    assert _confirm_foreground(track, read, always_person)
    assert not _confirm_foreground(track, read, lambda *_, **__: [])


def test_merge_keeps_near_boxes_and_keeps_estimated_geometry_out_of_output():
    calibration = _calibration()
    court = CourtTrack((_segment(0, 0, calibration), _segment(2, 2, calibration)))
    far = _person(calibration)
    near = Player(1, _person(calibration, y=15.), (5., 15.))
    unknown_near = Player(1, near.detection, None)
    old_far = Player(2, far, (5., 2.))
    duplicate = Player(2, far, None)
    merged = merge_far_players(
        [[near, old_far], [unknown_near, duplicate], [near]], dict.fromkeys(range(3), far), court, [0],
    )
    assert merged[0][0] is near
    assert merged[1][0] is unknown_near
    assert [len(row) for row in merged] == [2, 2, 2]
    observations = [frame.players[-1] for frame in _player_frames(merged)]
    assert {p.player_id for p in observations} == {2}
    assert len({p.track_id for p in observations}) == 1
    assert observations[0].foot_m == pytest.approx((5., 2.))
    assert observations[1].foot_m is None
