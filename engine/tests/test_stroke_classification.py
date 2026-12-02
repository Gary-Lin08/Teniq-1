from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tennis_engine.ball import BallPoint
from tennis_engine.court import calibrate
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.match import _recover_contacts
from tennis_engine.players import Detection, near_contact_player
from tennis_engine.pose import Pose, PoseDetector, ball_contact_reason, classify_shot, groundstroke_hand
from tennis_engine.profiling import StageTimings
from tennis_engine.schema import Evidence, PlayerFrame, PlayerObservation, Shot


def shot(xy=(60, 55)):
    return Shot(frame=8, time_s=8 / 30, player_id=2, position_px=xy, reversal_deg=None)


def player():
    return PlayerObservation(track_id=4, player_id=2, box_px=(30, 10, 90, 110), foot_m=(4., 2.), confidence=.9)


def test_crop_maps_torchvision_coordinates_to_the_source():
    detector = object.__new__(PoseDetector)
    detector.device = torch.device("cpu")

    def model(images):
        assert images[0].shape == (3, 115, 94)
        points = torch.zeros(1, 17, 3)
        points[0, :, :2] = torch.tensor([49., 57.])
        return [{"boxes": torch.tensor([[30., 30., 64., 115.]]), "scores": torch.tensor([.99]),
                 "keypoints": points, "keypoints_scores": torch.ones(1, 17)}]

    detector.model = model
    result = detector.detect(np.zeros((120, 300, 3), dtype=np.uint8), (160, 35, 194, 120))
    assert result is not None and result.head_px == (179., 62.)


def test_near_contact_requires_unique_reachable_court_side_player():
    court = calibrate([(20, 20), (100, 20), (100, 100), (20, 100)])
    near = Detection((51, 53, 70, 103), .95)
    far = Detection((53, 4, 69, 48), .99)
    distant = Detection((110, 53, 125, 102), .99)
    assert near_contact_player([near, far, distant], court, (78., 82.))[0] == near
    assert near_contact_player([near, replace(near, box=(62, 54, 80, 103))], court, (78., 82.)) is None
    assert near_contact_player([near], court, (78., 100.)) is None


def test_redetection_attributes_only_a_missing_hitter_and_preserves_the_shot(monkeypatch):
    calibration = calibrate([(20, 20), (100, 20), (100, 100), (20, 100)])
    court = CourtTrack([CourtSegment(0, 17, (CourtKeyframe(0, calibration),))])
    original = shot((78., 82.)).model_copy(update={
        "player_id": None, "hitter_side": "near", "speed_kmh": 104.,
        "event_evidence": Evidence(method="learned", confidence=.25, reason="hitter_untracked"),
    })
    roster = [PlayerFrame(frame=i, players=[]) for i in range(18)]
    roster[7].players.append(PlayerObservation(track_id=12, player_id=1, box_px=(51, 53, 70, 103),
                                               foot_m=calibration.project((60.5, 103.)), confidence=.95))

    @contextmanager
    def read_video(_, *, frame_indices):
        assert frame_indices == [8]
        yield 30, iter([np.zeros((120, 120, 3), dtype=np.uint8)])

    monkeypatch.setattr("tennis_engine.match.open_video", read_video)
    detector = SimpleNamespace(detect=lambda *_: [Detection((51, 53, 70, 103), .95)])
    points = [BallPoint((78. + 2 * i, 82. - 4 * i), .9) for i in range(18)]
    recovered, = _recover_contacts(Path("fixture.mp4"), [original], roster, court, detector,
                                  points=points, fps=30, cuts=[], events=[8], image_size=(120, 120),
                                  timings=StageTimings())
    assert recovered.player_id == 1 and recovered.hitter_evidence.original_track_id == 12
    assert recovered.event_evidence.reason is None and recovered.event_evidence.confidence == .25
    assert (recovered.frame, recovered.position_px, recovered.speed_kmh) == (8, (78., 82.), 104.)
    assert roster[8].players[0].foot_uncertainty is not None
    assert original.player_id is None and roster[9].players == []


def test_low_vertical_rebound_and_unobserved_outgoing_flight_abstain():
    points = [BallPoint((60., 108. - 6 * abs(i - 8)), .9) for i in range(18)]
    options = dict(start=0, stop=len(points), fps=30)
    args = (shot((60., 108.)), player().box_px, points, CourtTrack())
    assert ball_contact_reason(*args, **options) == "low_vertical_rebound"
    assert ball_contact_reason(shot(), *args[1:], **options) is None
    points[9:] = [replace(point, interpolated=True) for point in points[9:]]
    assert ball_contact_reason(*args, **options) == "outgoing_flight_unavailable"
    assert ball_contact_reason(shot(), player().box_px, [BallPoint((60., 55.), .9)] * 18, CourtTrack(),
                               **options) == "outgoing_flight_unavailable"


BASE = Pose((60, 28), ((73, 49), (47, 49)), ((71, 70), (49, 70)), ((62, 59), (45, 58)), .95)


def test_far_player_uses_court_facing_axis_when_coco_swaps():
    swapped = replace(BASE, shoulders_px=BASE.shoulders_px[::-1], wrists_px=((67, 55), (77, 54)))
    path = {-6: replace(swapped, wrists_px=((63, 50), (82, 60))), 0: swapped, 6: BASE}
    classified = classify_shot(shot((82, 57)), swapped, player(), first=False, bounced=True,
                               swing=path, right_direction=-1.)
    assert classified.type == "backhand"


def test_cross_body_wrist_path_resolves_central_contact_or_rejects_conflict():
    path = {-6: replace(BASE, wrists_px=((64, 56), (37, 60))), 0: BASE,
            6: replace(BASE, wrists_px=((64, 56), (79, 51)))}
    for xy, kind in (((60, 57), "forehand"), ((76, 57), "unknown")):
        classified = classify_shot(shot(xy), BASE, player(), first=False, bounced=True,
                                   swing=path, right_direction=-1.)
        assert classified.type == kind


def test_hand_vote_requires_a_near_wrist_and_independent_motion():
    end = replace(BASE, wrists_px=((62, 59), (79, 51)))
    assert groundstroke_hand(shot((43, 58)), BASE, {-6: BASE, 0: BASE, 6: end}) == "right"
    assert groundstroke_hand(shot((43, 58)), BASE, {-6: BASE, 0: BASE, 6: BASE}) is None
