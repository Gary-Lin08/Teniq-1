import cv2
import numpy as np

from tennis_engine.court import calibrate, court_lines, project_points
from tennis_engine.court_visibility import FrameMaps, frame_paint, line_distance, validate_court
from tennis_engine.plausibility import plausible_bounce, plausible_hits
from tennis_engine.ball import BallPoint
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.hit_decoding import decode_strokes
from tennis_engine.players import Detection, Player, far_player_keyframes, interpolate_far_players, select_singles_players
from tennis_engine.schema import Shot


def test_plausible_homography_needs_visible_court_lines():
    fit = calibrate([(400, 230), (850, 230), (1070, 640), (210, 640)])
    image = np.full((720, 1280, 3), (80, 135, 75), dtype=np.uint8)
    assert validate_court(fit, image).reason == "line_support"
    for segment in court_lines():
        start, end = np.rint(project_points(segment, fit.court_to_image)).astype(int)
        cv2.line(image, start, end, (245, 245, 245), 3)
    assert validate_court(fit, image).accepted
    malformed = calibrate([(-324, 81), (1160, 8), (1161, 632), (-416, 562)])
    assert validate_court(malformed, image).reason == "geometry"
    assert plausible_bounce(BallPoint((630, 370), .95), fit)
    assert not plausible_bounce(BallPoint((630, 30), .95), fit)



def test_precomputed_frame_maps_give_the_same_validation():
    fit = calibrate([(400, 230), (850, 230), (1070, 640), (210, 640)])
    shifted = calibrate([(408, 238), (858, 238), (1078, 648), (218, 648)])
    misplaced = calibrate([(414, 244), (864, 244), (1084, 654), (224, 654)])
    image = np.full((720, 1280, 3), (80, 135, 75), dtype=np.uint8)
    for segment in court_lines():
        start, end = np.rint(project_points(segment, fit.court_to_image)).astype(int)
        cv2.line(image, start, end, (245, 245, 245), 3)
    maps = FrameMaps(lambda: line_distance(image), lambda: frame_paint(image))
    for candidate in (fit, shifted, misplaced):
        assert validate_court(candidate, image, maps) == validate_court(candidate, image)
    assert validate_court(shifted, image, maps).accepted
    assert not validate_court(misplaced, image, maps).accepted

def test_hit_gate_checks_reach_and_suppresses_peaks_by_time():
    points = [None] * 25
    players = [[] for _ in points]
    near = Player(1, Detection((190, 80, 210, 120), .9), (4, 20))
    for frame in (2, 6, 12, 22):
        points[frame] = BallPoint((200, 100), .9)
    players[2] = [near]
    players[6] = [near]
    players[12] = [Player(2, Detection((10, 10, 20, 20), .9), (0, 0))]
    shots = [Shot(frame=f, time_s=None, player_id=None, position_px=(200, 100), reversal_deg=None,
                  method="learned", confidence=c) for f, c in ((2, .5), (6, .9), (12, .99), (22, .8))]
    assert [(shot.frame, shot.player_id) for shot in plausible_hits(shots, points, players, fps=30)] == [
        (6, 1), (22, None),
    ]


def test_learned_strokes_use_depth_reach_spacing_and_rally_boundaries():
    points = [BallPoint((180, 120), .95)] * 110
    points[68:83] = [None] * 15
    roster = [[] for _ in points]
    near = Player(4, Detection((155, 90, 200, 150), .9), (5., 20.))
    far = Player(7, Detection((165, 97, 200, 146), .9), (5., 4.))
    out_of_reach = Player(8, Detection((10, 25, 30, 55), .9), (2., 20.))
    roster[10], roster[14], roster[19] = [near], [near], [near]
    roster[37], roster[60], roster[85] = [], [out_of_reach], [far]
    proposals = [Shot(frame=f, time_s=None, player_id=None, position_px=(180, 120), reversal_deg=None,
                      method="learned", confidence=c)
                 for f, c in ((10, .55), (14, .90), (19, .99), (37, .6), (60, .8), (85, .90))]
    strokes = decode_strokes(
        proposals, points, roster, fps=30., image_size=(1280, 720), calibration_at=lambda _: None,
        reversals={10: (1, 4.), 14: (1, 4.), 37: (2, 4.), 60: (1, 4.), 85: (2, 4.)},
    )
    assert [(s.shot.frame, s.side, s.shot.player_id) for s in strokes] == [(14, 1, 4), (37, 2, None), (85, 2, 7)]
    assert strokes[1].shot.event_evidence.reason == "hitter_untracked"
    assert strokes[1].shot.confidence < .6


def test_untracked_hit_uses_court_length_turn_with_camera_pan():
    points = []
    calibrations = []
    for frame in range(21):
        # Rotate the court length into image x, with a 12 px/frame pan.
        x = 160 + 12 * frame
        calibration = calibrate([(x, 620), (x, 280), (x + 510, 280), (x + 510, 620)], source="geometric")
        calibrations.append(calibration)
        ground = (5., 1. + .4 * abs(frame - 10))
        points.append(BallPoint(calibration.unproject(ground), .95))
    proposal = Shot(frame=10, time_s=None, player_id=None, position_px=points[10].xy, reversal_deg=None,
                    method="learned", confidence=.08)
    strokes = decode_strokes([], points, [[] for _ in points], fps=30., image_size=(1280, 720),
                             calibration_at=calibrations.__getitem__, untracked_proposals=[proposal],
                             reversals={})
    [stroke] = strokes
    assert (stroke.shot.frame, stroke.side, stroke.shot.player_id) == (10, 2, None)
    assert stroke.shot.event_evidence.reason == "hitter_untracked"
    assert stroke.shot.confidence < proposal.confidence


def test_far_side_prefers_persistent_player_and_interpolates_on_court():
    calibration = calibrate([(400, 210), (800, 210), (1100, 640), (180, 640)])
    court = CourtTrack([CourtSegment(0, 9, (CourtKeyframe(0, calibration),))])

    def box(x, y, height=35):
        px, py = calibration.unproject((x, y))
        return Detection((px - 9, py - height, px + 9, py), .92)

    frames = {0: [box(5., 4.)], 3: [box(5.3, 4.), box(8., 6., 60), box(30., 0.)],
              6: [box(5.6, 4.)], 9: [box(6., 4.)]}
    tracks = interpolate_far_players(frames, court, 10, 15, [0], first_id=10)
    selected = select_singles_players(tracks, [BallPoint((180, 120), .95)] * 10, [0],
                                      max_gap=12, far_crop=True)
    assert [len(players) for players in selected] == [1] * 10
    assert {players[0].track_id for players in selected} == {10}
    assert selected[1][0].foot_m[0] > selected[0][0].foot_m[0]


def test_far_crop_anchors_use_stride_five_only_during_play():
    points = [None] * 48
    points[7:19] = [BallPoint((600, 300), .9)] * 12
    points[37:44] = [BallPoint((600, 300), .9)] * 7
    assert far_player_keyframes(points, len(points), [0], stride=15, max_gap=13, rally_only=True) == {
        7, 12, 17, 18, 37, 42, 43,
    }


def test_measured_legs_can_locate_a_reversal_during_short_ball_occlusion():
    points = [None] * 20
    for i in (5, 6, 7, 11, 12, 13, 14):
        points[i] = BallPoint((180, 120 + 4 * abs(i - 8)), .95)
    hit = Shot(frame=7, time_s=7 / 30., player_id=None, position_px=points[7].xy, reversal_deg=None,
               method="learned", confidence=.8)
    strokes = decode_strokes([hit], points, None, fps=30., image_size=(1280, 720),
                             calibration_at=lambda _: None)
    assert [(stroke.shot.frame, stroke.side) for stroke in strokes] == [(7, 2)]


def test_near_reach_accepts_upward_return_and_disappearance_across_practice_gap():
    near = Player(4, Detection((220, 210, 290, 370), .9), (5., 20.))
    points = [None] * 53
    for start in (5, 24):
        for j in range(4):
            points[start + j] = BallPoint((326 - 3 * j, 133 + 12 * j), .95)
    for j in (1, 2, 3):
        points[8 + j] = BallPoint((317 + 10 * j, 169 - 14 * j), .95)
    # The sparse gap between frame 11 and 24 is exactly 0.4 s at 30 FPS.
    # Move the first sample of the next feed one frame later.
    points[24] = None
    points[24 + 4] = BallPoint((314, 181), .95)
    proposals = [Shot(frame=i, time_s=None, player_id=None, position_px=points[i].xy,
                      reversal_deg=None, method="learned", confidence=.95) for i in (8, 28)]
    strokes = decode_strokes(proposals, points, [[near]] * len(points), fps=30, image_size=(1280, 720),
                             calibration_at=lambda _: None, reversals={}, near_rule=True, reversal_radius=0)
    assert [(s.shot.frame, s.side, s.reach_method) for s in strokes] == [
        (8, 1, "near_racket_turn"), (28, 1, "near_racket_disappearance"),
    ]


def test_uncalibrated_video_reports_image_observations_only(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path
    from types import SimpleNamespace

    import torch

    from tennis_engine import analysis

    images = [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(8)]

    @contextmanager
    def video(*args, frame_indices=None, **kwargs):
        yield 30., (images[i] for i in (frame_indices if frame_indices is not None else range(len(images))))

    monkeypatch.setattr(analysis, "open_video", video)
    fit = calibrate([(50, 22), (110, 22), (140, 85), (20, 85)])
    monkeypatch.setattr(analysis, "detect_court", lambda _: fit)
    monkeypatch.setattr(analysis, "load_model", lambda *_: (
        lambda _: torch.zeros((1, 1, 1, 1)), {"format": "test", "base_channels": 1},
    ))
    peaks = iter([BallPoint((50 + 2 * i, 55), .95) for i in range(6)])
    monkeypatch.setattr(analysis, "decode_candidates", lambda *_, **__: [next(peaks)])
    monkeypatch.setattr(analysis, "_detector", lambda *_: SimpleNamespace(
        backend="torchvision",
        detect=lambda _: [Detection((50, 30, 80, 70), .90)],
    ))
    weights = tmp_path / "weights.pt"
    weights.touch()
    result = analysis.analyze(analysis.AnalysisConfig(
        Path("video.mp4"), tmp_path, weights=weights, device="cpu", ball_backend="torch", sequential=True,
    ))
    assert result.court_visibility.verdict == "not_visible"
    assert result.court_visibility.calibrated_fraction == 0
    assert any(frame.position_px for frame in result.ball)
    assert result.players[0].players[0].foot_m is None
    assert result.bounces is result.rallies is result.score is result.player_stats is result.shots is None
    assert result.unavailable["placement"].reason == "not_visible"
