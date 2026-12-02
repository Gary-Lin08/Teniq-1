import numpy as np
import pytest

from tennis_engine.ball import BallPoint, clean_trajectory, decode_heatmap, interpolate_gaps
from tennis_engine.bounce import detect_bounces
from tennis_engine.players import Detection, Player
from tennis_engine.rally import segment_rallies
from tennis_engine.schema import Bounce
from tennis_engine.shots import detect_shots


def test_decode_heatmap_prefers_peak_of_compact_component():
    heatmap = np.zeros((20, 30), dtype=np.float32)
    heatmap[4:7, 9:12] = .8
    heatmap[5, 10] = .95
    heatmap[12:15, 20:23] = .7
    heatmap[0, 0] = 1
    ball = decode_heatmap(heatmap, (60, 40))
    assert ball is not None
    assert ball.xy == pytest.approx((20, 10))
    assert ball.confidence == pytest.approx(.95)
    assert decode_heatmap(np.ones_like(heatmap), (60, 40)) is None


def test_interpolation_preserves_long_and_terminal_gaps():
    a = BallPoint((0, 0), .8)
    b = BallPoint((6, 3), .9)
    track = [None, a, None, None, b, None, None, None, a, None]
    result = interpolate_gaps(track, max_gap=2)
    assert result[2:4] == [BallPoint((2, 1), None, True), BallPoint((4, 2), None, True)]
    assert result[5:8] == [None] * 3
    assert result[0] is result[-1] is None
    assert result[1] is a and result[4] is b


def test_isolated_jump_is_replaced_with_flagged_gap():
    track = [BallPoint((2, 3), .8), BallPoint((550, 400), .9), BallPoint((12, 15), .8)]
    cleaned = clean_trajectory(track, frame_width=640, fps=30)
    assert cleaned[1] == BallPoint((7, 9), None, True)


def test_bounce_on_synthetic_image_space_parabola():
    points = [BallPoint((i * 4, 300 - (i - 8)**2), .9) for i in range(17)]
    events = detect_bounces(points, frame_height=720, fps=30)
    assert [event.frame for event in events] == [8]
    points[8] = None
    assert detect_bounces(points, frame_height=720, fps=30) == []


def test_shot_proximity_and_rally_gap():
    points = [BallPoint((200 - abs(i - 6) * 12, 80), .8) for i in range(13)]
    player = Player(3, Detection((185, 62, 215, 105), .8), (5, 5))
    shots = detect_shots(points, [[player]] * len(points), frame_width=640, fps=30)
    assert [(shot.frame, shot.player_id, shot.speed_kmh) for shot in shots] == [(6, 3, None)]
    bounces = [Bounce(frame=28, time_s=None, position_px=(200, 80), court_position_m=None, line_call=None)]
    points += [None] * 14 + [BallPoint((200, 80), .8)] * 5
    rallies = segment_rallies(points, shots, bounces, fps=30)
    assert [(rally.start_frame, rally.end_frame, rally.end_reason) for rally in rallies] == [
        (0, 12, "tracking_gap"), (27, 31, "video_end"),
    ]
    assert rallies[0].shot_frames == [6]
    assert rallies[1].bounce_frames == [28]


def test_decode_candidates_preserves_rank_area_and_pixel_centers():
    from tennis_engine.ball import decode_candidates

    heatmap = np.zeros((20, 30), dtype=np.float32)
    heatmap[4:7, 9:12] = .8
    heatmap[5, 10] = .95
    heatmap[12:15, 20:23] = .45
    heatmap[17:19, 2:4] = .6
    ranked = decode_candidates(heatmap, (60, 40), k=2)
    assert [p.confidence for p in ranked] == pytest.approx([.95, .6])
    assert [p.area_px for p in ranked] == [9, 4]
    assert ranked[0].xy == pytest.approx((21, 11))
    assert len(decode_candidates(heatmap, (60, 40), k=4)) == 3
    with pytest.raises(ValueError, match="positive"):
        decode_candidates(heatmap, (60, 40), k=0)


def test_linked_trajectory_recovers_parabola_and_marks_short_gaps():
    from tennis_engine.trajectory import clean_candidates

    truth = [(100 + 12 * t, 270 - 12 * t + t**2 / 2) for t in range(20)]
    peaks = [[BallPoint(xy, .85)] for xy in truth]
    peaks[4:6] = [[], []]
    peaks[10] = [BallPoint((920, 600), .99), BallPoint(truth[10], .69)]
    peaks[11] = [BallPoint((920, 600), .98)]
    peaks += [[], [], [], [], [BallPoint((875, 200), .99)]]
    result = clean_candidates(peaks, frame_width=1280, fps=30)
    for i, xy in enumerate(truth):
        assert result[i].xy == pytest.approx(xy)
        assert result[i].interpolated == (i in (4, 5, 11))
        assert 0 < result[i].quality <= 1
    assert result[4].quality < result[3].quality
    assert result[20:] == [None] * 5


def test_linker_respects_frame_scale_and_long_gaps():
    from tennis_engine.trajectory import clean_candidates

    segment = [[BallPoint((60 + 3 * i, 180 + i**2 / 16), .9)] for i in range(12)]
    peaks = segment + [[] for _ in range(5)] + segment
    result = clean_candidates(peaks, frame_width=640, fps=60)
    assert result[12:17] == [None] * 5
    assert all(p is not None and not p.interpolated for p in result[:12] + result[17:])


def test_resting_peak_is_identified_through_pan_and_second_peak_is_linked():
    from tennis_engine.court import calibrate
    from tennis_engine.trajectory import clean_candidates, resting_candidates

    views = [calibrate([(x + 5 * i, y) for x, y in ((400, 210), (800, 210), (1100, 640), (180, 640))])
             for i in range(9)]
    stationary = [BallPoint(view.unproject((5., 12.)), .99) for view in views]
    flying = [BallPoint((520 + 14 * i, 100 + i**2 / 2), .90) for i in range(len(views))]
    peaks = [[a, b] for a, b in zip(stationary, flying, strict=True)]
    resting = resting_candidates(peaks, frame_width=1280, calibration_at=views.__getitem__)
    assert resting == [[point] for point in stationary]
    track = clean_candidates(peaks, frame_width=1280, fps=30, resting=resting)
    assert [p.xy for p in track] == [p.xy for p in flying]
    assert not any(resting_candidates(peaks[:5], frame_width=1280, calibration_at=views.__getitem__))
    assert not any(resting_candidates(peaks, frame_width=1280, calibration_at=lambda _: None))
