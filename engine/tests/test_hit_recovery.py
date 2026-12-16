"""Guards on the opt-in second pass, using fixed measured turn candidates."""

import pytest

from tennis_engine.ball import BallPoint
from tennis_engine.cli import build_parser
from tennis_engine.hit_decoding import decode_strokes
from tennis_engine.players import Detection, Player
from tennis_engine.schema import Shot


def shot(i, confidence):
    return Shot(frame=i, position_px=(100., 100.), method="learned", confidence=confidence,
                player_id=None, time_s=i / 30, reversal_deg=None)


def decode(*, enabled=True, bounce=(), player=None, interpolated=False, weak=.18,
           strong=.75, speed=2., missing=False, fps=30):
    # Without the weak far-side return, alternation discards the second near hit.
    points = [BallPoint((100., 100.), 1., interpolated and i == 40) for i in range(111)]
    if missing:
        points[20:35] = [None] * 15
    roster = [[player] if player and i == 40 else [] for i in range(len(points))]
    return decode_strokes(
        [shot(10, .99), shot(70, strong), shot(100, .95)], points, roster,
        fps=fps, image_size=(1280, 720), calibration_at=lambda _: None,
        reversals={10: (1, 2.), 40: (2, speed), 70: (1, 2.), 100: (2, 2.)},
        recover_hits=enabled, recovery_proposals=[shot(41, weak)], bounce_frames=bounce,
    )


def test_recovery_is_opt_in_and_additive():
    args = ["analyze", "match.mp4", "-o", "out"]
    assert not build_parser().parse_args(args).recover_hits
    assert build_parser().parse_args([*args, "--recover-hits"]).recover_hits
    baseline = decode(enabled=False)
    assert [s.shot.frame for s in baseline] == [10, 100]
    recovered = decode()
    assert [s.shot.frame for s in recovered] == [10, 40, 70, 100]
    assert [recovered[0], recovered[-1]] == baseline
    assert [s.side for s in recovered] == [1, 2, 1, 2]
    assert recovered[1].shot.event_evidence.reason == "recovered_turn"
    assert recovered[2].shot.confidence <= .25
    assert decode(fps=None)[1].shot.time_s is None


@pytest.mark.parametrize("kwargs", [
    {"interpolated": True}, {"weak": .10}, {"speed": .4}, {"strong": .55},
    {"bounce": [38]}, {"bounce": [72]}, {"missing": True},
    {"player": Player(1, Detection((90., 60., 110., 120.), .9), (5., 22.))},
    {"player": Player(1, Detection((500., 60., 540., 120.), .9), (5., 1.))},
])
def test_unverified_pair_is_rejected(kwargs):
    assert decode(**kwargs) == decode(enabled=False, **kwargs)


def test_recovery_tracks_reachable_player():
    result = decode(player=Player(7, Detection((90., 60., 110., 120.), .9), (5., 1.)))
    assert result[1].shot.player_id == 7
    assert result[1].reach_method == "image_racket_reach"


def test_strong_near_turn_requires_space_for_missing_opponent():
    assert [s.shot.frame for s in decode(weak=.1, strong=.9)] == [10, 70, 100]
    # At 50 fps the 30 frame gap to the next hit is still legal, but a
    # same-side return at frame 70 now exactly meets the two-flight minimum.
    assert [s.shot.frame for s in decode(weak=.1, strong=.9, fps=50)] == [10, 70, 100]
    assert [s.shot.frame for s in decode(weak=.1, strong=.9, fps=51)] == [10, 100]
