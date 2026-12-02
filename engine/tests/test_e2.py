import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tennis_engine.ball import BallPoint
from tennis_engine.benchmark_report import generate_report, source_hash
from tennis_engine.court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration, calibrate, sidelines
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.highlights import export_highlights
from tennis_engine.measurements import camera_center, estimate_speed, homography_jacobian, measure_bounce, service_box
from tennis_engine.pose import Pose, classify_shot, poses_at_shots, serve_hand
from tennis_engine.rally import segment_rallies
from tennis_engine.schema import (
    Analysis, Bounce, Evidence, PlayerFrame, PlayerObservation, Rally, RallyOverride,
    Shot, ShotClassification, VideoInfo,
)
from tennis_engine.shot_benchmark import Label, Labels, benchmark_shots
from tennis_engine.stats import recompute_match


def court(matrix=None, rms=2.0):
    matrix = np.diag([.01, .01, 1.]) if matrix is None else matrix
    fit = Calibration(((0, 0), (100, 0), (100, 100), (0, 100)), matrix, np.linalg.inv(matrix), "manual", "doubles")
    return CourtTrack([CourtSegment(0, 120, (CourtKeyframe(0, fit),), rms)])


def hit(frame=8, player=1, xy=(85, 51), kind=None):
    return Shot(frame=frame, time_s=frame / 30, player_id=player, position_px=xy, reversal_deg=None, confidence=.88,
                classification=ShotClassification(type=kind, evidence=Evidence(method="fixture")) if kind else None)


def land(frame=38, xy=(200, 500), ground=None, call=None):
    return Bounce(frame=frame, time_s=frame / 30, position_px=xy, court_position_m=ground, line_call=call, confidence=.8)


def player(track=1, foot=(3, 2), confidence=.9):
    return PlayerObservation(track_id=track, box_px=(30, 10, 90, 95), foot_m=foot, confidence=confidence)


def report(**updates):
    return Analysis(video=VideoInfo(filename="fixture.mp4", width_px=1280, height_px=720, frames=121, fps=30,
                                   duration_s=121 / 30),
                    court=None, court_kind="singles", line_uncertainty_m=0, ball_model=None, player_detector=None,
                    ball=None, players=None, shots=None, bounces=None, rallies=None, rally_stats=None,
                    player_stats=None).model_copy(update=updates)


def test_line_uncertainty_uses_distance_normal_and_rms():
    left, _ = sidelines("singles")
    event = land(xy=((left + .02) * 100, 600))
    measured = measure_bounce(event, BallPoint(event.position_px, .75), court(), "singles")
    assert measured.court_position_m == pytest.approx((left + .02, 6))
    assert measured.measurement.signed_distance_m == pytest.approx(.02)
    assert measured.measurement.ball_sigma_px == pytest.approx(2.5)
    assert measured.measurement.sigma_m == pytest.approx(.01 * np.hypot(2.5, np.sqrt(2)))
    assert measured.line_call == "uncertain"
    assert measure_bounce(event, BallPoint(event.position_px, .75), court(), "doubles").line_call == "in"
    assert measure_bounce(event, BallPoint(event.position_px, .75), court(), "singles", k=.5).line_call == "in"
    no_quality = measure_bounce(event, BallPoint(event.position_px, .75), court(rms=None), "singles")
    assert no_quality.line_call is None
    assert no_quality.measurement.evidence.reason == "court_reprojection_error_unavailable"
    interpolated = measure_bounce(event, BallPoint(event.position_px, None, True), court(), "singles")
    assert interpolated.line_call is None and interpolated.measurement.evidence.reason == "bounce_observation_interpolated"


def test_line_call_withholds_stretched_and_wide_intervals():
    left, _ = sidelines("singles")
    event = land(xy=((left + .02) * 100, 600))
    wide = measure_bounce(event, BallPoint(event.position_px, .75), court(rms=90), "singles")
    assert wide.line_call is None and wide.measurement.sigma_m > .5 / 1.96
    assert wide.measurement.evidence.reason == "line_interval_too_wide"
    measured = measure_bounce(event, BallPoint(event.position_px, .75, quality=.39), court(), "singles")
    assert measured.line_call is None and measured.measurement.sigma_m is None
    assert measured.measurement.evidence.reason == "trajectory_quality_insufficient"

    shallow = calibrate([(490, 200), (790, 200), (1190, 225), (90, 225)])
    track = CourtTrack([CourtSegment(0, 120, (CourtKeyframe(0, shallow),), 1.)])
    xy = shallow.unproject((5., .1))
    stretched = measure_bounce(land(xy=xy), BallPoint(xy, .9), track, "singles", image_size=(1280, 720))
    assert stretched.line_call is None
    assert stretched.measurement.evidence.reason == "court_projection_stretched"

    beyond = land(xy=((left + .35) * 100, 600))
    ambiguous = measure_bounce(beyond, BallPoint(beyond.position_px, .99), court(), "singles", floor_m=.45)
    assert ambiguous.line_call is None
    assert ambiguous.measurement.evidence.reason == "line_interval_crosses_boundary"


def test_perspective_jacobian_matches_finite_difference():
    matrix = np.array([[.031, -.007, -3.], [.006, .022, -5.], [.0007, .0011, .8]])
    track = court(matrix)
    fit = track.calibration_at(0)
    pixel = np.array([602., 318.])
    jacobian = homography_jacobian(matrix, pixel, fit.project(pixel))
    for index, direction in enumerate(np.eye(2)):
        a, b = (np.asarray(fit.project(pixel + factor * direction)) for factor in (-.001, .001))
        assert jacobian[:, index] == pytest.approx((b - a) / .002)


@pytest.mark.parametrize("foot,good,bad", [
    ((3, -1), (800, 1400), (300, 1400)),
    ((8, LENGTH_M + 1), (300, 800), (800, 800)),
])
def test_service_box_uses_diagonal_singles_lines(foot, good, bad):
    box = service_box(foot)
    for xy, expected in ((good, "in"), (bad, "out")):
        bounce = measure_bounce(land(xy=xy), BallPoint(xy, .9), court(), "doubles", context="serve", box=box)
        assert bounce.line_call == expected and bounce.measurement.context == "serve"
    assert service_box((DOUBLES_WIDTH_M / 2, -1)) is None


def test_speed_foot_fallback_and_missing_evidence():
    first, bounce = hit(), land(ground=(2, 15))
    measured = estimate_speed(first, bounce, court(), 30, foot_m=(2, 0))
    assert measured.speed_kmh == pytest.approx(54)
    assert measured.speed.range_kmh[0] < 54 < measured.speed.range_kmh[1]
    assert measured.speed.kind == "average_horizontal"
    assert measured.speed.uncertainty_reason == "camera_height_model_unavailable"
    assert estimate_speed(first, None, court(), 30).speed.evidence.reason == "bounce_missing"
    assert estimate_speed(first, bounce, court(), None).speed.evidence.reason == "fps_unknown"
    assert estimate_speed(first, bounce, CourtTrack(), 30).speed.evidence.reason == "court_not_calibrated"


def test_known_pin_hole_trajectory_in_height_and_time_bounds():
    camera = np.array([5., 30., -10.])
    z = np.array([0., -2., 1.]) / np.sqrt(5)
    x = np.array([1., 0., 0.])
    rotation = np.stack([x, np.cross(z, x), z])
    intrinsics = np.array([[850., 0., 640.], [0., 850., 360.], [0., 0., 1.]])
    projection = intrinsics @ np.column_stack([rotation, -rotation @ camera])
    track = court(np.linalg.inv(projection[:, [0, 1, 3]]))
    fit = track.calibration_at(8)
    assert camera_center(fit, (1280, 720)) == pytest.approx([5, 30, 10])
    pixel = projection @ np.array([4., 21., -2.3, 1.])
    shot = hit(xy=tuple(pixel[:2] / pixel[2]))
    speed = estimate_speed(shot, land(ground=(6, 4)), track, 30, image_size=(1280, 720))
    truth = np.hypot(2, 17) * 3.6
    assert speed.speed.range_kmh[0] <= truth <= speed.speed.range_kmh[1]
    assert speed.speed.contact_height_band_m == (.3, 2.8)
    assert speed.speed.evidence.method == "height_band_ray"


POSE = Pose((60, 28), ((45, 49), (75, 49)), ((49, 70), (71, 70)), ((43, 60), (66, 20)), .95)


@pytest.mark.parametrize("ball, foot, first, bounced, hand, kind", [
    ((65, 19), (3, -1), True, False, "right", "serve"),
    ((65, 19), (3, 7), False, False, "right", "overhead"),
    ((86, 52), (3, 8), False, False, "right", "volley"),
    ((86, 52), (3, 8), False, True, "right", "forehand"),
    ((86, 52), (3, 8), False, True, "left", "backhand"),
    ((38, 52), (3, 2), False, True, "right", "backhand"),
    ((60, 55), (3, 2), False, True, "right", "unknown"),
])
def test_shot_pose_rules(ball, foot, first, bounced, hand, kind):
    shot = hit(xy=ball)
    value = classify_shot(shot, POSE, player(foot=foot), first=first, bounced=bounced, hand=hand)
    assert value.type == kind
    assert (value.evidence.confidence == min(shot.confidence, POSE.confidence)) == (kind != "unknown")
    assert serve_hand(POSE, (65, 19)) == "right"


def test_pose_weights_absent_is_offline_and_returns_reason(tmp_path, monkeypatch):
    from tennis_engine.pose import PoseDetector

    monkeypatch.setattr(PoseDetector, "weights_path", staticmethod(lambda: tmp_path / "missing.pth"))
    poses, reason = poses_at_shots(Path("no-video"), {8: {8: player().box_px}}, torch.device("cpu"))
    assert poses == {} and reason == "pose weights unavailable"
    value = classify_shot(hit(), None, player(), first=True, bounced=False, pose_reason=reason)
    assert value.type == "unknown" and value.evidence.reason == reason


def test_terminal_rally_rules_and_cuts():
    points = [BallPoint((100, 100), .9)] * 60
    players = [player(), player(2, (6, 20))]
    bounces = [land(10, ground=(4, 19), call="in"), land(16, ground=(4, 25), call="out"),
               land(33, ground=(4, 25), call="out")]
    rallies = segment_rallies(points, [hit(4), hit(28), hit(45)], bounces, fps=30, camera_cuts=[48],
                              players_at=lambda _: players)
    assert [(r.end_reason, r.winner_player_id, r.model_loser_player_id) for r in rallies] == [
        ("second_bounce", 1, 2), ("out_bounce", 2, 1), ("camera_cut", None, None),
    ]
    assert rallies[0].winner_evidence.confidence == pytest.approx(.8)
    assert rallies[1].participant_ids == [1, 2]


def test_net_with_reversal_near_net():
    points = [None] * 38
    for frame, depth in enumerate((5, 7, 9.5, 11.7, 11.3, 10., 8.), 3):
        points[frame] = BallPoint((500, 100 * depth), .85)
    rallies = segment_rallies(points, [hit(3)], [], fps=30, court=court(),
                              players_at=lambda _: [player(), player(2, (7, 20))])
    assert rallies[0].end_reason == "net" and rallies[0].winner_player_id == 2


@pytest.mark.parametrize("second_call,reason,winner", [("in", "tracking_gap", None), ("out", "double_fault", 2)])
def test_serve_fault_attempts_share_one_point(second_call, reason, winner):
    points = [None] * 80
    for frame in [*range(3, 12), *range(47, 57)]:
        points[frame] = BallPoint((700, 1400), .85)
    players = [player(foot=(3, -1)), player(2, (7, 20))]

    def measure(bounce, _shot, _first):
        xy = (800, 1400) if bounce.frame == 55 and second_call == "in" else (300, 1400)
        return measure_bounce(bounce.model_copy(update={"position_px": xy}), BallPoint(xy, .9), court(), "singles",
                              context="serve", box=service_box(players[0].foot_m))

    rallies = segment_rallies(points, [hit(3, kind="serve"), hit(47, kind="serve")], [land(10), land(55)],
                              fps=30, measure=measure, players_at=lambda _: players)
    assert len(rallies) == 1
    rally = rallies[0]
    assert rally.serve_results == ["fault", "fault" if second_call == "out" else "in"]
    assert (rally.end_reason, rally.winner_player_id) == (reason, winner)
    assert rally.play_intervals == [(3, 10), (47, rally.end_frame)]


def test_stats_exclude_null_speeds_and_replay_override():
    first = estimate_speed(hit(8, kind="forehand"), land(38, ground=(2, 15)), court(), 30, foot_m=(2, 0))
    second = hit(55, kind="serve")
    bounce = land(38, ground=(2, 15), call="in")
    rally = Rally(rally_id=1, start_frame=8, end_frame=65, shot_frames=[8, 55], bounce_frames=[38],
                  duration_s=2, end_reason="second_bounce", model_winner_player_id=1, model_loser_player_id=2,
                  model_server_player_id=1, participant_ids=[1, 2], serve_frames=[55], serve_results=["in"],
                  model_winner_evidence=Evidence(method="rules", confidence=.8))
    original = report(shots=[first, second], bounces=[bounce], rallies=[rally],
                      players=[PlayerFrame(frame=8, players=[player(), player(2)])], placement_bins=(4, 5))
    stable = recompute_match(original)
    assert stable.score.timeline[0].after.point_labels == ("15", "0")
    stats = stable.player_stats[0].match
    assert stats.shots_by_type.n == 2
    assert stats.first_serve_in_pct.value == 100 and stats.first_serve_in_pct.n == 1
    assert stats.average_speed_kmh.n == 1 and stats.average_speed_kmh.value == first.speed_kmh
    assert stats.max_speed_kmh.range == first.speed.range_kmh
    assert stats.forced_errors.n == 0 and stats.forced_errors.value is None
    assert stats.groundstroke_placement.n == 1 and sum(map(sum, stats.groundstroke_placement.counts)) == 1
    assert stats.serve_placement.counts is None
    corrected = recompute_match(original.model_copy(update={"rally_overrides": {1: RallyOverride(winner_player_id=2)}}))
    assert corrected.score.timeline[0].after.point_labels == ("0", "15")
    assert corrected.rallies[0].model_winner_player_id == 1 and corrected.rallies[0].winner_evidence.method == "user"
    assert corrected.player_stats[0].match.winners.value is None


def test_highlight_arguments_are_local_lists_and_clamp_padding(tmp_path, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert isinstance(args, list) and kwargs == {"capture_output": True, "text": True, "check": True}
        Path(args[-1]).write_bytes(b"mock mp4")
        if "concat" in args:
            assert "-safe" in args and Path(args[args.index("-i") + 1]).read_text().startswith("file rally-")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tennis_engine.highlights.subprocess.run", run)
    monkeypatch.setattr("tennis_engine.highlights.shutil.which", lambda _: "/local/ffmpeg")
    source = tmp_path / "test ; video.mp4"
    source.touch()
    rally = Rally(rally_id=3, start_frame=1, end_frame=120, duration_s=4, shot_frames=[8], bounce_frames=[],
                  end_reason="video_end")
    result = export_highlights(report(rallies=[rally]), source, tmp_path / "products")
    assert result["clips"][0]["start_s"] == 0 and result["clips"][0]["end_s"] == pytest.approx(121 / 30)
    assert len(calls) == 3 and str(source) in calls[0]
    assert (tmp_path / "products" / "condensed.mp4").is_file()


def test_missing_ffmpeg_has_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr("tennis_engine.highlights.shutil.which", lambda _: None)
    monkeypatch.setattr("tennis_engine.highlights.FFMPEG_FALLBACK", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        export_highlights(report(), tmp_path / "source.mp4", tmp_path / "outputs")


def test_shot_benchmark_matrix_and_report(tmp_path):
    rallies = [Rally(rally_id=i, start_frame=f, end_frame=f, duration_s=None, shot_frames=[f], bounce_frames=[],
                    end_reason="video_end") for i, f in enumerate((8, 55), 1)]
    data = report(shots=[hit(8, kind="serve"), hit(55, kind="forehand")], rallies=rallies)
    labels = Labels(dataset="synthetic test fixture", split="test",
                    labels=[Label(frame=8, type="serve"), Label(frame=55, type="backhand")])
    result = benchmark_shots(labels, data, replicates=40)
    assert result["classes"]["serve"]["precision"] == 1
    assert result["classes"]["backhand"]["recall"] == 0
    assert result["classes"]["backhand"]["precision"] is None
    assert result["classes"]["serve"]["ci95"]["precision"]["interval"] == [1, 1]
    assert sum(map(sum, result["confusion_matrix"])) == 2
    (tmp_path / "shot-benchmark.json").write_text(json.dumps(result))
    path = tmp_path / "BENCHMARKS.md"
    generate_report(tmp_path, path)
    assert source_hash() in path.read_text() and "| serve / precision | 1 | 1; 1 |" in path.read_text()


def test_reads_v2_and_preserves_original_outputs():
    data = report(shots=[hit()], bounces=[land(38, ground=(2, 5), call="in")],
                  rallies=[Rally(rally_id=1, start_frame=8, end_frame=38, duration_s=1, shot_frames=[8],
                                 bounce_frames=[38], end_reason="video_end", winner_player_id=1)])
    old = data.model_dump(mode="json")
    old["schema_version"] = "tennis-engine.analysis.v2"
    migrated = Analysis.model_validate(old)
    assert migrated.schema_version == "tennis-engine.analysis.v3"
    assert migrated.bounces[0].line_call == "in"
    assert migrated.rallies[0].model_winner_player_id == 1
    assert migrated.shots[0].speed is None


def test_match_flow_applies_service_box_only_to_first_landing(monkeypatch):
    from tennis_engine.match import measure_match

    monkeypatch.setattr("tennis_engine.match.poses_at_shots", lambda *_: ({4: {0: POSE}}, None))
    points = [BallPoint((500, 800), .9)] * 31
    points[5:12] = [BallPoint((500 + 4 * i, 800 + 4 * i), .9) for i in range(7)]
    player_frames = [PlayerFrame(frame=4, players=[player(foot=(3, -1)), player(2, (6, 20))])]
    args = dict(fps=30, image_size=(1280, 720), device=torch.device("cpu"), camera_cuts=[], court_kind="singles",
                line_k=1.96, line_floor_m=0, gap_s=.4, ball_model="fixture", court_model=None,
                default_hand="right", player_hands={})
    shots, bounces, rallies, reason = measure_match(
        Path("fixture.mp4"), points, [hit(4, xy=(65, 19))],
        [land(15, xy=(800, 1400)), land(23, xy=(980, 1600))], player_frames, court(), **args,
    )
    assert reason is None and shots[0].classification.handedness_source == "observed_serve"
    assert shots[0].speed.bounce_frame == 15
    assert [bounce.measurement.context for bounce in bounces] == ["serve", "rally"]
    assert rallies[0].end_reason == "second_bounce" and rallies[0].winner_player_id == 1

    player_frames[0].players[0] = player(foot=(DOUBLES_WIDTH_M / 2, -1))
    _, bounces, rallies, _ = measure_match(
        Path("fixture.mp4"), points, [hit(4, xy=(65, 19))],
        [land(15, xy=(800, 1400)), land(23, xy=(980, 1600))], player_frames, court(), **args,
    )
    assert bounces[0].measurement.context == "unknown"
    assert bounces[0].measurement.context_reason == "server_side_unresolved"
    assert rallies[0].winner_player_id is None


def test_groundstroke_side_abstention_preserves_rally_line_context(monkeypatch):
    from tennis_engine.match import measure_contacts

    monkeypatch.setattr("tennis_engine.match.poses_at_shots", lambda *_: ({4: {0: POSE}}, None))
    points = [BallPoint((500 + 4 * i, 800 + 4 * i), .9) for i in range(31)]
    player_frames = [PlayerFrame(frame=4, players=[player(foot=(3, -1))])]
    shots, bounces, _, _ = measure_contacts(
        Path("fixture.mp4"), points, [hit(4, xy=(60, 55))], [land(15)], player_frames, court(),
        fps=30, image_size=(1280, 720), device=torch.device("cpu"), camera_cuts=[], court_kind="singles",
        line_k=1.96, line_floor_m=0, gap_s=.4, ball_model="fixture", court_model=None,
        default_hand="right", player_hands={},
    )
    assert shots[0].classification.type == "unknown"
    assert shots[0].classification.evidence.reason == "contact_side_ambiguous"
    assert bounces[0].measurement.context == "rally"


def test_label_shots_writes_and_resumes(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from tennis_engine.shot_benchmark import label_shots, read_labels

    @contextmanager
    def frames(_):
        yield 30, iter([np.zeros((720, 1280, 3), dtype=np.uint8)] * 60)

    monkeypatch.setattr("tennis_engine.shot_benchmark.open_video", frames)
    answers = iter(["forehand", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    output = tmp_path / "labels.json"
    data = report(shots=[hit(8), hit(55)])
    first = label_shots(Path("fixture.mp4"), data, output, dataset="synthetic", split="test")
    assert first.labels == [Label(frame=8, type="forehand")]
    monkeypatch.setattr("builtins.input", lambda _: "backhand")
    second = label_shots(Path("fixture.mp4"), data, output)
    assert read_labels(output) == second
    assert second.dataset == "synthetic"
    assert second.labels == [Label(frame=8, type="forehand"), Label(frame=55, type="backhand")]
