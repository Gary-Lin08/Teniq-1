"""Segment observed play, adjudicate terminal events and retain serve attempts."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite

from .ball import BallPoint
from .court import LENGTH_M, NET_Y_M
from .court_track import CourtTrack
from .measurements import service_box
from .schema import Bounce, EndReason, Evidence, PlayerObservation, Rally, Shot


@dataclass
class Segment:
    start: int
    last_seen: int
    shots: list[Shot] = field(default_factory=list)
    bounces: list[Bounce] = field(default_factory=list)
    after_hit: list[Bounce] = field(default_factory=list)
    participants: set[int] = field(default_factory=set)
    server: int | None = None
    serve_confidence: float | None = None

    @property
    def last_shot(self) -> Shot | None:
        return self.shots[-1] if self.shots else None


Shoot = Callable[[Shot, bool, bool], Shot]
Land = Callable[[Bounce, Shot | None, bool], Bounce]
PlayersAt = Callable[[int], Sequence[PlayerObservation]]


def _net_candidate(
    segment: Segment, end: int, points: Sequence[BallPoint | None], court: CourtTrack | None,
    player: PlayerObservation | None, fps: float | None,
) -> bool:
    if court is None or player is None or segment.last_shot is None or fps is None:
        return False
    hit = segment.last_shot.frame
    side = 1 if player.foot_m[1] > NET_Y_M else -1
    depths = []
    for frame in range(hit + 1, min(end + 1, hit + round(1.25 * fps) + 1)):
        point = points[frame]
        if point is None or point.interpolated:
            continue
        calibration = court.calibration_at(frame)
        world = calibration.project(point.xy) if calibration is not None else None
        if world is not None:
            depths.append(side * (world[1] - NET_Y_M))
    if len(depths) < 5:
        return False
    closest = depths.index(min(depths))
    return (1 <= closest <= len(depths) - 3 and 0 <= depths[closest] <= .65
            and depths[0] - depths[closest] >= 1.2 and depths[-1] - depths[closest] >= .8)


def _winner(
    reason: EndReason, shot: Shot | None, end_bounce: Bounce | None, players: Sequence[PlayerObservation],
) -> tuple[int | None, int | None, float | None]:
    hitter = next((player for player in players if shot and player.rally_player_id == shot.player_id), None)
    if hitter is None:
        return None, None, None
    side = hitter.foot_m[1] > NET_Y_M
    opponents = [player for player in players if (player.foot_m[1] > NET_Y_M) != side]
    opponent = opponents[0] if len(opponents) == 1 else None
    signals = [hitter.confidence, shot.confidence]
    if opponent is not None:
        signals.append(opponent.confidence)
    if end_bounce is not None:
        signals.append(end_bounce.confidence)
    confidence = min(item for item in signals if item is not None)
    if reason in ("out_bounce", "net"):
        return opponent.rally_player_id if opponent is not None else None, hitter.rally_player_id, confidence
    if (reason == "second_bounce" and end_bounce is not None and end_bounce.court_position_m is not None
            and (end_bounce.court_position_m[1] > NET_Y_M) != side):
        return hitter.rally_player_id, opponent.rally_player_id if opponent is not None else None, confidence
    return None, None, None


def segment_rallies(
    points: Sequence[BallPoint | None], shots: Sequence[Shot] | None,
    bounces: Sequence[Bounce], *, fps: float | None, gap_s: float = .40,
    camera_cuts: Sequence[int] = (), classify: Shoot | None = None, measure: Land | None = None,
    players_at: PlayersAt | None = None, court: CourtTrack | None = None,
) -> list[Rally]:
    """Walk events and observed gaps in frame order. Callbacks may enrich each event."""
    if not isfinite(gap_s) or gap_s <= 0:
        raise ValueError("Rally gap must be finite and positive")
    max_gap = max(1, round(gap_s * fps)) if fps is not None else None
    hit_frames = {shot.frame: shot for shot in shots or ()}
    bounce_frames = {bounce.frame: bounce for bounce in bounces}
    cuts = set(camera_cuts)
    rallies: list[Rally] = []
    active: Segment | None = None
    previous_box = None
    if players_at is None:
        def players_at(_frame: int) -> Sequence[PlayerObservation]:
            return ()

    def finish(end: int, reason: EndReason) -> None:
        nonlocal active, previous_box
        segment, active = active, None
        if segment is None or not (segment.shots or segment.bounces):
            return
        shot = segment.last_shot
        players = players_at(shot.frame) if shot is not None else ()
        hitter = next((p for p in players if shot is not None and p.rally_player_id == shot.player_id), None)
        next_bounce = segment.after_hit[0] if segment.after_hit else None
        if reason in ("tracking_gap", "video_end", "out_bounce"):
            same_half = (hitter is not None and next_bounce is not None and next_bounce.court_position_m is not None
                         and (hitter.foot_m[1] > NET_Y_M) == (next_bounce.court_position_m[1] > NET_Y_M))
            if (next_bounce is None or same_half) and _net_candidate(
                segment, next_bounce.frame if next_bounce is not None else end, points, court, hitter, fps,
            ):
                reason = "net"
        last_bounce = segment.after_hit[-1] if segment.after_hit else None
        first_bounce = segment.bounces[0] if segment.bounces else None
        # A toss before the serve is not a service-box measurement.
        service_bounce = next((b for b in segment.bounces if b.measurement and b.measurement.context == "serve"), None)
        server_shot = next((s for s in segment.shots if s.classification and s.classification.type == "serve"), None)
        serve_frames = [server_shot.frame] if server_shot is not None else []
        serve_results = []
        server = None
        if server_shot is not None:
            server = next((p for p in players_at(server_shot.frame) if p.rally_player_id == segment.server), None)
        box = service_box(server.foot_m) if server is not None else None
        loser = winner = win_confidence = None
        if server_shot is not None:
            if service_bounce is not None and service_bounce.line_call in ("in", "out"):
                serve_results = ["in" if service_bounce.line_call == "in" else "fault"]
            elif reason == "net" and shot == server_shot:
                serve_results = ["fault"]
            else:
                serve_results = ["unknown"]
            if serve_results == ["fault"] and shot == server_shot:
                reason = "serve_fault"
        possible_unclassified_serve = (shot is not None and shot == segment.shots[0] and shot.classification is not None
                                       and shot.classification.serve_status_unresolved
                                       and (hitter is None or not 0 < hitter.foot_m[1] < LENGTH_M))
        serve_out_unresolved = (reason == "out_bounce" and server_shot is not None and shot == server_shot
                                and (service_bounce is None or last_bounce is not service_bounce))
        if reason != "serve_fault" and not (possible_unclassified_serve or serve_out_unresolved):
            winner, loser, win_confidence = _winner(
                reason, shot, first_bounce if last_bounce is None else last_bounce, players,
            )

        start = segment.start
        play_intervals = [(start, end)]
        all_shots = [s.frame for s in segment.shots] if shots is not None else None
        all_bounces = [b.frame for b in segment.bounces]
        if (rallies and rallies[-1].end_reason == "serve_fault" and len(rallies[-1].serve_frames) == 1
                and segment.server is not None and segment.server == rallies[-1].model_server_player_id
                and box is not None and box == previous_box and fps is not None
                and 0 < start - rallies[-1].end_frame <= 90 * fps
                and not any(rallies[-1].end_frame < cut <= start for cut in cuts)):
            prior = rallies.pop()
            start = prior.start_frame
            all_shots = (prior.shot_frames or []) + all_shots if all_shots is not None else None
            all_bounces = prior.bounce_frames + all_bounces
            serve_frames = prior.serve_frames + serve_frames
            serve_results = prior.serve_results + serve_results
            play_intervals = prior.play_intervals + play_intervals
            segment.participants.update(prior.participant_ids)
            if reason == "serve_fault":
                reason = "double_fault"
                winner, loser, win_confidence = _winner("out_bounce", shot, last_bounce, players)
        previous_box = box
        method = "event_sequence"
        # Detection scores support the observed events. They do not calibrate the outcome rule.
        support = [points[end].confidence if points[end] is not None else None]
        if reason in ("out_bounce", "second_bounce", "serve_fault", "double_fault") and last_bounce is not None:
            support.append(last_bounce.confidence)
        end_evidence = Evidence(method=method, model="rally_rules",
                                confidence=min((v for v in support if v is not None), default=None))
        win_evidence = Evidence(method="terminal_event_rule", model="rally_rules",
                                confidence=win_confidence if winner is not None else None,
                                reason=None if winner is not None else "rally_winner_unresolved")
        server_evidence = Evidence(method="serve_classification", model="pose_geometry_rules",
                                   confidence=segment.serve_confidence,
                                   reason=None if segment.server is not None else "server_unresolved")
        rallies.append(Rally(
            rally_id=len(rallies) + 1, start_frame=start, end_frame=end,
            duration_s=(end - start + 1) / fps if fps is not None else None,
            shot_frames=all_shots, bounce_frames=all_bounces, end_reason=reason,
            end_evidence=end_evidence, winner_evidence=win_evidence, model_winner_evidence=win_evidence,
            winner_player_id=winner, model_winner_player_id=winner, model_loser_player_id=loser,
            server_player_id=segment.server, model_server_player_id=segment.server,
            server_evidence=server_evidence, model_server_evidence=server_evidence,
            serve_frames=serve_frames, serve_results=serve_results, participant_ids=sorted(segment.participants),
            terminal_shot_frame=shot.frame if shot is not None else None,
            play_intervals=play_intervals,
        ))

    last_observation: int | None = None
    for frame, point in enumerate(points):
        if frame in cuts:
            if active is not None:
                finish(active.last_seen, "camera_cut")
            last_observation = None
        hit, bounce = hit_frames.get(frame), bounce_frames.get(frame)
        observed = point is not None and not point.interpolated
        if active is not None and max_gap is not None and last_observation is not None:
            if frame - last_observation - int(observed) > max_gap:
                finish(active.last_seen, "tracking_gap")
        if active is None and not (observed or hit is not None or bounce is not None):
            continue
        if active is None:
            active = Segment(frame, frame)
            last_observation = None
        if observed:
            last_observation = frame
            active.last_seen = frame
        if hit is not None:
            if active.last_shot is not None and fps is not None and frame - active.last_shot.frame > 2 * fps and classify:
                restart = classify(hit, True, False)
                if restart.classification and restart.classification.type == "serve":
                    end = max(active.last_shot.frame, active.bounces[-1].frame if active.bounces else 0)
                    finish(end, "next_serve")
                    active = Segment(frame, frame)
            if classify is not None:
                hit = classify(hit, not active.shots, bool(active.after_hit))
            if hit.classification is not None and hit.classification.type == "serve":
                active.server = hit.player_id
                active.serve_confidence = hit.classification.evidence.confidence
            active.shots.append(hit)
            active.after_hit.clear()
            active.last_seen = frame
            active.participants.update(player.rally_player_id for player in players_at(frame))
            if hit.player_id is not None:
                active.participants.add(hit.player_id)
        if bounce is None:
            continue
        if measure is not None:
            bounce = measure(bounce, active.last_shot, not active.after_hit)
        prior = active.after_hit[-1] if active.after_hit else None
        active.bounces.append(bounce)
        active.after_hit.append(bounce)
        active.last_seen = frame
        second = (shots is not None and prior is not None and prior.line_call == "in"
                  and (prior.measurement is None or prior.measurement.context != "unknown")
                  and prior.court_position_m is not None and bounce.court_position_m is not None
                  and ((prior.court_position_m[1] < NET_Y_M) == (bounce.court_position_m[1] < NET_Y_M)))
        # The second bounce can terminate play outside a line after the first bounce was in.
        if second:
            finish(frame, "second_bounce")
        elif bounce.line_call == "out":
            finish(frame, "out_bounce")
    if active is not None:
        finish(active.last_seen, "video_end")
    return rallies
