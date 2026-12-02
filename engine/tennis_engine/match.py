"""Build E2 measurements from the E1 event and tracking outputs."""

from collections import Counter
from bisect import bisect_left, bisect_right
from pathlib import Path

import torch

from .ball import BallPoint
from .bounce_shadow import exclude_airborne_net_passes
from .court import LENGTH_M
from .court_track import CourtTrack
from .measurements import measure_bounce, service_box
from .pose import classify_shot, poses_at_shots, serve_hand
from .profiling import NO_TIMINGS, StageTimings
from .rally import segment_rallies
from .schema import Bounce, CourtKind, Hand, PlayerFrame, Rally, Shot
from .shot_flight import fit_shots, recover_bounces
from .uncertainty import BallSigmaCalibration


def measure_match(
    video: Path, points: list[BallPoint | None], shots: list[Shot] | None, bounces: list[Bounce],
    players: list[PlayerFrame] | None, court: CourtTrack, *, fps: float | None, image_size: tuple[int, int],
    device: torch.device, camera_cuts: list[int], court_kind: CourtKind, line_k: float, line_floor_m: float,
    gap_s: float, ball_model: str | None, court_model: str | None, default_hand: Hand, player_hands: dict[int, Hand],
    ball_sigma_calibration: BallSigmaCalibration | None = None, timings: StageTimings = NO_TIMINGS,
    reference: bool = False, flight_points: list[BallPoint | None] | None = None,
    flight_peaks: list[list[BallPoint] | None] | None = None,
) -> tuple[list[Shot] | None, list[Bounce], list[Rally], str | None]:
    player_frames = {frame.frame: [player for player in frame.players if player.foot_m is not None]
                     for frame in players or ()}
    with timings.measure("trajectory_3d", len(shots or ())):
        observations = flight_points if flight_points is not None else points
        bounces = exclude_airborne_net_passes(
            video, bounces, points, court, fps=fps, image_size=image_size,
            hit_frames=[shot.frame for shot in shots or ()], camera_cuts=camera_cuts,
        )
        bounces = recover_bounces(
            observations, shots or (), bounces, court, fps=fps, image_size=image_size, camera_cuts=camera_cuts,
            kind=court_kind, sigma_calibration=ball_sigma_calibration,
        )
        if shots:
            shots, bounces = fit_shots(
                observations, shots, bounces, player_frames, court,
                fps=fps, image_size=image_size, camera_cuts=camera_cuts, kind=court_kind,
                gap_s=gap_s, sigma_calibration=ball_sigma_calibration, candidate_peaks=flight_peaks,
            )
    hits = {shot.frame: shot for shot in shots or ()}
    landings = {bounce.frame: bounce for bounce in bounces}
    events = sorted(hits.keys() | landings.keys())

    def players_at(frame: int):
        return player_frames.get(frame, ())

    contacts = {}
    for shot in shots or ():
        player = next((p for p in players_at(shot.frame) if p.rally_player_id == shot.player_id), None)
        if player is not None:
            contacts[shot.frame] = player
    with timings.measure("pose"):
        args = (video, shots or (), contacts, device)
        poses, pose_reason = (
            poses_at_shots(*args, timings=timings, reference=reference)
            if timings.enabled or reference else poses_at_shots(*args)
        )
    stroke_inputs: dict[int, tuple[bool, bool]] = {}

    def classify(shot: Shot, first: bool, bounced: bool) -> Shot:
        classification = classify_shot(
            shot, poses.get(shot.frame), contacts.get(shot.frame), first=first, bounced=bounced,
            hand=player_hands.get(shot.player_id, default_hand),
            hand_source="configured_player" if shot.player_id in player_hands else "configured_default",
            pose_reason=pose_reason,
        )
        enriched = shot.model_copy(update={"classification": classification})
        hits[shot.frame] = enriched
        stroke_inputs[shot.frame] = (first, bounced)
        return enriched

    def land(bounce: Bounce, shot: Shot | None, first_bounce: bool) -> Bounce:
        box = None
        context = "unknown"
        context_reason = "preceding_hit_unavailable"
        if shot is not None:
            kick = shot.classification.type
            player = contacts.get(shot.frame)
            if kick == "serve" and first_bounce:
                box = service_box(player.foot_m if player is not None else None)
                context = "serve" if box is not None else "unknown"
                context_reason = None if box is not None else "server_side_unresolved"
            elif (kick != "unknown" or (player is not None and 0 < player.foot_m[1] < LENGTH_M)
                  or not stroke_inputs[shot.frame][0]):
                context = "rally"
                context_reason = None
            else:
                context_reason = "serve_status_unresolved"
        event_index = bisect_left(events, bounce.frame)
        scene_index = bisect_right(camera_cuts, bounce.frame)
        start = max(camera_cuts[scene_index - 1] if scene_index else 0,
                    events[event_index - 1] + 1 if event_index else 0)
        stop = min(camera_cuts[scene_index] if scene_index < len(camera_cuts) else len(points),
                   events[event_index + 1] if event_index + 1 < len(events) else len(points))
        enriched = measure_bounce(
            bounce, points[bounce.frame], court, court_kind, k=line_k, floor_m=line_floor_m,
            context=context, box=box, context_reason=context_reason, ball_model=ball_model,
            court_model=court_model, pixel_scale=image_size[0] / 1280, image_size=image_size,
            trajectory=points, fps=fps, trajectory_start=start, trajectory_stop=stop,
            ball_sigma_calibration=ball_sigma_calibration, require_plausibility=True,
        )
        landings[bounce.frame] = enriched
        return enriched

    rallies = segment_rallies(
        points, shots, bounces, fps=fps, gap_s=gap_s, camera_cuts=camera_cuts,
        classify=classify, measure=land, players_at=players_at, court=court,
    )
    hand_votes: dict[int, Counter[Hand]] = {}
    for hit in hits.values():
        if hit.classification.type == "serve" and hit.player_id is not None:
            hand = serve_hand(poses[hit.frame], hit.position_px)
            if hand is not None:
                hand_votes.setdefault(hit.player_id, Counter())[hand] += 1
    observed_hands = {player: votes.most_common(1)[0][0] for player, votes in hand_votes.items()
                      if votes["left"] != votes["right"]}
    for frame, hit in hits.items():
        if hit.player_id in observed_hands and hit.player_id not in player_hands:
            first, bounced = stroke_inputs[frame]
            hits[frame] = hit.model_copy(update={"classification": classify_shot(
                hit, poses.get(frame), contacts.get(frame), first=first, bounced=bounced,
                hand=observed_hands[hit.player_id], hand_source="observed_serve", pose_reason=pose_reason,
            )})

    return (list(hits.values()) if shots is not None else None, list(landings.values()), rallies, pose_reason)
