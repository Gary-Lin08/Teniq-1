"""Build E2 measurements from the E1 event and tracking outputs."""

from collections import Counter
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from math import dist
from pathlib import Path

import torch

from .ball import BallPoint
from .bounce_shadow import exclude_airborne_net_passes
from .court import LENGTH_M, NET_Y_M
from .court_track import CourtTrack
from .measurements import measure_bounce, player_foot_uncertainty, service_box
from .players import PersonDetector, near_contact_player
from .pose import ball_contact_reason, classify_shot, groundstroke_hand, poses_at_shots, serve_hand
from .profiling import NO_TIMINGS, StageTimings
from .rally import segment_rallies
from .schema import Bounce, CourtKind, Hand, HitterEvidence, PlayerFrame, PlayerObservation, Rally, Shot
from .shot_flight import fit_shots, recover_bounces
from .uncertainty import BallSigmaCalibration
from .video import open_video


def _event_window(frame: int, events: list[int], cuts: list[int], length: int) -> tuple[int, int]:
    index = bisect_left(events, frame)
    scene = bisect_right(cuts, frame)
    start = max(cuts[scene - 1] if scene else 0, events[index - 1] + 1 if index else 0)
    stop = min(cuts[scene] if scene < len(cuts) else length,
               events[index + 1] if index + 1 < len(events) else length)
    return start, stop


def _recover_contacts(
    video: Path, shots: list[Shot], players: list[PlayerFrame], court: CourtTrack,
    detector: PersonDetector, *, points: list[BallPoint | None], fps: float, cuts: list[int],
    events: list[int], image_size: tuple[int, int], timings: StageTimings,
) -> list[Shot]:
    """Re-observe missing near hitters after event and flight estimation."""
    rows = {row.frame: row.players for row in players}
    next_id = max((p.track_id for row in players for p in row.players), default=0) + 1
    candidates = {shot.frame: shot for shot in shots if shot.player_id is None and shot.hitter_side == "near"
                  and shot.frame in rows and court.calibration_at(shot.frame) is not None
                  and not any(p.foot_m is not None and p.foot_m[1] >= NET_Y_M for p in rows[shot.frame])}
    if not candidates:
        return shots
    recovered = {}
    frames = sorted(candidates)
    with timings.video(open_video, video, frame_indices=frames) as (_, images):
        for frame, image in zip(frames, images):
            shot = candidates[frame]
            calibration = court.calibration_at(frame)
            with timings.measure("players", 1):
                match = near_contact_player(detector.detect(image, .75), calibration, shot.position_px)
            if match is None:
                continue
            detection, foot = match
            start, stop = _event_window(frame, events, cuts, len(points))
            if ball_contact_reason(shot, detection.box, points, court, start=start, stop=stop, fps=fps):
                continue
            # Link only when adjacent observations fit the same physical track.
            identities = set()
            for index in range(max(start, frame - round(.25 * fps)), min(stop, frame + round(.25 * fps) + 1)):
                elapsed = abs(index - frame) / fps
                for player in rows.get(index, ()):
                    if (player.foot_m is not None and player.foot_m[1] >= NET_Y_M
                            and dist(player.foot_m, foot) <= .6 + 8 * elapsed):
                        identities.add(player.track_id)
            if len(identities) > 1:
                continue
            track_id = next(iter(identities)) if identities else next_id
            if not identities:
                next_id += 1
            rows[frame].append(PlayerObservation(
                track_id=track_id, player_id=1, box_px=detection.box, foot_m=foot, confidence=detection.confidence,
                foot_uncertainty=player_foot_uncertainty(detection.box, foot, frame, calibration, court, image_size),
            ))
            evidence = shot.event_evidence
            if evidence is not None and evidence.reason in ("hitter_untracked", "player_data_unavailable"):
                evidence = evidence.model_copy(update={"reason": None})
            recovered[frame] = shot.model_copy(update={
                "player_id": 1,
                "event_evidence": evidence,
                "hitter_evidence": HitterEvidence(method="near_contact_redetection", original_track_id=track_id,
                                                  confidence=detection.confidence),
            })
    return [recovered.get(shot.frame, shot) for shot in shots]


def measure_match(
    video: Path, points: list[BallPoint | None], shots: list[Shot] | None, bounces: list[Bounce],
    players: list[PlayerFrame] | None, court: CourtTrack, *, fps: float | None, image_size: tuple[int, int],
    device: torch.device, camera_cuts: list[int], court_kind: CourtKind, line_k: float, line_floor_m: float,
    gap_s: float, ball_model: str | None, court_model: str | None, default_hand: Hand, player_hands: dict[int, Hand],
    ball_sigma_calibration: BallSigmaCalibration | None = None, timings: StageTimings = NO_TIMINGS,
    reference: bool = False, flight_points: list[BallPoint | None] | None = None,
    flight_peaks: list[list[BallPoint] | None] | None = None,
    contact_detector: Callable[[], PersonDetector | None] | None = None,
) -> tuple[list[Shot] | None, list[Bounce], list[Rally], str | None]:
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
            player_frames = {frame.frame: [player for player in frame.players if player.foot_m is not None]
                             for frame in players or ()}
            shots, bounces = fit_shots(
                observations, shots, bounces, player_frames, court,
                fps=fps, image_size=image_size, camera_cuts=camera_cuts, kind=court_kind,
                gap_s=gap_s, sigma_calibration=ball_sigma_calibration, candidate_peaks=flight_peaks,
            )
    return measure_contacts(
        video, points, shots, bounces, players, court, fps=fps, image_size=image_size,
        device=device, camera_cuts=camera_cuts, court_kind=court_kind, line_k=line_k, line_floor_m=line_floor_m,
        gap_s=gap_s, ball_model=ball_model, court_model=court_model, default_hand=default_hand,
        player_hands=player_hands, ball_sigma_calibration=ball_sigma_calibration, timings=timings,
        reference=reference, contact_detector=contact_detector,
    )


def measure_contacts(
    video: Path, points: list[BallPoint | None], shots: list[Shot] | None, bounces: list[Bounce],
    players: list[PlayerFrame] | None, court: CourtTrack, *, fps: float | None, image_size: tuple[int, int],
    device: torch.device, camera_cuts: list[int], court_kind: CourtKind, line_k: float, line_floor_m: float,
    gap_s: float, ball_model: str | None, court_model: str | None, default_hand: Hand, player_hands: dict[int, Hand],
    ball_sigma_calibration: BallSigmaCalibration | None = None, timings: StageTimings = NO_TIMINGS,
    reference: bool = False, contact_detector: Callable[[], PersonDetector | None] | None = None,
) -> tuple[list[Shot] | None, list[Bounce], list[Rally], str | None]:
    """Use the completed event and flight observations for attribution and match context."""
    events = sorted({shot.frame for shot in shots or ()} | {bounce.frame for bounce in bounces})
    rate = fps or 30.
    if contact_detector is not None and players and shots and any(
        shot.player_id is None and shot.hitter_side == "near" for shot in shots
    ) and (detector := contact_detector()) is not None:
        shots = _recover_contacts(video, shots, players, court, detector, points=points, fps=rate,
                                  cuts=camera_cuts, events=events, image_size=image_size, timings=timings)
    player_frames = {frame.frame: [player for player in frame.players if player.foot_m is not None]
                     for frame in players or ()}
    hits = {shot.frame: shot for shot in shots or ()}
    landings = {bounce.frame: bounce for bounce in bounces}

    def players_at(frame: int):
        return player_frames.get(frame, ())

    contacts = {}
    contact_reasons = {}
    requests = {}
    for shot in shots or ():
        player = next((p for p in players_at(shot.frame) if p.rally_player_id == shot.player_id), None)
        if player is None:
            continue
        contacts[shot.frame] = player
        start, stop = _event_window(shot.frame, events, camera_cuts, len(points))
        reason = ball_contact_reason(shot, player.box_px, points, court, start=start, stop=stop, fps=rate)
        if reason is not None:
            contact_reasons[shot.frame] = reason
            continue
        step = max(1, round(.10 * rate))
        requests[shot.frame] = {}
        for index in range(shot.frame - 2 * step, shot.frame + 2 * step + 1, step):
            if start <= index < stop and court.calibration_at(index) is not None:
                box = next((p.box_px for p in players_at(index) if p.track_id == player.track_id), player.box_px)
                requests[shot.frame][index] = box
    with timings.measure("pose"):
        args = (video, requests, device)
        poses, pose_reason = (
            poses_at_shots(*args, timings=timings, reference=reference)
            if timings.enabled or reference else poses_at_shots(*args)
        )
    stroke_inputs: dict[int, tuple[bool, bool]] = {}

    def classification_for(shot: Shot, first: bool, bounced: bool, hand: Hand, source: str):
        samples = poses.get(shot.frame, {})
        player = contacts.get(shot.frame)
        right_direction = None
        calibration = court.calibration_at(shot.frame)
        if player is not None and calibration is not None:
            x, y = player.foot_m
            left = calibration.unproject((x - .5, y))
            right = calibration.unproject((x + .5, y))
            if left is not None and right is not None:
                dx = right[0] - left[0]
                right_direction = dx * (1 if y >= NET_Y_M else -1) if abs(dx) >= .6 * dist(left, right) else 0.
        return classify_shot(
            shot, samples.get(0), player, first=first, bounced=bounced, hand=hand, hand_source=source,
            pose_reason=pose_reason, contact_reason=contact_reasons.get(shot.frame),
            swing=samples, right_direction=right_direction,
        )

    def classify(shot: Shot, first: bool, bounced: bool) -> Shot:
        classification = classification_for(
            shot, first, bounced, player_hands.get(shot.player_id, default_hand),
            "configured_player" if shot.player_id in player_hands else "configured_default",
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
            elif (not shot.classification.serve_status_unresolved
                  or (player is not None and 0 < player.foot_m[1] < LENGTH_M)
                  or not stroke_inputs[shot.frame][0]):
                context = "rally"
                context_reason = None
            else:
                context_reason = "serve_status_unresolved"
        start, stop = _event_window(bounce.frame, events, camera_cuts, len(points))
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
    serves: dict[int, Counter[Hand]] = {}
    swings: dict[int, Counter[Hand]] = {}
    for hit in hits.values():
        player = contacts.get(hit.frame)
        samples = poses.get(hit.frame, {})
        pose = samples.get(0)
        if player is None or pose is None:
            continue
        if hit.classification.type == "serve":
            hand, votes = serve_hand(pose, hit.position_px), serves
        elif hit.classification.type in ("forehand", "backhand") or hit.classification.evidence.reason in (
            "handedness_ambiguous", "contact_side_ambiguous",
        ):
            hand, votes = groundstroke_hand(hit, pose, samples), swings
        else:
            continue
        if hand is not None:
            votes.setdefault(player.track_id, Counter())[hand] += 1
    observed_hands = {}
    for track in serves.keys() | swings.keys():
        support = serves.get(track, Counter()) + swings.get(track, Counter())
        if len(support) == 1:
            hand, count = support.most_common(1)[0]
            if track in serves or count >= 2:
                observed_hands[track] = hand, "observed_serve" if track in serves else "observed_swing"
    for frame, hit in hits.items():
        player = contacts.get(frame)
        if player is not None and player.track_id in observed_hands and hit.player_id not in player_hands:
            first, bounced = stroke_inputs[frame]
            classification = classification_for(hit, first, bounced, *observed_hands[player.track_id])
            hits[frame] = hit.model_copy(update={"classification": classification})

    return (list(hits.values()) if shots is not None else None, list(landings.values()), rallies, pose_reason)
