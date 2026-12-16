"""Decode learned contact proposals using ball motion and court-side player reach."""

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from math import ceil, dist, hypot

import numpy as np

from .ball import BallPoint
from .camera import Camera
from .court import DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, Calibration
from .flight import GRAVITY, HITTER_FOOT_SIGMA_M, MAX_RMS_PX, SPEED_BOUNDS, fit_flight
from .players import Player, observed_play
from .schema import Evidence, Shot

# Games 1–7, fifth percentile of 18.25 frames after grouping annotations within three frames.
HIT_GAP_S = 18 / 30.
HIT_THRESHOLD = .22
RECOVERY_THRESHOLD = .15
OVERHEAD_HIT_THRESHOLD = .055
DEPTH_WINDOW = 3
MIN_DEPTH_SPEED = .25  # Pixels per frame at 1280x720 and 30 Hz.
CONTACT_HEIGHT_M = (.3, 3.)
REACH_M = 2.5
BOX_MARGIN = .40


@dataclass(frozen=True)
class Stroke:
    shot: Shot
    side: int | None  # 1 = near, 2 = far
    reach_method: str | None = None
    reach_m: float | None = None


def _untracked_strokes(proposals, points, players, calibration_at, rate, separation, decoded):
    """Add lower-confidence contacts without displacing Round 1 selections."""
    position = {}
    for i, point in enumerate(points):
        if point is not None and not point.interpolated and (calibration := calibration_at(i)) is not None:
            if (ground := calibration.project(point.xy)) is not None:
                x, y = ground
                if -4. <= x <= DOUBLES_WIDTH_M + 4. and -7. <= y <= LENGTH_M + 7.:
                    position[i] = ground
    window = max(4, round(.25 * rate))
    near_contact = max(2, round(.14 * rate))
    for proposal in sorted(proposals, key=lambda p: -(p.confidence or 0.)):
        frame = proposal.frame
        if proposal.method != "learned" or any(abs(frame - s.shot.frame) < separation for s in decoded):
            continue
        fits = []
        for indices in (range(frame - window, frame), range(frame + 1, frame + window + 1)):
            leg = [(i - frame, position[i][1]) for i in indices if i in position]
            if len(leg) < 3 or min(abs(t) for t, _ in leg) > near_contact:
                break
            slope = float(np.median([(y2 - y1) / (t2 - t1) for j, (t1, y1) in enumerate(leg)
                                     for t2, y2 in leg[j+1:]]))
            intercept = float(np.median([y - slope * t for t, y in leg]))
            scatter = float(np.median([abs(y - (intercept + slope * t)) for t, y in leg]))
            if scatter > .45 or not 1.5 <= abs(slope) * rate <= 65.:
                break
            fits.append((slope, intercept))
        if len(fits) != 2:
            continue
        (before, a), (after, b) = fits
        if before * after >= 0:
            continue
        turn_at = (b - a) / (before - after)
        y = a + before * turn_at
        side = 1 if before > 0 else 2
        if abs(turn_at) > near_contact or abs(y - (LENGTH_M if side == 1 else 0.)) > 7.:
            continue
        roster = players[frame] if players is not None else ()
        if any(p.foot_m is not None and (p.foot_m[1] >= NET_Y_M) == (side == 1) for p in roster):
            continue
        if frame in position and abs(position[frame][1] - y) > 1.3:
            continue
        confidence = min(.25, .65 * (proposal.confidence or 0.))
        decoded.append(Stroke(proposal.model_copy(update={
            "player_id": None, "confidence": confidence,
            "event_evidence": Evidence(method="learned", confidence=confidence, reason="hitter_untracked"),
        }), side))
    return sorted(decoded, key=lambda s: s.shot.frame)


def depth_reversals(
    points: Sequence[BallPoint | None], image_size: tuple[int, int], fps: float,
    calibration_at: Callable[[int], Calibration | None], *, window: int = DEPTH_WINDOW,
    min_speed: float = MIN_DEPTH_SPEED, bridge: int | None = None,
) -> dict[int, tuple[int, float]]:
    """Measure reversal of image depth in a common local court view."""
    pixels = {i: np.array((*point.xy, 1.)) for i, point in enumerate(points)
              if point is not None and not point.interpolated}
    calibrations = [calibration_at(i) for i in range(len(points))]
    reversals = {}
    threshold = min_speed * image_size[1] / 720 * 30 / fps
    for frame in range(1, len(points) - 1):
        if (bridge is None and points[frame] is None) or (bridge is not None and frame in pixels):
            continue
        pivot = calibrations[frame]
        normal = np.array((0., 1.))
        if pivot is not None:
            left = pivot.unproject((0., NET_Y_M))
            right = pivot.unproject((DOUBLES_WIDTH_M, NET_Y_M))
            if left is not None and right is not None:
                dx, dy = np.subtract(right, left)
                if abs(dx) > 1.:
                    normal = np.array((-dy, dx)) * (np.sign(dx) / hypot(dx, dy))
        velocities = []
        legs = []
        for lower, upper in ((frame - window, frame), (frame, frame + window)):
            values = []
            for i in range(max(0, lower), min(upper + 1, len(points))):
                if i not in pixels:
                    continue
                xy = pixels[i]
                source = calibrations[i]
                if pivot is not None and source is not None and source is not pivot:
                    xy = pivot.court_to_image @ (source.image_to_court @ xy)
                if abs(xy[2]) > 1e-8:
                    values.append((i, float(normal @ xy[:2] / xy[2])))
            if len(values) < 2 or min(abs(i - frame) for i, _ in values) > (bridge or 2):
                break
            # Median pairwise slope is robust to a single mistracked pixel.
            slopes = [(y2 - y1) / (t2 - t1) for j, (t1, y1) in enumerate(values)
                      for t2, y2 in values[j + 1:]]
            velocities.append(float(np.median(slopes)))
            legs.append(values)
        if len(velocities) != 2:
            continue
        before, after = velocities
        if before * after >= 0 or min(abs(before), abs(after)) < threshold:
            continue
        if bridge is not None:
            # With no measured contact pixel, the two independently observed
            # legs must meet inside the missing interval near this frame.
            a, b = [float(np.median([y - slope * (i - frame) for i, y in values]))
                    for slope, values in zip(velocities, legs, strict=True)]
            intersection = (b - a) / (before - after)
            if abs(intersection) > 1. or not legs[0][-1][0] <= frame + intersection <= legs[1][0][0]:
                continue
        reversals[frame] = (1 if before > 0 else 2, min(abs(before), abs(after)))
    return reversals


def _contact_distance(pixel: tuple[float, float], foot: tuple[float, float], camera: Camera) -> float:
    # Intersect the ball ray with the ends of the contact-height band.
    # Minimize ground distance over that segment rather than assuming z=0.
    projection = camera.projection
    ray = projection[:2] - np.asarray(pixel)[:, None] * projection[2]
    try:
        ends = np.linalg.solve(ray[:, :2], -ray[:, 3, None] - ray[:, 2, None] * CONTACT_HEIGHT_M).T
    except np.linalg.LinAlgError:
        return float("inf")
    start, stop = ends
    delta = stop - start
    denom = delta @ delta
    fraction = np.clip((np.asarray(foot) - start) @ delta / denom, 0., 1.) if denom else 0.
    return dist(foot, start + fraction * delta)


def _near_reach(pixel: tuple[float, float], player: Player) -> float | None:
    left, top, right, bottom = player.detection.box
    width, height = right - left, bottom - top
    x, y = pixel
    if (min(width, height) > 0 and left - .60 * width <= x <= right + .60 * width
            and top - .30 * height <= y <= bottom):
        return hypot((x - (left + right) / 2) / width, (y - top - .35 * height) / height)
    return None


def _far_racket_overlap(pixel: tuple[float, float], roster: Sequence[Player]) -> bool:
    x, y = pixel
    for player in roster:
        if player.foot_m is None or player.foot_m[1] >= NET_Y_M:
            continue
        left, top, right, bottom = player.detection.box
        margin = .60 * (right - left)
        if left - margin <= x <= right + margin and top <= y <= bottom:
            return True
    return False


def near_turns(
    points: Sequence[BallPoint | None], players: Sequence[Sequence[Player]], rate: float,
    image_size: tuple[int, int], calibration_at: Callable[[int], Calibration | None],
) -> dict[int, tuple[Player, str, float]]:
    """Require approach and an outgoing leg or a disappearance at image racket reach."""
    observations = {i: p for i, p in enumerate(points) if p is not None and not p.interpolated}
    calibrations = [calibration_at(i) for i in range(len(points))]
    window = max(3, round(.14 * rate))
    minimum = 1.5 * image_size[1] / 720 * 30 / rate
    turns = {}
    for frame, point in observations.items():
        if not players[frame]:
            continue
        # When the ball is inside the observed far player's silhouette, an
        # expanded near box can overlap it through perspective alone.
        far_overlap = _far_racket_overlap(point.xy, players[frame])
        calibration = calibrations[frame]

        def stabilized(i):
            pixel = observations[i].xy
            source = calibrations[i]
            if calibration is None or source is None or source is calibration:
                return np.asarray(pixel)
            world = source.project(pixel)
            view = calibration.unproject(world) if world is not None else None
            return np.asarray(view if view is not None else pixel)

        before = [i for i in range(max(0, frame - window), frame) if i in observations]
        after = [i for i in range(frame + 1, min(len(points), frame + window + 1)) if i in observations]
        if len(before) < 2 or frame - before[-1] > 2:
            continue
        centre = np.asarray(point.xy)
        incoming = np.median([(centre - stabilized(i)) / (frame - i) for i in before], axis=0)
        outgoing = (np.median([(stabilized(i) - centre) / (i - frame) for i in after], axis=0)
                    if len(after) >= 2 and after[0] - frame <= 2 else None)
        for player in players[frame]:
            if player.foot_m is None or player.foot_m[1] < NET_Y_M or _near_reach(point.xy, player) is None:
                continue
            left, top, right, bottom = player.detection.box
            if far_overlap and not left <= centre[0] <= right:
                continue
            body = np.asarray(((left + right) / 2, top + .35 * (bottom - top)))
            offset = centre - body
            norm = max(1., np.linalg.norm(offset))
            approach = max(incoming[1], float(-incoming @ offset / norm))
            if approach < minimum:
                continue
            if outgoing is not None:
                away = max(-outgoing[1], float(outgoing @ offset / norm))
                change = np.linalg.norm(outgoing - incoming)
                # A continued trajectory can move away after passing the
                # torso. Require a measured change of velocity at contact.
                if away >= minimum and change >= 3 * minimum:
                    turns[frame] = player, "near_racket_turn", float(min(approach, away, change / 2))
            elif (frame + window < len(points) and not after and len(before) >= 3
                  and np.linalg.norm(incoming) >= 2 * minimum):
                turns[frame] = player, "near_racket_disappearance", float(approach)
    return turns


def _reach(pixel, roster: Sequence[Player], camera: Camera | None, *, near_rule: bool = False
           ) -> list[tuple[float, Player, str, float | None]]:
    reachable = []
    x, y = pixel
    far_overlap = near_rule and _far_racket_overlap(pixel, roster)
    for player in roster:
        left, top, right, bottom = player.detection.box
        width, height = right - left, bottom - top
        if player.foot_m is None or min(width, height) <= 0:
            continue
        if near_rule and player.foot_m[1] >= NET_Y_M:
            offset = _near_reach(pixel, player)
            if offset is not None and (not far_overlap or left <= x <= right):
                reachable.append((offset, player, "near_racket_box", None))
            continue
        metres = _contact_distance(pixel, player.foot_m, camera) if camera is not None else None
        in_box = (left - BOX_MARGIN * width <= x <= right + BOX_MARGIN * width
                  and top - BOX_MARGIN * height <= y <= bottom + BOX_MARGIN * height)
        if in_box:
            offset = hypot((x - (left + right) / 2) / width, (y - (top + bottom) / 2) / height)
            reachable.append((offset, player, "image_racket_reach", None))
        elif metres is not None and metres <= REACH_M:
            reachable.append((1.5 + metres / REACH_M, player, "court_racket_reach", metres))
    return reachable


def _flight_supported_side(
    frame: int, stop: int, reachable, points: Sequence[BallPoint | None],
    camera_at: Callable[[int], Camera | None], image_size: tuple[int, int], fps: float,
) -> int | None:
    """Resolve overlapping player reach with a short, prospectively bounded flight."""
    observations = [(i, point.xy) for i in range(frame, min(stop, frame + round(.48 * fps)))
                    if (point := points[i]) is not None and not point.interpolated]
    if len(observations) < 6:
        return None
    times = np.asarray([(i - frame) / fps for i, _ in observations])
    pixels = np.asarray([pixel for _, pixel in observations])
    cameras = [camera_at(i) for i, _ in observations]
    sigma = np.broadcast_to(2.5 * np.asarray(image_size) / (1280, 720), pixels.shape)
    supported = []
    for _, player, _, _ in reachable:
        fit = fit_flight(times, pixels, cameras, sigma, image_size=image_size, hitter_m=player.foot_m,
                         frame_period_s=1 / fps, contact_height_band_m=CONTACT_HEIGHT_M)
        if fit.scaled_rms_px is not None and fit.scaled_rms_px <= MAX_RMS_PX and fit.start_m is not None:
            supported.append(player.track_id)
    return supported[0] if len(supported) == 1 else None


def _metric_turn(frame, first, stop, points, player, camera_at, fps, image_size) -> float | None:
    """Fit two short gravity arcs that meet at one contact with opposite depth velocities."""
    window = max(3, round(.19 * fps))
    observed = [i for i in range(max(first, frame - window), min(stop, frame + window + 1))
                if points[i] is not None and not points[i].interpolated]
    if sum(i < frame for i in observed) < 3 or sum(i > frame for i in observed) < 3:
        return None
    cameras = [camera_at(i) for i in observed]
    if any(camera is None for camera in cameras):
        return None
    matrix = np.stack([camera.projection for camera in cameras])
    pixels = np.asarray([points[i].xy for i in observed])
    times = (np.asarray(observed) - frame) / fps
    depth = matrix[:, 2] @ (*player.foot_m, 1.2, 1.)
    if np.any(depth <= 0):
        return None
    # Scaling each ray by nominal camera depth expresses residuals in pixels.
    scale = 2.5 * np.asarray(image_size) / (1280, 720)
    ray = (matrix[:, :2] - pixels[..., None] * matrix[:, 2:3]) / (depth[:, None, None] * scale[None, :, None])
    world = ray[:, :, :3]
    before = np.minimum(times, 0.)[:, None, None]
    after = np.maximum(times, 0.)[:, None, None]
    design = np.concatenate((world, world * before, world * after), axis=-1).reshape(-1, 9)
    target = (-ray[:, :, 3] - .5 * times[:, None]**2 * (world @ GRAVITY)).ravel()
    regularized = np.vstack((design, np.eye(2, 9) / HITTER_FOOT_SIGMA_M))
    estimate, _, rank, _ = np.linalg.lstsq(
        regularized, np.r_[target, np.asarray(player.foot_m) / HITTER_FOOT_SIGMA_M], rcond=1e-8,
    )
    if rank < 9 or not CONTACT_HEIGHT_M[0] <= estimate[2] <= CONTACT_HEIGHT_M[1]:
        return None
    speeds = np.linalg.norm(estimate[3:].reshape(2, 3), axis=1)
    if np.any(speeds < SPEED_BOUNDS[0]) or np.any(speeds > SPEED_BOUNDS[1]):
        return None
    if dist(estimate[:2], player.foot_m) > REACH_M:
        return None
    direction = 1. if player.foot_m[1] >= NET_Y_M else -1.
    approach = direction * np.array((estimate[4], -estimate[7]))
    inverse = np.linalg.pinv(regularized)
    error = np.linalg.norm(inverse[[4, 7]], axis=1)
    if np.any(approach < np.maximum(2.0, error)):
        return None
    residual = (design @ estimate - target).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((residual * 2.5)**2, axis=1))))
    return rms if rms <= MAX_RMS_PX else None


def _recover_hits(decoded, proposals, points, players, camera_at, reversals, spans, starts,
                  fps, image_size, separation, near_rule, bounce_frames, calibration_at):
    """Recover measured turns without replacing existing strokes or nearby bounces."""
    rate = fps or 30.
    radius = max(1, round(rate / 15))
    scale = image_size[1] / 720 * 30 / rate
    blocked = {i for frame in bounce_frames for i in range(frame - radius, frame + radius + 1)}
    anchors = [s.shot.frame for s in decoded]
    gaps = {}
    for proposal in proposals:
        centre = proposal.frame
        score = proposal.confidence or 0.
        if proposal.method != "learned" or score < RECOVERY_THRESHOLD or centre in blocked:
            continue
        index = bisect_right(starts, centre) - 1
        if index < 0 or centre >= spans[index][1]:
            continue
        first, stop = spans[index]
        turns = [(speed, -abs(i - centre), i, side)
                 for i in range(max(first, centre - radius), min(stop, centre + radius + 1))
                 if i in reversals and points[i] is not None and not points[i].interpolated
                 for side, speed in [reversals[i]] if speed >= scale]
        if not turns:
            continue
        _, _, frame, side = max(turns)
        if frame != centre and calibration_at(centre) is not None and calibration_at(frame) is None:
            continue
        pos = bisect_right(anchors, frame)
        if frame in blocked or any(abs(i - frame) < separation for i in anchors[max(0, pos - 1):pos + 1]):
            continue
        roster = players[frame] if players is not None else ()
        camera = camera_at(frame) if roster and camera_at else None
        reach = [row for row in _reach(points[frame].xy, roster, camera, near_rule=near_rule)
                 if (row[1].foot_m[1] >= NET_Y_M) == (side == 1)]
        if roster and not reach:
            continue
        _, player, method, metres = min(reach, key=lambda row: row[0]) if reach else (0, None, None, None)
        confidence = score if player else min(.25, .65 * score)
        shot = proposal.model_copy(update={
            "frame": frame, "time_s": frame / rate if fps else None, "position_px": points[frame].xy,
            "confidence": confidence, "player_id": player.track_id if player else None,
            "event_evidence": Evidence(method="learned", confidence=confidence, reason="recovered_turn"),
        })
        gaps.setdefault((index, pos), []).append((score, Stroke(shot, side, method, metres)))

    added = []
    for (index, pos), candidates in gaps.items():
        first, stop = spans[index]
        left = decoded[pos - 1] if pos and anchors[pos - 1] >= first else None
        right = decoded[pos] if pos < len(decoded) and anchors[pos] < stop else None
        if left and right and left.side != right.side:
            # A weak peak can unlock a strong return skipped by the alternation pass.
            candidates.sort(key=lambda item: item[1].shot.frame)
            frames = [s.shot.frame for _, s in candidates]
            best = None
            for a, x in candidates:
                if x.side == left.side:
                    continue
                start = bisect_right(frames, x.shot.frame + separation - 1)
                end = bisect_right(frames, x.shot.frame + 2 * rate)
                for b, y in candidates[start:end]:
                    if y.side == right.side or max(a, b) < .65:
                        continue
                    if best is None or a + b > best[0]:
                        best = (a + b, x, y)
            if best:
                added.extend(best[1:])
                continue
        # A missed opponent contact needs room for two flights. Never infer its frame.
        strong = [(score, s) for score, s in candidates if score >= .85 and s.side == 1
                  and all(not other or other.side != s.side
                          or abs(s.shot.frame - other.shot.frame) >= 2 * separation
                          for other in (left, right))]
        if strong:
            added.append(max(strong, key=lambda row: row[0])[1])
    return sorted([*decoded, *added], key=lambda s: s.shot.frame)


def decode_strokes(
    proposals: Sequence[Shot], points: Sequence[BallPoint | None], players: Sequence[Sequence[Player]] | None,
    *, fps: float | None, image_size: tuple[int, int], calibration_at: Callable[[int], Calibration | None],
    camera_at: Callable[[int], Camera | None] | None = None, gap_s: float = .40,
    min_gap_s: float = HIT_GAP_S, min_depth_speed: float = MIN_DEPTH_SPEED,
    depth_window: int = DEPTH_WINDOW, reversal_radius: int | None = None,
    refine: bool = True, bridge: int | None = 4,
    reversals: dict[int, tuple[int, float]] | None = None,
    near_rule: bool = False, near_reversals: dict[int, tuple[Player, str, float]] | None = None,
    untracked_proposals: Sequence[Shot] = (),
    recover_hits: bool = False, recovery_proposals: Sequence[Shot] = (),
    bounce_frames: Sequence[int] = (),
) -> list[Stroke]:
    """Select alternating contacts, then optionally recover evidence of missed returns."""
    rate = fps or 30.
    if reversal_radius is None:
        # Training games 1–7 favored the closer proposal/turn agreement.
        reversal_radius = 1 if near_rule else 3
    if reversals is None:
        reversals = depth_reversals(points, image_size, rate, calibration_at,
                                    window=depth_window, min_speed=min_depth_speed)
        if bridge is not None:
            bridged = depth_reversals(points, image_size, rate, calibration_at,
                                      window=bridge + 3, min_speed=min_depth_speed, bridge=bridge)
            reversals = {**bridged, **reversals}
    if near_rule and players is not None and near_reversals is None:
        near_reversals = near_turns(points, players, rate, image_size, calibration_at)
    observed = [point if point is not None and not point.interpolated else None for point in points] if near_rule else points
    spans = observed_play(observed, max(1, int(gap_s * rate) + 1) if near_rule else max(1, round(gap_s * rate)))
    if not spans:
        return []
    starts = [start for start, _ in spans]
    separation = max(1, ceil(min_gap_s * rate - 1e-9))
    eligible = []
    for proposal in proposals:
        centre = proposal.frame
        index = bisect_right(starts, centre) - 1
        if index < 0 or centre >= spans[index][1] or points[centre] is None:
            continue
        first, stop = spans[index]
        near = [(i, *near_reversals[i]) for i in range(max(first, centre - reversal_radius),
                min(stop, centre + reversal_radius + 1)) if near_reversals and i in near_reversals]
        if near:
            frame, player, method, _ = max(near, key=lambda row: (
                row[2] == "near_racket_turn", row[3] / (1 + .25 * abs(row[0] - centre))))
            shot = proposal.model_copy(update={"frame": frame, "position_px": points[frame].xy,
                                               "time_s": frame / fps if fps is not None else None,
                                               "player_id": player.track_id})
            eligible.append((proposal.confidence or 0., index, (Stroke(shot, 1, method),)))
            continue
        nearby = [(frame, *reversals[frame])
                  for frame in range(max(first, centre - reversal_radius), min(stop, centre + reversal_radius + 1))
                  if frame in reversals]
        if not nearby:
            if camera_at is None or players is None:
                continue
            alternatives = []
            for i in range(max(first, centre - reversal_radius), min(stop, centre + reversal_radius + 1)):
                if points[i] is None or points[i].interpolated or not players[i]:
                    continue
                for _, player, method, metres in _reach(points[i].xy, players[i], camera_at(i), near_rule=near_rule):
                    rms = _metric_turn(i, first, stop, points, player, camera_at, rate, image_size)
                    if rms is not None:
                        alternatives.append((rms + .5 * abs(i - centre), i, player, method, metres))
            if not alternatives:
                continue
            _, frame, player, method, metres = min(alternatives, key=lambda row: row[0])
            shot = proposal.model_copy(update={"frame": frame, "position_px": points[frame].xy,
                                               "time_s": frame / fps if fps is not None else None,
                                               "player_id": player.track_id})
            side = 1 if player.foot_m[1] >= NET_Y_M else 2
            eligible.append((proposal.confidence or 0., index, (Stroke(shot, side, method, metres),)))
            continue
        if points[centre].interpolated:
            measured = [row for row in nearby if points[row[0]] is not None and not points[row[0]].interpolated]
            if measured:
                nearby = measured
        pivot, side, _ = max(nearby, key=lambda row: (
            row[2] * (1. if points[row[0]] is not None and not points[row[0]].interpolated else .65),
            -abs(row[0] - centre),
        ))
        frame = pivot if refine and points[pivot] is not None and points[centre].interpolated else centre

        def reach_at(i):
            roster = players[i] if players is not None else ()
            camera = camera_at(i) if roster and camera_at is not None else None
            return roster, _reach(points[i].xy, roster, camera, near_rule=near_rule)

        roster, reachable = reach_at(frame)
        if refine and frame != pivot and points[pivot] is not None and centre not in reversals:
            pivot_roster, pivot_reach = reach_at(pivot)
            current_reach = min((row[0] for row in reachable), default=float("inf"))
            if (pivot_reach and min(row[0] for row in pivot_reach) + .20 < current_reach
                    or not reachable and points[pivot] is not None and not points[pivot].interpolated):
                frame, roster, reachable = pivot, pivot_roster, pivot_reach
            elif camera_at is not None and len(reachable) > 1 and pivot_reach:
                # A peak on the outgoing flight can already be outside the
                # hitter's box. Try the observed turn when both sides can reach.
                supported = _flight_supported_side(pivot, stop, pivot_reach, points, camera_at, image_size, rate)
                if supported is not None:
                    frame, roster, reachable = pivot, pivot_roster, [
                        row for row in pivot_reach if row[1].track_id == supported
                    ]
        if frame != centre:
            proposal = proposal.model_copy(update={"frame": frame, "position_px": points[frame].xy,
                                                   "time_s": frame / fps if fps is not None else None})
        if reachable:
            sides = {}
            for _, player, method, metres in sorted(reachable, key=lambda row: row[0]):
                side = 1 if player.foot_m[1] >= NET_Y_M else 2
                if side not in sides:
                    shot = proposal.model_copy(update={"player_id": player.track_id})
                    sides[side] = Stroke(shot, side, method, metres)
            options = tuple(sides.values())
        else:
            if any(player.foot_m is not None and (player.foot_m[1] >= NET_Y_M) == (side == 1)
                   for player in roster):
                continue
            confidence = min(.25, .65 * (proposal.confidence or .25))
            shot = proposal.model_copy(update={
                "player_id": None, "confidence": confidence,
                "event_evidence": Evidence(method=proposal.method, confidence=confidence,
                                           reason="hitter_untracked"),
            })
            options = (Stroke(shot, side),)
        weight = proposal.confidence if proposal.confidence is not None else (proposal.reversal_deg or 0) / 180
        eligible.append((weight, index, options))

    def frame_of(item):
        return item[2][0].shot.frame

    kept = []
    for item in sorted(eligible, key=lambda item: (-item[0], frame_of(item))):
        frame = frame_of(item)
        i = bisect_right(kept, frame, key=frame_of)
        neighbors = kept[max(0, i - 1):i + 1]
        if any(abs(frame_of(other) - frame) < separation and (not near_rule or other[1] == item[1])
               for other in neighbors):
            continue
        kept.insert(i, item)

    decoded = []
    for _, rally in groupby(kept, key=lambda item: item[1]):
        paths: dict[int | None, tuple[float, tuple[Stroke, ...]]] = {None: (0., ())}
        for weight, _, options in rally:
            updated = paths.copy()
            for rank, stroke in enumerate(options):
                score, sequence = max((path for side, path in paths.items() if side != stroke.side),
                                      key=lambda path: path[0])
                # If both players can reach, alternation can break the tie.
                # Keep the closest player when the surrounding hits leave a choice.
                score += weight * (.80 if rank else 1.)
                if score > updated.get(stroke.side, (-1., ()))[0]:
                    updated[stroke.side] = score, (*sequence, stroke)
            paths = updated
        decoded.extend(max(paths.values(), key=lambda path: path[0])[1])
    decoded = _untracked_strokes([*proposals, *untracked_proposals], points, players, calibration_at, rate,
                                 separation, decoded)
    if recover_hits:
        return _recover_hits(decoded, [*proposals, *recovery_proposals], points, players, camera_at,
                             reversals, spans, starts, fps, image_size, separation, near_rule,
                             bounce_frames, calibration_at)
    return decoded
