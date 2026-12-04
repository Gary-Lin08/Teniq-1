"""Apply the flight fit to shot intervals and reconcile ground contacts."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from math import dist, hypot

import numpy as np

from . import process_pool
from .arc_association import INLIER_SIGMAS, ArcObservations, associate_arc
from .ball import BallPoint
from .bounce import detect_bounces, localize_bounce
from .camera import CourtCameras, recover_camera
from .court import LENGTH_M, NET_Y_M, sidelines
from .court_track import CourtTrack
from .flight import (
    HEIGHT_BOUNDS, INTERVAL_K, MAX_FLIGHT_S, MAX_HITTER_DISTANCE_M, MAX_RMS_PX, FlightFit, GroundCrossing, fit_flight,
    integrate, project, state,
)
from .hit_decoding import CONTACT_HEIGHT_M
from .launch_speed import calibrated_launch_speed, refit_launch_speed
from .measurement_uncertainty import (
    FLIGHT_CONTACT_POSITION_K, FLIGHT_CONTACT_TIME_K, SYNTHETIC_FLIGHT,
    centered_interval, ellipse, flight_height_uncertainty, interval, unavailable,
)
from .measurements import homography_jacobian
from .plausibility import BOUNCE_MARGIN_M, plausible_bounce
from .schema import (
    Bounce, BounceTrajectory, CourtKind, Evidence, FlightInlier, FlightReview, HitterEvidence, PlayerObservation,
    Point, Shot, ShotSpeed,
)
from .spin import SpinBounce, fit_spin, withhold_spin
from .trajectory import resting_candidates
from .uncertainty import BallSigmaCalibration

MODEL = "gravity_quadratic_drag"
CALIBRATED_SPEED_MODEL = "gravity_quadratic_drag_calibrated_spin_margin"
MAGNUS_SPEED_MODEL = "gravity_quadratic_drag_magnus_calibrated_spin_margin"
METHOD = "trajectory_3d"
AVERAGE_METHOD = "average_to_bounce"


def _launch_speed(fit, observations, frame, fps, cameras, image_size, sigma_calibration, options, bounce):
    center = None
    model = CALIBRATED_SPEED_MODEL
    inputs = None if fit.posterior else _speed_refit_inputs(
        fit, observations, frame, fps, cameras, image_size, sigma_calibration, options, bounce,
    )
    if inputs is not None:
        flight, constraints = inputs
        candidate = refit_launch_speed(*flight, **constraints)
        # A measured bounce anchors depth. Without one, require more
        # improvement before letting drag and lift change the speed.
        min_gain = 2. if constraints["bounce"] is not None else 4.
        if (candidate is not None and candidate.loss_gain >= min_gain
                and abs(candidate.speed_kmh - fit.speed_kmh) <= .25 * fit.speed_kmh):
            center, model = candidate.speed_kmh, MAGNUS_SPEED_MODEL
    return (*calibrated_launch_speed(fit, center), model)


def _speed_refit_inputs(fit, observations, frame, fps, cameras, image_size, sigma_calibration, options, bounce):
    arc = fit.arc
    rows = [(i, point, camera) for i, point in observations
            if fit.first_s - 1e-8 <= (i - frame) / fps <= fit.last_s + 1e-8
            and (camera := cameras.at(i)) is not None]
    if not rows:
        return None
    times = np.asarray([(i - frame) / fps for i, _, _ in rows])
    pixels = np.asarray([point.xy for _, point, _ in rows])
    views = [camera for _, _, camera in rows]
    sigma = np.asarray([detection_sigma(point, image_size, sigma_calibration) for _, point, _ in rows])
    if fit.outlier_detections:
        projected, _ = project(np.stack([camera.projection for camera in views]), arc.positions(times))
        resolution = np.asarray(image_size) / (1280, 720)
        scale = np.clip(sigma / (2 * resolution), 1., 1.5) * resolution
        keep = np.linalg.norm((projected - pixels) / scale, axis=1) <= 1.5 * MAX_RMS_PX
        times, pixels, sigma = times[keep], pixels[keep], sigma[keep]
        views = [camera for camera, retain in zip(views, keep, strict=True) if retain]
    anchor = _learned_spin_bounce(observations, frame, fps, cameras, image_size, bounce)
    crossing = arc.params[5] if arc.bounced else fit.crossing.time_s if fit.crossing is not None else None
    if anchor is not None and (crossing is None or abs(anchor.time_s - crossing) > max(.08, 2.5 / fps)):
        anchor = None
    return (fit, times, pixels, views, sigma), dict(
        image_size=image_size, frame_period_s=1 / fps, hitter_m=options["hitter_m"],
        contact_height_band_m=options["contact_height_band_m"], bounce=anchor,
    )


def _fit_launch_window(times, pixels, cameras, sigma, **options) -> FlightFit | None:
    # Long shots can accumulate systematic model error near landing. Use a
    # fixed early window and verify that removing its last tenth of a second
    # preserves a publishable interval. This window supplies no bounce.
    results = []
    for duration in (.95, 1.05):
        end = int(np.searchsorted(times, duration, side="right"))
        if not end or times[end - 1] < duration - .125:
            return None
        fit = fit_flight(times[:end], pixels[:end], cameras[:end], sigma[:end], allow_rebound=False, **options)
        if fit.reason is not None or fit.crossing is not None:
            return None
        results.append(fit)
    early, late = results
    if abs(early.speed_kmh - late.speed_kmh) > .05 * late.speed_kmh:
        return None
    low, high = min(early.range_kmh[0], late.range_kmh[0]), max(early.range_kmh[1], late.range_kmh[1])
    if max(late.speed_kmh - low, high - late.speed_kmh) > .15 * late.speed_kmh:
        return None
    return replace(late, range_kmh=(low, high))


def detection_sigma(
    point: BallPoint, size: tuple[int, int], calibration: BallSigmaCalibration | None,
) -> np.ndarray:
    scale = np.asarray(size) / (1280, 720)
    sigma = calibration.observation_sigma(point, scale[0]) if calibration else None
    if sigma is None:
        score = point.quality if point.quality is not None else point.confidence
        sigma = 1.5 + 6. * (1. - (score if score is not None else .5))
    # The calibration's line-call interval multiplier describes empirical
    # tails across bounces. Here sigma is the core per-detection pixel noise.
    return np.maximum(1., sigma) * scale


def _ground_measurement(
    crossing: GroundCrossing, start_frame: int, fit: FlightFit, court: CourtTrack, fps: float, kind: CourtKind,
    *, shot_anchored: bool = False,
) -> tuple[float, BounceTrajectory] | None:
    x, y = crossing.position_m
    left, right = sidelines(kind)
    margin = BOUNCE_MARGIN_M
    if not (left - margin <= x <= right + margin and -margin <= y <= LENGTH_M + margin):
        return None
    frame = start_frame + crossing.time_s * fps
    calibration = court.calibration_at(frame)
    segment = court.segment_at(frame)
    if calibration is None or segment is None or segment.tracking_gap:
        return None
    pixel = calibration.unproject(crossing.position_m)
    if pixel is None:
        return None
    # The flight covariance is conditional on the recovered cameras. Add
    # plane repeatability before handing it to the usual line-call pipeline.
    jacobian = homography_jacobian(calibration.image_to_court, pixel, crossing.position_m)
    court_sigma = (segment.inlier_rms_px or 0.) / np.sqrt(2)
    covariance = crossing.covariance_m2 + court_sigma**2 * jacobian @ jacobian.T
    radius = INTERVAL_K * np.sqrt(max(0., np.linalg.eigvalsh(covariance)[-1]))
    timing_width = INTERVAL_K * crossing.time_sigma_s * fps
    if radius > 1.0 or timing_width > 1.5:
        return None
    confidence = .5 * np.exp(-.5 * (fit.scaled_rms_px / MAX_RMS_PX)**2) + .5 * (1. - radius)
    time = frame / fps
    time_region = unavailable(METHOD, "three_dimensional_bounce_time_outside_validated_fit",
                              crossing.time_sigma_s or None)
    position_region = unavailable(METHOD, "three_dimensional_bounce_position_outside_validated_fit")
    if shot_anchored and 25 <= fps <= 60 and fit.peak_height_sigma_m is not None:
        time_region = centered_interval(time, FLIGHT_CONTACT_TIME_K * crossing.time_sigma_s,
                                        METHOD, SYNTHETIC_FLIGHT, lower=0.)
        rms = (court.geometric_rms_at(frame, crossing.position_m) if calibration.source == "geometric"
               else segment.inlier_rms_px)
        if rms is None:
            position_region = unavailable(METHOD, "local_court_error_unavailable")
        else:
            effective = crossing.covariance_m2 + max(rms**2 / 2, court_sigma**2) * jacobian @ jacobian.T
            position_region = ellipse(effective, FLIGHT_CONTACT_POSITION_K, METHOD, SYNTHETIC_FLIGHT)
    return frame, BounceTrajectory(
        position_m=(x, y), time_s=time, covariance_m2=tuple(map(tuple, covariance)),
        evidence=Evidence(method=METHOD, model=MODEL, confidence=float(confidence)),
        time_uncertainty=time_region, position_uncertainty=position_region,
    )


def _new_bounce(frame: float, estimate: BounceTrajectory, court: CourtTrack) -> Bounce | None:
    calibration = court.calibration_at(frame)
    pixel = calibration.unproject(estimate.position_m) if calibration is not None else None
    if pixel is None or court.calibration_at(round(frame)) is None:
        return None
    return Bounce(
        frame=round(frame), time_s=estimate.time_s, position_px=pixel, court_position_m=estimate.position_m,
        line_call=None, method=METHOD, confidence=estimate.evidence.confidence,
        event_evidence=estimate.evidence, trajectory=estimate,
    )


def _fitted_hitter(
    shot: Shot, fit: FlightFit, players: Sequence[PlayerObservation],
) -> Shot:
    if shot.player_id is not None or fit.reason is not None or fit.start_m is None:
        return shot
    nearby = [(dist(fit.start_m[:2], player.foot_m), player) for player in players
              if player.foot_m is not None and
              (shot.hitter_side is None or (player.foot_m[1] >= NET_Y_M) == (shot.hitter_side == "near"))]
    distance, player = min(nearby, default=(float("inf"), None), key=lambda item: item[0])
    if player is None or distance > MAX_HITTER_DISTANCE_M:
        return shot
    return shot.model_copy(update={
        "player_id": player.rally_player_id,
        "hitter_evidence": HitterEvidence(method=METHOD, model=MODEL, distance_m=distance,
                                          original_track_id=player.track_id),
    })


def _ground_radius(
    court: CourtTrack, frame: float, pixel: Point, ground: Point, axes: np.ndarray, image_size: tuple[int, int],
) -> float:
    calibration = court.calibration_at(frame)
    segment = court.segment_at(frame)
    if calibration is None or segment is None or segment.tracking_gap:
        return float("inf")
    # Geometric court tracking records independent line alignment in lieu of
    # landmark RMS. Use the worse available repeatability estimate.
    key = min(segment.keyframes, key=lambda key: abs(key.frame - frame))
    court_sigma = max(image_size[0] / 1280, (segment.inlier_rms_px or 0.) / np.sqrt(2),
                      key.alignment.median_px if key.alignment is not None else 0.)
    jac = homography_jacobian(calibration.image_to_court, pixel, ground)
    return float(INTERVAL_K * np.linalg.norm(jac * np.hypot(axes, court_sigma), ord=2))


def _average_to_bounce(
    shot: Shot, bounce: Bounce | None, player: PlayerObservation | None, points: Sequence[BallPoint | None],
    court: CourtTrack, cameras: CourtCameras, fps: float | None, image_size: tuple[int, int],
    sigma_calibration: BallSigmaCalibration | None, stop: int,
) -> tuple[float | None, tuple[float, float] | None, Evidence]:
    def unavailable(reason):
        return None, None, Evidence(method=AVERAGE_METHOD, reason=reason)

    if fps is None:
        return unavailable("fps_unknown")
    if bounce is None:
        return unavailable("bounce_unavailable")
    duration = (bounce.frame - shot.frame) / fps
    timing = 2 / fps  # Allow the endpoint errors to differ by up to two frames.
    if duration <= timing:
        return unavailable("event_timing_uncertain")
    hit_calibration = court.calibration_at(shot.frame)
    if hit_calibration is None:
        return unavailable("court_untracked")
    if hit_calibration.support_polygon_px is not None:
        return unavailable("partial_court_support")
    if player is not None and player.foot_m is not None:
        contact_source = "tracked_feet"
        foot = np.asarray(player.foot_m)
        contact_rays = [(foot, foot)]
        pixel = hit_calibration.unproject(player.foot_m)
        if pixel is None:
            return unavailable("contact_position_unavailable")
        axes = np.asarray(image_size) / (1280, 720)
        contact_radius = .50 + _ground_radius(court, shot.frame, pixel, player.foot_m, axes, image_size)
    else:
        contact_source = "contact_height_ray"
        point = points[shot.frame]
        camera = cameras.at(shot.frame)
        if camera is None or point is None or point.interpolated:
            return unavailable("contact_position_unavailable")
        ground = hit_calibration.project(point.xy)
        if ground is None:
            return unavailable("contact_position_unavailable")
        views = [camera]
        if camera.focal_from_prior:
            views.extend(recover_camera(hit_calibration.court_to_image, image_size, focal_prior_px=focal * image_size[0])
                         for focal in (.35, 8.))
        contact_rays = []
        for view in views:
            if view is None:
                return unavailable("contact_position_unavailable")
            near, far = (view.ground_at_height(point.xy, h) for h in CONTACT_HEIGHT_M)
            if near is None or far is None:
                return unavailable("contact_position_unavailable")
            contact_rays.append((near, far))
        plane_error = max(view.plane_rms_px for view in views)
        axes = np.hypot(detection_sigma(point, image_size, sigma_calibration), plane_error / np.sqrt(2))
        contact_radius = _ground_radius(court, shot.frame, point.xy, ground, axes, image_size)

    if bounce.trajectory is not None:
        position = bounce.trajectory.position_m
        covariance = np.asarray(bounce.trajectory.covariance_m2)
        bounce_radius = INTERVAL_K * np.sqrt(max(0., np.linalg.eigvalsh(covariance)[-1]))
        at = bounce.trajectory.time_s * fps
        segment = court.segment_at(at)
        # The fitted crossing already carries landmark RMS when available.
        if segment is not None and segment.inlier_rms_px is None:
            calibration = court.calibration_at(at)
            pixel = calibration.unproject(position) if calibration is not None else None
            if pixel is None:
                return unavailable("court_untracked")
            court_radius = _ground_radius(court, at, pixel, position, np.zeros(2), image_size)
            bounce_radius = hypot(bounce_radius, court_radius)
    else:
        point = points[bounce.frame]
        if point is None or point.interpolated:
            return unavailable("bounce_position_unavailable")
        loc = localize_bounce(points, bounce.frame, bounce.position_px, start=shot.frame + 1, stop=stop,
                              pixel_scale=image_size[0] / 1280,
                              observation_sigma=lambda p: tuple(detection_sigma(p, image_size, sigma_calibration)))
        at = bounce.frame + loc.offset_frames
        calibration = court.calibration_at(at)
        position = calibration.project(loc.xy) if calibration is not None else None
        if position is None or not plausible_bounce(BallPoint(loc.xy, None), calibration):
            return unavailable("bounce_position_unavailable")
        axes = detection_sigma(point, image_size, sigma_calibration)
        if loc.covariance_px is not None:
            # Bound the largest image-plane uncertainty, including correlated axes.
            axes = np.maximum(axes, np.sqrt(max(0., np.linalg.eigvalsh(loc.covariance_px)[-1])))
        bounce_radius = _ground_radius(court, at, loc.xy, position, axes, image_size)

    radius = contact_radius + bounce_radius
    if not np.isfinite(radius):
        return unavailable("court_untracked")
    # The distance to a point along the height ray is convex. Test the
    # interior minimizer as well as the two ends of the contact band.
    lo_height, hi_height = CONTACT_HEIGHT_M
    low_distance, high_distance = float("inf"), 0.
    for near, far in contact_rays:
        offset = np.r_[near - position, lo_height]
        delta = np.r_[far - near, hi_height - lo_height]
        fraction = float(np.clip(-(offset @ delta) / (delta @ delta), 0., 1.))
        # Reverse triangle inequality bounds the effect of the horizontal
        # error disk on the shortest chord.
        shortest = max(0., np.linalg.norm(offset + fraction * delta) - radius)
        longest = max(hypot(np.linalg.norm(near - position) + radius, lo_height),
                      hypot(np.linalg.norm(far - position) + radius, hi_height))
        low_distance, high_distance = min(low_distance, shortest), max(high_distance, longest)
    low, high = 3.6 * low_distance / (duration + timing), 3.6 * high_distance / (duration - timing)
    midpoint = (low + high) / 2
    if high - low > .20 * midpoint:
        return unavailable("range_too_wide")
    return midpoint, (low, high), Evidence(method=AVERAGE_METHOD, model=contact_source)


def _candidate_rows(points, candidate_peaks, image_size):
    rows = []
    tolerance = 1.5 * image_size[0] / 1280
    for i, point in enumerate(points):
        peaks = (candidate_peaks[i] or ())[:3] if candidate_peaks is not None else ()
        row = [point] if point is not None and not point.interpolated else []
        for peak in peaks:
            if not peak.interpolated and all(dist(peak.xy, previous.xy) > tolerance for previous in row):
                row.append(peak)
        # A cached track can come from an older detector. Preserve every
        # top-three raw peak if its chosen point disagrees with all of them.
        rows.append(row[-3:])
    return rows


def _fit_observations(observations, frame, fps, cameras, image_size, calibration, options, **kwargs):
    return fit_flight(
        np.asarray([(index - frame) / fps for index, _ in observations]),
        np.asarray([point.xy for _, point in observations]),
        [cameras.at(index) for index, _ in observations],
        np.asarray([detection_sigma(point, image_size, calibration) for _, point in observations]),
        **{**options, "reject_outliers": False}, **kwargs,
    )


def _associated_flight(
    rows, resting, first, stop, shot, cameras, fps, image_size, calibration, options, learned=None,
):
    hit_camera = cameras.at(first)
    if hit_camera is None:
        return None
    observations, projections, axes, groups = [], [], [], []
    for frame in range(first, stop):
        camera = cameras.at(frame)
        if camera is None:
            continue
        group = []
        for point in rows[frame]:
            if point in resting[frame]:
                continue
            group.append(len(observations))
            observations.append((frame, point))
            projections.append(camera.projection)
            axes.append(np.hypot(detection_sigma(point, image_size, calibration),
                                  camera.plane_rms_px / np.sqrt(2)))
        if group:
            groups.append(np.array(group))
    if not observations:
        return None
    data = ArcObservations(np.asarray([(frame - first) / fps for frame, _ in observations]),
                           np.asarray([point.xy for _, point in observations]), np.asarray(axes),
                           np.asarray(projections))

    def fit_incoming(indices):
        return _fit_observations([observations[i] for i in indices], first, fps, cameras, image_size,
                                 calibration, options, allow_rebound=False, crossing_slack_s=min(.17, 4 / fps),
                                 measure_chord=True)

    original = shot.position_px
    # If the decoded marker belongs to a court-stationary ball, a different
    # measured peak may anchor the unchanged hit frame. Require an actual
    # alternate peak at contact instead of trusting an extrapolated launch.
    fixed = any(dist(point.xy, original) <= 3. * image_size[0] / 1280 for point in resting[first])
    anchors = [p.xy for p in rows[first] if p not in resting[first]] if fixed else [original]
    if not anchors:
        return None
    result = associate_arc(
        data, groups, np.asarray(anchors), hit_camera.projection, image_size=image_size, hitter=options["hitter_m"],
        side=shot.hitter_side, frame_period=1 / fps, fit_incoming=fit_incoming,
    )
    if result is None:
        return None
    fit, indices = result
    selected = [observations[i] for i in indices]
    if fit.arc is None:
        return fit, selected
    if learned is not None and fit.reason is not None:
        # An independently observed landing can close a camera gap. Add its
        # actual detection and require the complete arc to explain that pixel
        # as well as every incoming inlier.
        landing_frame = learned.frame
        match = next((p for p in rows[landing_frame] if p not in resting[landing_frame]
                      and dist(p.xy, learned.position_px) <= 4. * image_size[0] / 1280), None)
        landing_s = (landing_frame - first) / fps
        if match is not None and landing_frame >= selected[-1][0]:
            support = [(i, p) for i, p in selected if i < landing_frame] + [(landing_frame, match)]
            anchored = _fit_observations(
                support, first, fps, cameras, image_size, calibration, options,
                allow_rebound=False, learned_bounce_s=landing_s, anchor_ground=True, measure_chord=True,
            )
            if (anchored.crossing is not None and anchored.arc is not None
                    and _ground_agrees(anchored, shot.hitter_side)
                    and len(_flight_inliers(anchored, support, first, fps, cameras, image_size, calibration)[0])
                    == len(support)):
                fit, selected = anchored, support
                indices = np.array([lookup for lookup, (i, p) in enumerate(observations) if (i, p) in support])
    if fit.crossing is None:
        return fit, selected
    # Seed the rebound at the incoming ground crossing. Later peaks have
    # to follow its change in vertical velocity, not merely fall after it.
    incoming_time = fit.crossing.time_s
    at, velocity = state(fit.arc.params, np.asarray(incoming_time), False, fit.arc.steps)
    after = np.flatnonzero((data.times > incoming_time) & (data.times <= incoming_time + .45))
    if len(after) < 3:
        return fit, selected
    remaining = data.times[after] - incoming_time
    seeds = [(h, h, -v) for h in (.55, .70, .85, 1.) for v in (.45, .60, .75, .90)]
    xyz = integrate(at, velocity * np.asarray(seeds)[:, None, :], remaining, steps=3)[0]
    pixels, depths = project(data.projections[after], xyz)
    errors = np.linalg.norm((pixels - data.pixels[after]) / data.sigma[after], axis=-1)
    errors = np.where((depths > .1) & (xyz[..., 2] >= -.09), errors, np.inf)
    rebound_groups = {}
    for col, index in enumerate(after):
        rebound_groups.setdefault(observations[index][0], []).append(col)
    proposals = {}
    for error in errors:
        best = [min(group, key=lambda col: error[col]) for group in rebound_groups.values()]
        match = [after[col] for col in best if error[col] <= INLIER_SIGMAS]
        if (len(match) >= 3 and data.times[match[0]] - incoming_time <= 2 / fps
                and np.max(np.diff(data.times[match])) <= .12):
            proposals[tuple(match)] = float(np.mean([error[col] for col in best if after[col] in match]))

    incoming = indices[data.times[indices] <= incoming_time]
    for match in sorted(proposals, key=lambda match: (-len(match), proposals[match]))[:3]:
        combined = sorted([*incoming, *match])
        support = [observations[i] for i in combined]
        joint = _fit_observations(support, first, fps, cameras, image_size, calibration, options,
                                  allow_rebound=True, bound_rebound=True, learned_bounce_s=incoming_time,
                                  measure_chord=True)
        if joint.arc is None or not joint.arc.bounced or joint.crossing is None:
            continue
        pre, post = _flight_inliers(joint, support, first, fps, cameras, image_size, calibration)
        if len(pre) >= len(incoming) - 1 and len(post) >= 3 and len(pre) + len(post) == len(support):
            return joint, support
    return fit, selected


def _ground_agrees(fit, side):
    return (side is None or
            ((fit.start_m[1] >= NET_Y_M) == (side == "near")
             and (fit.crossing.position_m[1] < NET_Y_M) == (side == "near")
             and fit.crossing.net_clearance_m is not None and fit.crossing.net_clearance_m >= 0.))


def _flight_inliers(fit, observations, frame, fps, cameras, image_size, sigma_calibration):
    incoming, rebound = [], []
    observed = [(i, p, camera) for i, p in observations if (camera := cameras.at(i)) is not None]
    if not observed:
        return incoming, rebound
    times = np.asarray([(i - frame) / fps for i, _, _ in observed])
    projected, depth = project(np.stack([camera.projection for _, _, camera in observed]), fit.arc.positions(times))
    # The early launch window is intentionally a prefix; avoid labeling
    # extrapolated detections from later frames as fit support.
    end = fit.last_s + 1e-8
    for (i, point, camera), prediction, z, t in zip(observed, projected, depth, times, strict=True):
        if t < fit.first_s - 1e-8 or t > end or z <= .1:
            continue
        axes = np.hypot(detection_sigma(point, image_size, sigma_calibration), camera.plane_rms_px / np.sqrt(2))
        if np.linalg.norm((prediction - point.xy) / axes) <= INLIER_SIGMAS:
            reentered = fit.arc.bounced and t > fit.arc.params[5]
            (rebound if reentered else incoming).append(FlightInlier(frame=i, position_px=point.xy))
    return incoming, rebound


def _spin_rebound(observations, frame, fps, cameras, image_size, sigma_calibration):
    """Localize the kink from both image-space legs to supply a ground anchor."""
    if not observations or observations[-1][0] - frame < max(12, round(.4 * fps)):
        return None
    track = [None] * (observations[-1][0] - frame + 1)
    for index, point in observations:
        track[index - frame] = point
    proposals = detect_bounces(track, frame_height=image_size[1], fps=fps)
    scale = image_size[0] / 1280
    anchors = []
    for proposal in proposals:
        i = proposal.frame
        location = localize_bounce(track, i, track[i].xy, pixel_scale=scale,
                                   observation_sigma=lambda p: tuple(detection_sigma(p, image_size, sigma_calibration)))
        if location.reason is not None:
            continue
        at = i + location.offset_frames
        camera = cameras.at(frame + at)
        if camera is None or camera.focal_from_prior or camera.plane_rms_px > 3 * scale:
            continue
        sigma = hypot(4 * scale, camera.plane_rms_px, np.sqrt(np.linalg.eigvalsh(location.covariance_px)[-1]))
        anchors.append(SpinBounce(at / fps, location.xy, camera, sigma))
    return anchors[0] if len(anchors) == 1 else None


def _nearby_learned_bounce(bounce, observations):
    return (bounce is not None and bounce.method == "learned" and observations
            and observations[0][0] < bounce.frame <= observations[-1][0] + 1)


def _learned_spin_bounce(observations, frame, fps, cameras, image_size, bounce):
    if (_nearby_learned_bounce(bounce, observations)
            and (camera := cameras.at(bounce.frame)) is not None and not camera.focal_from_prior):
        scale = image_size[0] / 1280
        nearby = min((dist(bounce.position_px, point.xy) / (1 + abs(i - bounce.frame))
                      for i, point in observations if abs(i - bounce.frame) <= 2), default=np.inf)
        if nearby <= 20 * scale and camera.plane_rms_px <= 3 * scale:
            at = bounce.frame if bounce.time_s is None else np.clip(bounce.time_s * fps, bounce.frame - 1, bounce.frame + 1)
            return SpinBounce((at - frame) / fps, bounce.position_px, camera, hypot(4 * scale, camera.plane_rms_px))
    return None


def _shot_spin(fit, observations, frame, fps, cameras, image_size, sigma_calibration, options, bounce):
    if fps is None or fit.reason == "ambiguous_association":
        return withhold_spin(fit.reason)
    anchored = _nearby_learned_bounce(bounce, observations)
    anchor = _learned_spin_bounce(observations, frame, fps, cameras, image_size, bounce)
    if not anchored:
        anchor = _spin_rebound(observations, frame, fps, cameras, image_size, sigma_calibration)
    start = None
    first, last = 0., np.inf
    if fit.arc is not None:
        first, last = fit.first_s - 1e-8, fit.last_s + 1e-8
        arc = fit.arc
        position, velocity = state(arc.params, 0., arc.bounced, arc.steps)
        start = np.r_[position, velocity]
        if arc.bounced and not anchored and anchor is None:
            last = min(last, arc.params[5] - .5 / fps)
    elif not anchored and anchor is None:
        return withhold_spin(fit.reason or "spin_incoming_unavailable")
    if anchored:
        last = min(last, (bounce.frame - frame - .5) / fps)
    elif anchor is not None:
        last = min(last, anchor.time_s - .5 / fps)
    if anchor is not None and last < anchor.time_s - .125:
        anchor = None
    rows = [(i, point, camera) for i, point in observations
            if first <= (i - frame) / fps <= last and (camera := cameras.at(i)) is not None]
    return fit_spin(
        np.asarray([(i - frame) / fps for i, _, _ in rows]),
        np.asarray([point.xy for _, point, _ in rows]), [camera for _, _, camera in rows],
        np.asarray([detection_sigma(point, image_size, sigma_calibration) for _, point, _ in rows]),
        image_size=image_size, frame_period_s=1 / fps, start_state=start, bounce=anchor,
        hitter_m=options["hitter_m"], contact_height_band_m=options["contact_height_band_m"],
    )


@dataclass(frozen=True)
class _ShotContext:
    """Inputs shared by every shot fit. A fit reads landings only after its own hit."""

    points: Sequence[BallPoint | None]
    shots: Sequence[Shot]
    landings: dict[int, Bounce]
    learned_frames: list[int]
    cameras: CourtCameras
    resting: list[bool]
    rows: list[list[BallPoint]]
    has_peaks: bool
    peak_resting: list[bool]
    players: dict[int, list[PlayerObservation]]
    fps: float | None
    image_size: tuple[int, int]
    camera_cuts: Sequence[int]
    gap_s: float
    sigma_calibration: BallSigmaCalibration | None
    estimate_spin: bool
    kind: CourtKind


@dataclass(frozen=True)
class _ShotFit:
    stop: int
    adjacent: list[int]
    bounce_frame: int | None
    last_observed: int
    speed_method: str
    resting_detections: int
    before: int
    incoming_inliers: list
    rebound_inliers: list
    associated: bool
    spin_fields: dict
    speed: float | None
    speed_range: tuple[float, float] | None
    speed_model: str
    fit: FlightFit


def _fit_shot(job: tuple[_ShotContext, int]) -> _ShotFit:
    """Fit one stroke's flight. Runs in a helper process when one is available."""
    context, index = job
    (points, shots, landings, learned_frames, cameras, resting, rows, has_peaks, peak_resting, players, fps,
     image_size, camera_cuts, gap_s, sigma_calibration, estimate_spin, kind) = (
        getattr(context, field.name) for field in fields(context))
    shot = shots[index]
    frame = shot.frame
    cut_index = bisect_right(camera_cuts, frame)
    stop = camera_cuts[cut_index] if cut_index < len(camera_cuts) else len(points)
    if index + 1 < len(shots):
        stop = min(stop, shots[index + 1].frame)
    next_index = bisect_right(learned_frames, frame)
    adjacent = [i for i in learned_frames[next_index:next_index + 2] if i < stop]
    bounce_frame = adjacent[0] if adjacent else None
    roster = players.get(frame, [])
    player = next((p for p in roster if p.rally_player_id == shot.player_id and
                   (shot.hitter_evidence is None or p.track_id == shot.hitter_evidence.original_track_id)), None)
    contact_height = CONTACT_HEIGHT_M if player is not None else HEIGHT_BOUNDS
    last_observed = frame
    speed_method = METHOD
    resting_detections = 0
    before = 0
    incoming_inliers, rebound_inliers = [], []
    associated = False
    spin_fields = withhold_spin("fps_unknown") if estimate_spin else {}
    speed, speed_range, speed_model = None, None, MODEL
    if fps is None:
        fit = FlightFit("fps_unknown", 0, 0.)
    else:
        stop = min(stop, frame + int(MAX_FLIGHT_S * fps) + 1)
        legacy_stop = min(stop, adjacent[1]) if len(adjacent) > 1 else stop
        before = sum(len(row) for row in rows[frame:stop])
        observations = []
        previous = frame
        for i in range(frame, legacy_stop):
            point = points[i]
            if i - previous > max(1, round(gap_s * fps)):
                break
            if resting[i]:
                resting_detections += 1
                continue
            if point is not None and not point.interpolated:
                observations.append((i, point))
                previous = i
        times = np.asarray([(i - frame) / fps for i, _ in observations])
        pixels = np.asarray([point.xy for _, point in observations])
        sigma = np.asarray([detection_sigma(point, image_size, sigma_calibration) for _, point in observations])
        tracked = [cameras.at(i) for i, _ in observations]
        if (bounce_frame is not None and not resting[bounce_frame]
                and (not observations or bounce_frame > observations[-1][0] + 1)):
            bounce_frame = None
        if observations:
            last_observed = observations[-1][0]
        hint = (bounce_frame - frame) / fps if bounce_frame is not None and not resting[bounce_frame] else None
        options = dict(image_size=image_size, hitter_m=player.foot_m if player else None,
                       frame_period_s=1 / fps,
                       contact_height_band_m=contact_height, reject_outliers=hint is not None)
        fit = fit_flight(times, pixels, tracked, sigma, learned_bounce_s=hint, bound_rebound=True, **options)
        if hint is not None and fit.reason is not None:
            # An observed second leg can disambiguate launch, but noisy
            # rebound footage must not disqualify the incoming flight.
            anchor = any(i == bounce_frame and camera is not None
                         for (i, _), camera in zip(observations, tracked, strict=True))
            end = int(np.searchsorted(times, hint, side="right" if anchor else "left"))
            incoming = fit_flight(times[:end], pixels[:end], tracked[:end], sigma[:end],
                                  allow_rebound=False, anchor_ground=anchor, learned_bounce_s=hint, **options)
            crossing = incoming.crossing
            if (incoming.reason in (None, "ambiguous_depth") and
                    (crossing is None or abs(crossing.time_s - hint) <= min(.10, max(.045, 2 / fps)))):
                fit = incoming
            elif (incoming.reason == "fit_residual" and fit.reason == "fit_residual"
                  and incoming.rms_px is not None and (fit.rms_px is None or incoming.rms_px < fit.rms_px)):
                fit = incoming
            if (fit.reason == "fit_residual" and hint >= 1.2
                    and (early := _fit_launch_window(times, pixels, tracked, sigma, **options)) is not None):
                fit, speed_method = early, "trajectory_3d_launch_window"
        # Keep an already supported single-track fit. An incoherent
        # tracked shot or competing heatmap peaks requires association.
        multi_peak = has_peaks and any(len(row) > 1 for row in rows[frame:stop])
        retry = shot.hitter_side is not None and fit.reason in ("fit_residual", "too_few_detections")
        if multi_peak or retry:
            result = _associated_flight(
                rows, peak_resting, frame, stop, shot, cameras, fps, image_size,
                sigma_calibration, options,
                learned=landings.get(bounce_frame) if hint is not None else None,
            )
            if result is not None:
                consensus, selected = result
                if consensus.reason == "ambiguous_association":
                    fit, speed_method = consensus, "trajectory_3d_associated"
                elif (fit.reason is not None or multi_peak) and (
                        fit.speed_kmh is None
                        or (consensus.speed_kmh is not None and consensus.detections >= fit.detections)):
                    fit, observations = consensus, selected
                    resting_detections = sum(len(row) for row in peak_resting[frame:stop])
                    speed_method = "trajectory_3d_associated"
                    last_observed = observations[-1][0]
                    associated = True
        if fit.reason == "ambiguous_depth" and shot.hitter_side is not None and fit.arc is not None:
            # Run the depth profile only on final support, never on every
            # RANSAC proposal or on the hit decoder's provisional fits.
            if not fit.arc.bounced:
                span_end = frame + round(fit.last_s * fps)
                profile_rows = [(i, p) for i, p in observations if i <= span_end]
                if profile_rows:
                    profiled = _fit_observations(
                        profile_rows, frame, fps, cameras, image_size, sigma_calibration, options,
                        allow_rebound=False, posterior_side=shot.hitter_side, landing_x_bounds=sidelines(kind),
                        learned_bounce_s=hint if not associated else None,
                        crossing_slack_s=min(.17, 4 / fps) if associated else 0., measure_chord=associated,
                        anchor_ground=not associated and hint is not None and profile_rows[-1][0] == bounce_frame,
                    )
                    if profiled.posterior and (not associated or len(_flight_inliers(
                            profiled, profile_rows, frame, fps, cameras, image_size, sigma_calibration,
                    )[0]) == profiled.detections):
                        fit, observations = profiled, profile_rows
                        speed_method = "trajectory_3d_depth_posterior"
                        last_observed = observations[-1][0]
        if fit.arc is not None:
            incoming_inliers, rebound_inliers = _flight_inliers(
                fit, observations, frame, fps, cameras, image_size, sigma_calibration,
            )
        if estimate_spin:
            spin_fields = _shot_spin(fit, observations, frame, fps, cameras, image_size, sigma_calibration,
                                     options, landings.get(bounce_frame) if hint is not None else None)
        if fit.speed_kmh is not None:
            speed, speed_range, speed_model = _launch_speed(
                fit, observations, frame, fps, cameras, image_size, sigma_calibration, options,
                landings.get(bounce_frame) if hint is not None else None,
            )
    return _ShotFit(stop, adjacent, bounce_frame, last_observed, speed_method, resting_detections, before,
                    incoming_inliers, rebound_inliers, associated, spin_fields, speed, speed_range, speed_model, fit)


def fit_shots(
    points: Sequence[BallPoint | None], shots: Sequence[Shot], bounces: Sequence[Bounce],
    players: dict[int, list[PlayerObservation]], court: CourtTrack, *, fps: float | None,
    image_size: tuple[int, int], camera_cuts: Sequence[int], kind: CourtKind, gap_s: float,
    sigma_calibration: BallSigmaCalibration | None = None,
    candidate_peaks: Sequence[Sequence[BallPoint] | None] | None = None,
    estimate_spin: bool = True,
) -> tuple[list[Shot], list[Bounce]]:
    """Fit each observed stroke, terminating at the next hit, cut or track gap."""
    results = []
    landings = {bounce.frame: bounce for bounce in bounces}
    learned_frames = sorted(landings)
    cameras = CourtCameras(court, image_size)
    resting = resting_candidates(
        [[point] if point is not None else [] for point in points], frame_width=image_size[0],
        calibration_at=court.calibration_at,
    )
    rows = _candidate_rows(points, candidate_peaks, image_size)
    has_peaks = candidate_peaks is not None and any(candidate_peaks)
    peak_resting = resting_candidates(
        rows, frame_width=image_size[0], calibration_at=court.calibration_at,
    ) if has_peaks else resting
    # The context holds the live landings, which the loop below updates.
    context = _ShotContext(points, shots, landings, learned_frames, cameras, resting, rows, has_peaks,
                           peak_resting, players, fps, image_size, camera_cuts, gap_s, sigma_calibration,
                           estimate_spin, kind)
    jobs = [(context, index) for index in range(len(shots))]
    # A fit reads landings only after its own hit, and the loop changes them only
    # before the next hit. With strictly ordered hits, fitting every shot before
    # the loop reads the same landings, so the fits can run in parallel.
    if all(a.frame < b.frame for a, b in pairwise(shots)):
        fitted = iter(process_pool.map_ordered(_fit_shot, jobs))
    else:
        fitted = map(_fit_shot, jobs)
    for shot, shot_fit in zip(shots, fitted, strict=True):
        frame = shot.frame
        (stop, adjacent, bounce_frame, last_observed, speed_method, resting_detections, before, incoming_inliers,
         rebound_inliers, associated, spin_fields, speed, speed_range, speed_model, fit) = (
            getattr(shot_fit, field.name) for field in fields(shot_fit))
        roster = players.get(frame, [])
        player = next((p for p in roster if p.rally_player_id == shot.player_id and
                       (shot.hitter_evidence is None or p.track_id == shot.hitter_evidence.original_track_id)), None)
        contact_height = CONTACT_HEIGHT_M if player is not None else HEIGHT_BOUNDS
        review = None
        shot = _fitted_hitter(shot, fit, roster)
        landing = None
        if fit.crossing is not None and fps is not None:
            measured = _ground_measurement(fit.crossing, frame, fit, court, fps, kind, shot_anchored=True)
            if measured is not None:
                subframe, landing = measured
                # Reconcile only nearby events. A candidate can be a separate
                # missed first bounce even when a later bounce was observed.
                tolerance = max(2., .065 * fps)
                match = min((i for i in adjacent if abs(i - subframe) <= tolerance),
                            key=lambda i: abs(i - subframe), default=None)
                if match is not None and associated:
                    # A learned event can refer to a second ball. Reconcile
                    # only if its source pixel is consistent with this arc.
                    pixel = court.calibration_at(subframe).unproject(landing.position_m)
                    if pixel is None or dist(pixel, landings[match].position_px) > 12. * image_size[0] / 1280:
                        match = None
                if match is not None:
                    landings[match] = landings[match].model_copy(update={"trajectory": landing})
                    bounce_frame = match
                elif (fit.crossing.observed_rebound or abs(subframe - last_observed)
                      <= (min(.17 * fps, 4.) if associated else .75)):
                    rounded = round(subframe)
                    duplicate = any(abs(i - rounded) <= tolerance for i in landings)
                    if (frame < rounded < stop and not duplicate
                            and (bounce := _new_bounce(subframe, landing, court)) is not None):
                        landings[rounded] = bounce
                        bounce_frame = rounded
        if player is None and shot.hitter_evidence is not None:
            player = next((p for p in roster if p.track_id == shot.hitter_evidence.original_track_id), None)
        bounce = landings.get(bounce_frame)
        if associated and bounce is not None and bounce.trajectory is None:
            # Keep separately decoded events in the match timeline, but
            # don't use another ball's landing in this shot's speed.
            bounce, bounce_frame = None, None
        if fit.reason == "ambiguous_association":
            average, average_range = None, None
            average_evidence = Evidence(method=AVERAGE_METHOD, reason=fit.reason)
        elif bounce is not None and resting[bounce.frame] and bounce.trajectory is None:
            average, average_range = None, None
            average_evidence = Evidence(method=AVERAGE_METHOD, reason="bounce_stationary")
        else:
            average, average_range, average_evidence = _average_to_bounce(
                shot, bounce, player, points, court, cameras, fps, image_size, sigma_calibration, stop,
            )
        if (landing is not None and bounce is not None and bounce.trajectory is landing
                and fit.chord_range_kmh is not None and average is None):
            average_range = fit.chord_range_kmh
            average = sum(average_range) / 2
            average_evidence = Evidence(method=AVERAGE_METHOD, model=METHOD)
        if fps is not None and fit.arc is not None and (fit.speed_kmh is not None or average is not None):
            provisional_ground = frame + fit.crossing.time_s * fps if fit.crossing is not None else None
            end_frame = bounce_frame
            if end_frame is None:
                end_frame = round(provisional_ground) if provisional_ground is not None else last_observed
            review_stop = min(stop - 1, end_frame)
            if review_stop >= frame:
                path = fit.arc.positions(np.arange(review_stop - frame + 1) / fps)
                review = FlightReview(
                    first_frame=frame, path_m=path.tolist(), incoming=incoming_inliers, rebound=rebound_inliers,
                    fitted_through_frame=frame + round(fit.last_s * fps), predicted_ground_frame=provisional_ground,
                )
        results.append(shot.model_copy(update={**spin_fields, "speed_kmh": speed, "speed": ShotSpeed(
            kind="launch", range_kmh=speed_range, contact_ground_m=fit.start_m[:2] if fit.start_m else None,
            contact_height_m=fit.start_m[2] if fit.start_m else None, bounce_frame=bounce_frame,
            contact_height_band_m=contact_height if player is not None else None,
            average_to_bounce_kmh=average, average_to_bounce_range_kmh=average_range,
            average_to_bounce_evidence=average_evidence,
            bounce_position_m=(bounce.trajectory.position_m if bounce is not None and bounce.trajectory else None),
            bounce_position_uncertainty=(bounce.trajectory.position_uncertainty
                                         if bounce is not None and bounce.trajectory is not None else None),
            net_clearance_m=fit.net_clearance_m,
            net_clearance_uncertainty=flight_height_uncertainty(
                fit.net_clearance_m, fit.net_clearance_sigma_m, "net", fps),
            peak_height_m=fit.peak_height_m,
            peak_height_uncertainty=flight_height_uncertainty(fit.peak_height_m, fit.peak_height_sigma_m, "peak", fps),
            speed_uncertainty=(interval(speed_range, speed_model, SYNTHETIC_FLIGHT)
                               if speed_range is not None and speed_model in (CALIBRATED_SPEED_MODEL, MAGNUS_SPEED_MODEL)
                               else unavailable(speed_method, "launch_speed_interval_coverage_unmeasured")
                               if speed is not None else None),
            detections=fit.detections, detections_before=before, associated_inliers=len(incoming_inliers),
            rebound_inliers=len(rebound_inliers), flight_review=review, untracked_detections=fit.untracked_detections,
            outlier_detections=fit.outlier_detections, resting_detections=resting_detections,
            span_s=fit.span_s, reprojection_rms_px=fit.rms_px,
            scaled_reprojection_rms_px=fit.scaled_rms_px,
            evidence=Evidence(method=speed_method, model=speed_model, reason=fit.reason),
        )}))
    return results, sorted(landings.values(), key=lambda bounce: bounce.frame)


def recover_bounces(
    points: Sequence[BallPoint | None], shots: Sequence[Shot], bounces: Sequence[Bounce],
    court: CourtTrack, *, fps: float | None, image_size: tuple[int, int],
    camera_cuts: Sequence[int], kind: CourtKind, sigma_calibration: BallSigmaCalibration | None,
) -> list[Bounce]:
    """Verify sharp image kinks with a local 3D rebound when no measured hit covers them."""
    if fps is None:
        return list(bounces)
    cameras = CourtCameras(court, image_size)
    landings = {bounce.frame: bounce for bounce in bounces}
    boundaries = sorted(set(camera_cuts) | {shot.frame for shot in shots} | landings.keys())
    tolerance = max(2, round(.065 * fps))
    window = max(4, round(.38 * fps))
    for proposal in detect_bounces(points, frame_height=image_size[1], fps=fps):
        frame = proposal.frame
        index = bisect_right(boundaries, frame)
        lower = boundaries[index - 1] if index else -1
        upper = boundaries[index] if index < len(boundaries) else len(points)
        if min(frame - lower, upper - frame) <= tolerance and (lower >= 0 or upper < len(points)):
            continue
        if any(abs(event - frame) <= tolerance for event in landings):
            continue
        first, last = max(lower + 1, frame - window, 0), min(upper, frame + window + 1)
        observations = [(i, p) for i in range(first, last)
                        if (p := points[i]) is not None and not p.interpolated]
        if not observations:
            continue
        indices, detected = zip(*observations)
        if max(np.diff(indices), default=0) > max(2, round(.17 * fps)):
            continue
        start = indices[0]
        fit = fit_flight(
            (np.asarray(indices) - start) / fps, np.asarray([p.xy for p in detected]),
            [cameras.at(i) for i in indices], np.asarray([detection_sigma(p, image_size, sigma_calibration)
                                                          for p in detected]),
            image_size=image_size, learned_bounce_s=(frame - start) / fps, frame_period_s=1 / fps,
        )
        if fit.crossing is None or not fit.crossing.observed_rebound:
            continue
        measured = _ground_measurement(fit.crossing, start, fit, court, fps, kind)
        if measured is None:
            continue
        subframe, estimate = measured
        if abs(subframe - frame) <= tolerance and (bounce := _new_bounce(subframe, estimate, court)) is not None:
            landings[bounce.frame] = bounce
    return sorted(landings.values(), key=lambda bounce: bounce.frame)
