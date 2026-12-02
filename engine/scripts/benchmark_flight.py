"""Replay the 3D flight stage on simulated 869 shots and held-out TrackNet clips."""

import argparse
from collections import Counter
from dataclasses import replace
from math import dist
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.integrate import solve_ivp

from tennis_engine.accuracy import court_benchmark
from tennis_engine.analysis import AnalysisConfig, analyze
from tennis_engine.ball import BallPoint
from tennis_engine.bounce import localize_bounce
from tennis_engine.camera import CourtCameras
from tennis_engine.court import (
    COURT_KEYPOINTS, LENGTH_M, NET_Y_M, calibrate, calibrate_landmarks, project_points, sidelines,
)
from tennis_engine.court_dataset import court_label
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.dataset import DATASET_FPS, LABEL_SIZE, list_clips
from tennis_engine.events import load_event_model, predict_events
from tennis_engine.flight import GRAVITY, project
from tennis_engine.hit_decoding import HIT_THRESHOLD, decode_strokes
from tennis_engine.measurements import measure_bounce, signed_margin
from tennis_engine.peak_dataset import PeakDataset
from tennis_engine.players import (
    PLAYER_SHORT_SIDE, PLAYER_STRIDE, RALLY_CROP_STRIDE, PersonDetector, far_player_keyframes, interpolate_far_players,
    interpolate_players, player_keyframes, reusable_far_detections, sample_far_players, sample_rally_far_players,
    select_singles_players,
)
from tennis_engine.plausibility import plausible_bounce
from tennis_engine.profiling import StageTimings
from tennis_engine.schema import Analysis, Bounce, HitterEvidence, PlayerObservation, Shot
from tennis_engine.shot_flight import detection_sigma, fit_shots, recover_bounces
from tennis_engine.trajectory import clean_candidates, resting_candidates
from tennis_engine.uncertainty import BallSigmaCalibration, write_json
from tennis_engine.video import open_video


def quantiles(values):
    return {"n": len(values), "median": float(np.median(values)) if values else None,
            "p90": float(np.percentile(values, 90)) if values else None}


BOUNCE_VIEWS = {
    "baseline": (5.5, 37., 8.),
    "elevated": (-9., 37., 15.),
    "overhead": (5.8, 12.9, 27.),
}
BOUNCE_SCENARIOS = ("rally", "net_zone", "drop", "net_pass", "net_impact")


def bounce_camera(view, rng):
    """Sample a pinhole view independently of the engine camera recovery."""
    size = np.asarray(LABEL_SIZE)
    center = np.asarray(BOUNCE_VIEWS[view]) + rng.normal(0, (.5, .5, .6))
    target = np.array((5.5, NET_Y_M, 0.))
    forward = target - center
    forward /= np.linalg.norm(forward)
    right = np.array((1., 0., 0.)) - forward[0] * forward
    right /= np.linalg.norm(right)
    down = np.cross(right, forward)
    if view == "overhead":
        right, down = down, -right
    rotation = np.stack((right, down, forward))
    focal = rng.uniform(1000., 1250.)
    intrinsics = np.array(((focal, 0, size[0]/2), (0, focal, size[1]/2), (0, 0, 1)))
    camera = intrinsics @ np.column_stack((rotation, -rotation @ center))
    return camera


def bounce_case(fps, scenario, view, rng, sigma):
    """Generate a local two-arc track without using the flight fitter's integrator."""
    negative = scenario in ("net_pass", "net_impact")
    for _ in range(80):
        direction = rng.choice((-1., 1.))
        contact_y = {
            "rally": rng.choice((rng.uniform(.3, 7.), rng.uniform(16.7, 23.5))),
            "net_zone": NET_Y_M + direction * rng.uniform(.65, 2.5),
            "drop": NET_Y_M + direction * rng.uniform(.18, 2.),
            "net_pass": NET_Y_M,
            "net_impact": NET_Y_M,
        }[scenario]
        contact_z = {"net_pass": rng.uniform(1.3, 5.5), "net_impact": rng.uniform(.35, .88)}.get(scenario, 0.)
        if scenario == "drop":
            vx, vy, vz = rng.uniform(-2., 2.), rng.uniform(.8, 3.8), -rng.uniform(3., 7.5)
        elif scenario == "net_zone":
            vx, vy, vz = rng.uniform(-4., 4.), rng.uniform(2., 8.), -rng.uniform(4.5, 9.)
        else:
            vx, vy, vz = rng.uniform(-7., 7.), rng.uniform(6., 24.), -rng.uniform(3., 9.)
        if not negative and scenario != "rally":
            # A first bounce on the opposite side must be reachable above the tape.
            to_net = abs(contact_y - NET_Y_M) / vy
            if to_net < .5 and -vz * to_net - 4.905 * to_net**2 < 1.08:
                continue
        contact = np.array((rng.uniform(1.7, 9.2), contact_y, contact_z))
        incoming = np.array((vx, direction * vy, vz))
        rebound = incoming * rng.uniform((.69, .71, -.82), (.98, .97, -.50))
        if scenario == "net_pass":
            rebound = incoming
        elif scenario == "net_impact":
            rebound = incoming * (.45, -.18, .35)
        drag = rng.uniform(.004, .008)
        spin = rng.uniform((-1.3, -1.3, -2.), (1.3, 1.3, 2.))

        def acceleration(_, state):
            velocity = state[3:]
            return np.r_[velocity, GRAVITY + spin - drag * np.linalg.norm(velocity) * velocity]

        pre, post = rng.uniform(.27, .46), rng.uniform(.20, .34)
        if scenario == "net_pass":
            pre, post = .44, .42
        first = int(np.ceil(-pre * fps))
        last = int(post * fps)
        phase = rng.uniform(-.5, .5)
        samples = np.arange(first, last + 1)
        anchor_offset = int(rng.choice((-1, 0, 1), p=(.10, .80, .10)))
        if scenario == "drop" and rng.random() < .10:
            anchor_offset = int(rng.choice((-2, 2)))
        anchor = -first + anchor_offset
        times = (samples - phase) / fps
        before = times < 0
        xyz = np.empty((len(times), 3))
        for side, velocity, end in ((before, incoming, times[0]), (~before, rebound, times[-1])):
            solution = solve_ivp(acceleration, (0., end), np.r_[contact, velocity],
                                 rtol=1e-8, atol=1e-9, dense_output=True)
            xyz[side] = solution.sol(times[side])[:3].T
        camera = bounce_camera(view, rng)
        pixels, depth = project(camera, xyz)
        valid = (xyz[:, 2] >= 0) & (depth > 0) & np.all((pixels >= 4) & (pixels < np.asarray(LABEL_SIZE)-4), axis=1)
        if not valid[anchor] or np.count_nonzero(valid & before) < 4 or np.count_nonzero(valid & ~before) < 4:
            continue
        break
    else:
        raise ValueError(f"No visible {scenario} track from {view} at {fps} fps")

    # A shared 2D court calibration error and heteroscedastic detection error
    # are drawn independently. No model gets the true contact or shutter phase.
    court_rms = rng.uniform(1.4, 2.5)
    plane = camera[:, (0, 1, 3)]
    offset = rng.normal(0., court_rms / np.sqrt(2), 2)
    corners = project_points(np.asarray(COURT_KEYPOINTS[:4]), plane) + offset
    cal = replace(calibrate(corners, source="geometric"), source="manual")
    court = CourtTrack([CourtSegment(0, len(times)-1, (CourtKeyframe(0, cal),), court_rms)])
    dropout = rng.uniform(.07, .30)
    points = []
    for i, pixel in enumerate(pixels):
        if not valid[i] or (i != anchor and rng.random() < dropout):
            points.append(None)
            continue
        quality = float(rng.uniform(.51, .93))
        point = BallPoint(tuple(pixel), quality, quality=quality, residual_px=float(rng.uniform(0., 3.)))
        axes = detection_sigma(point, LABEL_SIZE, sigma)
        noise = rng.normal(0., .77 * axes)
        if rng.random() < .025:
            noise += rng.normal(0., 3. * axes)
        points.append(replace(point, xy=tuple(pixel + noise)))
    if rng.random() < .10:
        prior = next((i for i in range(anchor - 1, -1, -1) if points[i] is not None), None)
        following = next((i for i in range(anchor + 1, len(points)) if points[i] is not None), None)
        if prior is not None and following is not None:
            weight = (anchor - prior) / (following - prior)
            pixel = np.multiply(points[prior].xy, 1. - weight) + np.multiply(points[following].xy, weight)
            points[anchor] = BallPoint(tuple(pixel), None, interpolated=True)
    bounce = Bounce(frame=anchor, time_s=anchor/fps, position_px=points[anchor].xy,
                    court_position_m=None, line_call=None, method="learned")
    return court, points, bounce, contact[:2], (phase-first)/fps, (camera, xyz, pixels, valid)


def bounce_frame_reader(scene, rng):
    """Render just the frames requested by the net-evidence gate."""
    camera, xyz, pixels, valid = scene
    light = np.r_[rng.uniform(-.7, .7), rng.uniform(1.1, 2.3)]
    shadow_world = np.column_stack((xyz[:, :2] + xyz[:, 2:] * light, np.zeros(len(xyz))))
    shadow_pixels, _ = project(camera, shadow_world)
    shadow_visible = rng.random() > .15
    width, height = LABEL_SIZE

    def render(indices):
        gray = rng.normal(90., 2., (height, width)).clip(0, 255).astype(np.uint8)
        corners = project_points(np.asarray(COURT_KEYPOINTS[:4]), camera[:, (0, 1, 3)])
        cv2.polylines(gray, [np.rint(corners).astype(np.int32)], True, 190, 2, cv2.LINE_AA)
        images = []
        for index in indices:
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if valid[index]:
                if shadow_visible:
                    shadow = tuple(np.rint(shadow_pixels[index]).astype(int))
                    cv2.ellipse(image, shadow, (3, 2), 35, 0, 360, (37, 37, 37), -1, cv2.LINE_AA)
                pixel = tuple(np.rint(pixels[index]).astype(int))
                cv2.circle(image, pixel, 2, (90, 205, 212), -1, cv2.LINE_AA)
            images.append(image)
        return images

    return render


def synthetic_bounces(sigma, repetitions, seed, *, timing_only):
    rng = np.random.default_rng(seed)
    shadow_rng = np.random.default_rng(seed + 1)
    if not timing_only:
        from tennis_engine.bounce_shadow import airborne_net_pass
        cv2.setNumThreads(1)
    rows = []
    for fps in (25, 30, 60):
        for scenario in BOUNCE_SCENARIOS:
            for view in BOUNCE_VIEWS:
                for _ in range(repetitions):
                    court, points, bounce, truth, time, scene = bounce_case(fps, scenario, view, rng, sigma)
                    rejected = not timing_only and airborne_net_pass(
                        bounce, points, CourtCameras(court, LABEL_SIZE), fps, start=0, stop=len(points),
                        read_frames=bounce_frame_reader(scene, shadow_rng),
                    ) is not None
                    positive = scenario not in ("net_impact", "net_pass")
                    row = dict(fps=fps, scenario=scenario, view=view, positive=positive,
                               rejected=rejected, method="airborne_net_pass", subframe=False)
                    if rejected:
                        rows.append(row)
                        continue
                    measured = measure_bounce(bounce, points[bounce.frame], court, "singles",
                                              trajectory=points, fps=fps, image_size=LABEL_SIZE,
                                              ball_sigma_calibration=sigma)
                    measurement = measured.measurement
                    method = measurement.localization_evidence.method
                    time_error = abs(measured.time_s - time)
                    row.update(method=method, subframe=method != "frame_snapped", call=measured.line_call)
                    if positive:
                        position = measured.court_position_m
                        left, right = sidelines("singles")
                        _, normal = signed_margin(position, (left, right, 0., LENGTH_M))
                        error = np.asarray(position) - truth
                        timing_sigma = getattr(measurement, "timing_sigma_s", None)
                        row.update(position_m=float(np.linalg.norm(error)), timing_ms=1000*time_error,
                                   covered=bool(abs(normal @ error) <= 1.96 * measurement.sigma_m)
                                   if measurement.sigma_m is not None else None,
                                   core_covered=bool(abs(normal @ error) <= 1.96 * measurement.sigma_m
                                                     / sigma.interval_scale)
                                   if measurement.sigma_m is not None else None,
                                   timing_covered=bool(time_error <= 1.96 * timing_sigma)
                                   if timing_sigma is not None else None,
                                   half_width_m=1.96 * measurement.sigma_m if measurement.sigma_m is not None else None)
                    rows.append(row)

    def metrics(group):
        subframe = [row for row in group if row["subframe"]]
        estimated = [row for row in group if row.get("covered") is not None]
        timed = [row for row in group if row.get("timing_covered") is not None]
        return {"n": len(group), "methods": dict(Counter(row["method"] for row in group)),
                "rejected_ground_contacts": sum(row["rejected"] for row in group),
                "subframe_n": len(subframe), "subframe_share": len(subframe)/len(group),
                "position_error_m": quantiles([row["position_m"] for row in group if not row["rejected"]]),
                "timing_error_ms": quantiles([row["timing_ms"] for row in group if not row["rejected"]]),
                "half_width_m": quantiles([row["half_width_m"] for row in estimated]),
                "interval_n": len(estimated),
                "coverage_k1_96": sum(row["covered"] for row in estimated)/len(estimated) if estimated else None,
                "coverage_all_k1_96": sum(row["covered"] for row in estimated)/len(group),
                "subframe_coverage_k1_96": (
                    sum(row["covered"] is True for row in subframe) / len(subframe) if subframe else None),
                "core_coverage_k1_96": sum(row["core_covered"] for row in estimated)/len(estimated) if estimated else None,
                "subframe_core_coverage_k1_96": (
                    sum(row["core_covered"] is True for row in subframe)/len(subframe) if subframe else None),
                "timing_interval_n": len(timed),
                "timing_coverage_k1_96": sum(row["timing_covered"] for row in timed)/len(timed) if timed else None,
                "subframe_position_error_m": quantiles([row["position_m"] for row in subframe]),
                "subframe_timing_error_ms": quantiles([row["timing_ms"] for row in subframe])}

    results = {}
    for fps in (25, 30, 60):
        positives = [row for row in rows if row["fps"] == fps and row["positive"]]
        negatives = [row for row in rows if row["fps"] == fps and not row["positive"]]
        results[str(fps)] = {
            **metrics(positives),
            "by_scenario": {key: metrics([row for row in positives if row["scenario"] == key])
                            for key in ("rally", "net_zone", "drop")},
            "by_view": {key: metrics([row for row in positives if row["view"] == key]) for key in BOUNCE_VIEWS},
            "negative_candidates": {
                key: dict(Counter(row["method"] for row in negatives if row["scenario"] == key))
                for key in ("net_pass", "net_impact")},
            "negative_line_calls": {
                key: dict(Counter(row["call"] for row in negatives if row["scenario"] == key and row.get("call")))
                for key in ("net_pass", "net_impact")},
            "overhead_negative_candidates": {
                key: dict(Counter(row["method"] for row in negatives
                                  if row["scenario"] == key and row["view"] == "overhead"))
                for key in ("net_pass", "net_impact")}}
    return {"seed": seed, "repetitions_per_view_scenario_fps": repetitions, "results": results}


def simulate(cameras, fps, speed, rng, *, spin_rpm=None, with_ground_truth=False):
    """Draw a visible flight over the net and solve it independently of the fitter."""
    if spin_rpm is not None:
        top, side, kick = spin_rpm
        lift_per_m = 1.225 * np.pi * .0335**2 / (2 * .0577)
        lift_slope = rng.uniform(.48, .72)
        roll_off = rng.uniform(.8, 1.2)
    for _ in range(300):
        height = rng.uniform(.65, 2.8)
        far = rng.random() < .5
        start_y = rng.uniform(1., 7.) if far else rng.uniform(17., 23.)
        start_x = rng.uniform(2., 9.)
        landing_y = rng.uniform(17., 23.5) if far else rng.uniform(.5, 7.5)
        landing_x = rng.uniform(2., 9.)
        direction = np.array([landing_x - start_x, landing_y - start_y])
        distance = np.linalg.norm(direction)
        drag = rng.uniform(.0055, .007)
        travel = np.log1p(drag * distance) / (drag * speed)
        down = 9.81
        if spin_rpm is not None:
            if kick:
                height = rng.uniform(2.7, 3.15)
                start_y = rng.uniform(0., 2.) if far else rng.uniform(21.7, 23.7)
                landing_y = NET_Y_M + (1 if far else -1) * rng.uniform(5.4, 6.2)
                direction[1] = landing_y - start_y
                distance = np.linalg.norm(direction)
                travel = np.log1p(drag * distance) / (drag * speed)
            heading = direction / distance
            nominal_s = .0335 * np.hypot(top, side) * (2 * np.pi / 60) / speed
            coefficient = .0335 * (2 * np.pi / 60) * lift_slope / (1 + roll_off * nominal_s)
            lateral = np.array([-heading[1], heading[0]])
            direction = direction - .45 * lift_per_m * coefficient * side * speed * travel**2 * lateral
            distance = np.linalg.norm(direction)
            down += (1.04 if kick else .9) * lift_per_m * coefficient * top * speed
            heading = direction / distance
            omega = (2 * np.pi / 60) * np.array([-heading[1] * top, heading[0] * top, side])
        vertical = np.arctan2((.5 * down * travel**2 - height) / travel, speed)
        velocity = np.r_[speed * np.cos(vertical) * direction / distance, speed * np.sin(vertical)]

        def derivative(_, state):
            v = state[3:]
            velocity_norm = np.linalg.norm(v)
            acceleration = GRAVITY - drag * velocity_norm * v
            if spin_rpm is not None:
                direction = np.cross(omega, v)
                parameter = .0335 * np.linalg.norm(direction) / max(velocity_norm**2, 1e-12)
                if parameter > 0:
                    cl = lift_slope * parameter / (1 + roll_off * parameter)
                    acceleration += lift_per_m * cl * velocity_norm**2 * direction / np.linalg.norm(direction)
            return np.r_[v, acceleration]

        def ground(_, state):
            return state[2]

        ground.direction = -1
        ground.terminal = True
        incoming = solve_ivp(derivative, (0., 3.), np.r_[[start_x, start_y, height], velocity],
                             events=ground, rtol=1e-8, atol=1e-9, dense_output=True)
        if not incoming.t_events[0].size:
            continue
        bounce_time = incoming.t_events[0][0]
        contact = incoming.y_events[0][0]
        if not (0. < contact[0] < 11. and 0. < contact[1] < 24.
                and (contact[1] > NET_Y_M) == far):
            continue
        if spin_rpm is not None and kick and abs(contact[1] - NET_Y_M) > 6.40:
            continue
        mid = np.linspace(0, bounce_time, 40)
        trajectory = incoming.sol(mid)
        net_height = np.interp(NET_Y_M, trajectory[1] if far else trajectory[1, ::-1],
                               trajectory[2] if far else trajectory[2, ::-1])
        if net_height < 1.04:
            continue
        rebound = contact[3:] * (rng.uniform(.76, .92), rng.uniform(.76, .92), -rng.uniform(.60, .82))
        if spin_rpm is not None:
            omega *= .65  # The bounce can change spin. Only incoming truth is scored.
        outgoing = solve_ivp(derivative, (0., .36), np.r_[contact[:2], 0., rebound], events=ground,
                             rtol=1e-8, atol=1e-9, dense_output=True)
        duration = bounce_time + min(outgoing.t[-1], rng.uniform(.19, .35))
        times = np.arange(0., duration, 1 / fps)
        if spin_rpm is not None and len(times) >= len(cameras):
            continue
        start_frame = rng.integers(0, len(cameras) - len(times))
        after = times > bounce_time
        xyz = incoming.sol(np.minimum(times, bounce_time))[:3].T
        xyz[after] = outgoing.sol(times[after] - bounce_time)[:3].T
        matrices = np.stack([c.projection for c in cameras[start_frame:start_frame + len(times)]])
        pixels, depth = project(matrices, xyz)
        if np.all(depth > 0) and np.all((pixels >= 2) & (pixels < np.asarray(LABEL_SIZE) - 2)):
            origin = (start_x, start_y, height)
            chord_kmh = 3.6 * dist(origin, contact[:3]) / bounce_time
            result = start_frame, pixels, contact[:2], bounce_time, chord_kmh, origin[:2]
            return (*result, incoming.sol) if with_ground_truth else result
    raise RuntimeError(f"Could not draw a visible shot at {speed * 3.6:.1f} km/h (spin={spin_rpm})")


def moving_cameras(cameras, pixels_per_frame, seed):
    """Yaw the pinhole cameras, sweeping back and forth with angular jitter."""
    jitter = np.random.default_rng(seed + 1)
    keyframes = []
    truth = []
    for frame, camera in enumerate(cameras):
        pan_px = pixels_per_frame * (10 - abs(frame % 40 - 20)) + jitter.normal(0, 2.)
        angle = pan_px / camera.K[0, 0]
        c, s = np.cos(angle), np.sin(angle)
        yaw = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))
        matrix = camera.K @ yaw @ np.linalg.solve(camera.K, camera.projection)
        truth.append(replace(camera, projection=matrix))
        pixel_corners = project_points(np.asarray(COURT_KEYPOINTS[:4]), matrix[:, (0, 1, 3)])
        keyframes.append(CourtKeyframe(frame, calibrate(pixel_corners)))
    return CourtTrack([CourtSegment(0, len(cameras) - 1, tuple(keyframes), 1.)]), truth


def elevated_camera(camera):
    center = np.array((5.5, -36., 23.))
    direction = np.array((5.5, -11.9, 0.)) - center
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, (0., 0., 1.))
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(direction, right), direction))
    intrinsics = camera.K.copy()
    intrinsics[0, 0] = intrinsics[1, 1] = 1050.
    projection = intrinsics @ np.column_stack((rotation * (1, -1, 1), -rotation @ center))
    return replace(camera, K=intrinsics, projection=projection)


def add_distractors(points, pixels, cameras, first, fps, hitter, rng):
    """Supply two physically different balls and scramble which one tracking chose."""
    side = 1 if hitter[1] < NET_Y_M else -1
    position = np.r_[[10. - .3 * hitter[0], NET_Y_M + 3 * side], rng.uniform(1.6, 2.6)]
    velocity = np.array((-4., -side * rng.uniform(8., 14.), rng.uniform(2., 4.)))

    def dynamics(_, state):
        v = state[3:]
        return np.r_[v, GRAVITY - .006 * np.linalg.norm(v) * v]

    times = np.arange(len(pixels)) / fps
    path = solve_ivp(dynamics, (0., times[-1]), np.r_[position, velocity], t_eval=times).y[:3].T
    matrices = np.stack([c.projection for c in cameras[first:first + len(pixels)]])
    other, _ = project(matrices, path)
    resting, _ = project(matrices, np.broadcast_to((7., 19., 0.), path.shape))
    rows = [None] * len(points)
    labels = {}
    for offset, (flying, grounded) in enumerate(zip(other, resting, strict=True)):
        frame = first + offset
        actual = points[frame]
        row = [actual] if actual is not None else []
        if actual is not None:
            labels[frame] = actual.xy
        if path[offset, 2] > .1 and np.all((flying >= 1) & (flying < np.asarray(LABEL_SIZE) - 1)):
            second = BallPoint(tuple(flying + rng.normal(0., .55, 2)), .91)
            row.append(second)
            if offset and (actual is None or offset % 7 in (3, 4, 5)):
                points[frame] = second
        if np.all((grounded >= 1) & (grounded < np.asarray(LABEL_SIZE) - 1)):
            still = BallPoint(tuple(grounded + rng.normal(0., .24, 2)), .94)
            row.append(still)
            if offset > 2 and (offset % 7 == 6 or points[frame] is None):
                points[frame] = still
        rows[frame] = sorted(row, key=lambda p: p.confidence or 0., reverse=True)
    return rows, labels


def synthetic(cached, sigma, repetitions, seed, *, motion_px=None, labeled_bounces=False,
              tracked_hitter=False, fps_override=None, elevated=False, fixed_camera_fit=False,
              distractors=False, short_prefix=False):
    rng = np.random.default_rng(seed)
    challenge_rng = np.random.default_rng(seed + 21)
    fps = cached.video.fps
    assert fps and (cached.video.width_px, cached.video.height_px) == LABEL_SIZE
    court = CourtTrack.from_analysis(cached)
    lookup = CourtCameras(court, LABEL_SIZE)
    cameras = [lookup.at(frame) for frame in range(cached.video.frames)]
    if any(camera is None for camera in cameras):
        raise ValueError("Synthetic replay requires a tracked camera for every frame")
    if elevated:
        if motion_px is None:
            raise ValueError("An elevated view requires a generated camera track")
        cameras = [elevated_camera(cameras[0])] * len(cameras)
    if fps_override is not None:
        if motion_px is None:
            raise ValueError("Override FPS only when generating a synthetic camera track")
        indices = np.floor(np.arange(0, len(cameras), fps / fps_override)).astype(int)
        cameras = [cameras[i] for i in indices]
        fps = fps_override
    if motion_px is not None:
        court, cameras = moving_cameras(cameras, motion_px, seed)
    if fixed_camera_fit and motion_px is None:
        raise ValueError("The fixed-camera control requires a moving synthetic camera")
    detector = [BallPoint(item.position_px, item.confidence, quality=item.quality,
                          residual_px=item.trajectory_residual_px)
                for item in cached.ball if item.position_px is not None]
    absolute, relative, ground_errors, timing_errors = [], [], [], []
    coverage = recovered = 0
    posterior_error, posterior_width, posterior_coverage = [], [], 0
    associated_count = true_inliers = reviewed_inliers = 0
    average_error, average_coverage = [], 0
    average_rejections = Counter()
    residuals = []
    rejections = Counter()
    start = perf_counter()
    for index in range(repetitions):
        truth_speed = rng.uniform(40., 200.)
        first, pixels, landing, bounce_time, truth_average, hitter = simulate(cameras, fps, truth_speed / 3.6, rng)
        points = [None] * first
        for pixel in pixels:
            example = detector[rng.integers(len(detector))]
            axes = detection_sigma(example, LABEL_SIZE, sigma)
            points.append(None if rng.random() < .20 else BallPoint(
                tuple(pixel + rng.normal(0., axes)), example.confidence,
                quality=example.quality, residual_px=example.residual_px,
            ))
        side = ("near" if hitter[1] >= NET_Y_M else "far") if distractors or short_prefix else None
        hit = Shot(frame=first, time_s=first / fps, player_id=None, position_px=tuple(pixels[0]), reversal_deg=None,
                   hitter_side=side)
        peaks = labels = None
        if distractors:
            peaks, labels = add_distractors(points, pixels, cameras, first, fps, hitter, challenge_rng)
        if short_prefix:
            # Censor the track before the bounce to stress monocular depth.
            length = min(int(bounce_time * fps), round(challenge_rng.uniform(.35, 1.10) * fps))
            points[first + length + 1:] = []
        players = {}
        if tracked_hitter:
            hit = hit.model_copy(update={"player_id": 1})
            view = court.calibration_at(first)
            feet = np.add(hitter, (.25, -.2))
            x, y = view.unproject(feet)
            players[first] = [PlayerObservation(track_id=1, box_px=(x - 8, y - 45, x + 8, y),
                                                foot_m=tuple(feet), confidence=.9)]
        annotated = []
        if labeled_bounces:
            at = first + bounce_time * fps
            pixel = court.calibration_at(at).unproject(landing)
            annotated.append(Bounce(frame=round(at), time_s=at / fps, position_px=pixel,
                                    court_position_m=None, line_call=None, method="learned"))
        fit_court = court
        if fixed_camera_fit:
            first_view = CourtKeyframe(0, court.calibration_at(first))
            fit_court = CourtTrack([CourtSegment(0, len(cameras) - 1, (first_view,), 1.)])
        shots, bounces = fit_shots(points, [hit], annotated, players, fit_court, fps=fps, image_size=LABEL_SIZE,
                                   camera_cuts=[], kind="singles", gap_s=.40, sigma_calibration=sigma,
                                   candidate_peaks=peaks)
        shot = shots[0]
        associated_count += shot.speed.evidence.method == "trajectory_3d_associated"
        if labels is not None and shot.speed.flight_review is not None:
            for inlier in shot.speed.flight_review.incoming:
                reviewed_inliers += 1
                true_inliers += labels.get(inlier.frame) == inlier.position_px
        if shot.speed_kmh is not None:
            error = abs(shot.speed_kmh - truth_speed)
            absolute.append(error)
            relative.append(100 * error / truth_speed)
            low, high = shot.speed.range_kmh
            covered = low <= truth_speed <= high
            coverage += covered
            if shot.speed.evidence.method == "trajectory_3d_depth_posterior":
                posterior_error.append(100 * error / truth_speed)
                posterior_coverage += covered
                posterior_width.append((high - low) / ((low + high) / 2))
        else:
            rejections[shot.speed.evidence.reason] += 1
        if shot.speed.reprojection_rms_px is not None:
            residuals.append(shot.speed.reprojection_rms_px)
        if shot.speed.average_to_bounce_range_kmh is not None:
            estimate = shot.speed.average_to_bounce_kmh
            average_error.append(100 * abs(estimate - truth_average) / truth_average)
            low, high = shot.speed.average_to_bounce_range_kmh
            average_coverage += low <= truth_average <= high
        else:
            evidence = shot.speed.average_to_bounce_evidence
            average_rejections[evidence.reason if evidence else "unavailable"] += 1
        if bounces and bounces[0].trajectory is not None:
            recovered += 1
            estimate = bounces[0].trajectory
            ground_errors.append(dist(estimate.position_m, landing))
            timing_errors.append(abs(estimate.time_s * fps - first - bounce_time * fps))
        if (index + 1) % 50 == 0:
            print(f"Synthetic shots {index + 1}/{repetitions}", flush=True)
    return {"shots": repetitions, "fps": fps, "tracked_hitter": tracked_hitter, "elevated": elevated,
            "fixed_camera_fit": fixed_camera_fit, "distractors": distractors, "short_prefix": short_prefix,
            "reprojection_rms_px": quantiles(residuals),
            "associated_count": associated_count, "incoming_true_inliers": true_inliers if distractors else None,
            "incoming_reviewed_inliers": reviewed_inliers if distractors else None,
            "depth_posterior_error_pct": quantiles(posterior_error),
            "depth_posterior_range_coverage": posterior_coverage / len(posterior_error) if posterior_error else None,
            "depth_posterior_max_relative_width": max(posterior_width, default=None),
            "motion_px_per_frame": motion_px, "labeled_bounces": labeled_bounces,
            "speed_acceptance": len(absolute) / repetitions,
            "speed_error_kmh": quantiles(absolute), "speed_error_pct": quantiles(relative),
            "speed_interval_coverage": coverage / len(absolute) if absolute else None,
            "average_error_pct": quantiles(average_error),
            "average_rejections": dict(average_rejections),
            "average_interval_coverage": average_coverage / len(average_error) if average_error else None,
            "rejections": dict(rejections), "bounce_recovery": recovered / repetitions,
            "bounce_error_m": quantiles(ground_errors), "bounce_timing_error_frames": quantiles(timing_errors),
            "wall_s": perf_counter() - start}


def paired(truth, predictions, tolerance=2):
    """One-to-one frame matching used for both event scoring and paired positions."""
    j = 0
    for frame in truth:
        while j < len(predictions) and predictions[j].frame < frame - tolerance:
            j += 1
        if j < len(predictions) and predictions[j].frame <= frame + tolerance:
            yield frame, predictions[j]
            j += 1


def broadcast_players(clip, track, court, detector, *, round2=False):
    count = len(track)
    stride = PLAYER_STRIDE
    anchors = player_keyframes(0, count, stride)
    max_gap = 13 if round2 else 12
    far_anchors = far_player_keyframes(track, count, [0], stride=stride, max_gap=max_gap, rally_only=round2)

    def images(indices):
        for label in clip.labels:
            index = label.frame - clip.labels[0].frame
            if index not in indices:
                continue
            image = cv2.imread(str(clip.path / label.file_name))
            if image is None:
                raise ValueError(f"Could not decode {clip.key}/{label.file_name}")
            if image.shape[1::-1] != LABEL_SIZE:
                image = cv2.resize(image, LABEL_SIZE, interpolation=cv2.INTER_AREA)
            yield index, image

    detections = {index: detector.detect(image) for index, image in images(anchors)}
    if round2:
        far = reusable_far_detections(far_anchors, detections, court)
        far.update(sample_rally_far_players(images(far_anchors - far.keys()), court, detector.detect_far_batch, track))
    else:
        far = sample_far_players(images(far_anchors), court, detector.detect_far, stride=stride)
    before = interpolate_players(detections, court, count, stride, image_only=True)
    first_id = max((p.track_id for frame in before for p in frame), default=0) + 1
    cropped = interpolate_far_players(far, court, count, 2 * RALLY_CROP_STRIDE if round2 else stride,
                                      [0], first_id=first_id)
    return select_singles_players([a + b for a, b in zip(before, cropped, strict=True)], track, [0],
                                  max_gap=max_gap, far_crop=True)


def broadcast(data, labels, peaks_path, court_weights, event_weights, sigma, out, player_weights=None, *, round2=False):
    start = perf_counter()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = torch.device("cpu")
    peaks = PeakDataset.load(peaks_path)
    clips = list_clips(data, peaks.split.test)
    model, _ = load_event_model(event_weights, device)
    courts, _ = court_benchmark(clips, court_weights, device, out)
    detector = PersonDetector(device, player_weights, short_side=PLAYER_SHORT_SIDE) if player_weights else None
    totals = {name: Counter() for name in ("learned", "learned_plus_3d")}
    distances = {name: [] for name in totals}
    distances_by_game = {}
    speed = []
    averages = []
    ratios = []
    speed_by_game = {}
    omissions = Counter()
    by_game = {}
    hit_totals = Counter()
    hit_by_game = {}
    fit_seconds = 0.
    for clip in clips:
        peak = peaks.clips[clip.key]
        peak.check_labels(clip)
        court = courts[clip.key]
        if round2:
            rows = [row or [] for row in peak.candidates]
            resting = resting_candidates(rows, frame_width=LABEL_SIZE[0], calibration_at=court.calibration_at)
            track = clean_candidates(rows, frame_width=LABEL_SIZE[0], fps=DATASET_FPS, resting=resting)
        else:
            track = peak.clean()
        tracks = broadcast_players(clip, track, court, detector, round2=round2) if detector else None
        events = predict_events(model, track, LABEL_SIZE, device, fps=DATASET_FPS, fill_gaps=False,
                                homography_at=court.homography_at, hit_threshold=HIT_THRESHOLD)
        candidates = [
            Shot(frame=e.frame, time_s=e.frame / DATASET_FPS, player_id=None, position_px=track[e.frame].xy,
                 reversal_deg=None, method="learned", confidence=e.confidence)
            for e in events if e.kind == "hit" and court.calibration_at(e.frame) is not None
        ]
        cameras = CourtCameras(court, LABEL_SIZE)
        strokes = decode_strokes(candidates, track, tracks, fps=DATASET_FPS, image_size=LABEL_SIZE,
                                calibration_at=court.calibration_at, camera_at=cameras.at, near_rule=round2)
        hits = []
        players = {}
        for stroke in strokes:
            hit = stroke.shot
            side = "near" if stroke.side == 1 else "far"
            info = {"time_s": hit.frame / DATASET_FPS, "hitter_side": side}
            if hit.player_id is not None:
                player = next(p for p in tracks[hit.frame] if p.track_id == hit.player_id)
                info["player_id"] = stroke.side
                info["hitter_evidence"] = HitterEvidence(method=stroke.reach_method, distance_m=stroke.reach_m,
                                                          original_track_id=player.track_id)
                players[hit.frame] = [PlayerObservation(
                    track_id=player.track_id, player_id=stroke.side, confidence=player.detection.confidence,
                    box_px=player.detection.box, foot_m=player.foot_m,
                )]
            hits.append(hit.model_copy(update=info))
        suppressed = {h.frame + offset for h in hits for offset in range(-2, 3)}
        learned = [
            Bounce(frame=e.frame, time_s=e.frame / DATASET_FPS, position_px=track[e.frame].xy,
                   court_position_m=None, line_call=None, method="learned", confidence=e.confidence)
            for e in events if e.kind == "bounce" and e.frame not in suppressed
            and plausible_bounce(track[e.frame], court.calibration_at(e.frame))
        ]
        fit_start = perf_counter()
        candidates = recover_bounces(track, hits, learned, court, fps=DATASET_FPS, image_size=LABEL_SIZE,
                                     camera_cuts=[], kind="singles", sigma_calibration=sigma)
        enriched, fused = fit_shots(track, hits, candidates, players, court, fps=DATASET_FPS, image_size=LABEL_SIZE,
                                    camera_cuts=[], kind="singles", gap_s=.40, sigma_calibration=sigma)
        fit_seconds += perf_counter() - fit_start
        speed.extend(s.speed_kmh for s in enriched if s.speed_kmh is not None)
        game_speed = speed_by_game.setdefault(str(clip.game), Counter(shots=0, launch=0, average=0, both=0))
        game_speed["shots"] += len(enriched)
        game_speed["launch"] += sum(s.speed_kmh is not None for s in enriched)
        for shot in enriched:
            average = shot.speed.average_to_bounce_kmh
            if average is None:
                continue
            averages.append(average)
            game_speed["average"] += 1
            if shot.speed_kmh is not None:
                ratios.append(average / shot.speed_kmh)
                game_speed["both"] += 1
        omissions.update(s.speed.evidence.reason for s in enriched if s.speed_kmh is None)
        audit = court_label(labels, clip)
        event_frames = [frame for frame, status in enumerate(peak.status) if status in (1, 2)]
        labelled_points = [BallPoint(p, 1.) if p is not None else None for p in peak.truth]
        eligible = peak.eligible()
        expected_hits = [frame for frame in event_frames if peak.status[frame] == 1 and eligible[frame]]
        predicted_hits = [hit for hit in hits if eligible[hit.frame] and peak.status[hit.frame] is not None]
        matched_hits = len(list(paired(expected_hits, predicted_hits)))
        counts = Counter(tp=matched_hits, fp=len(predicted_hits) - matched_hits, fn=len(expected_hits) - matched_hits)
        hit_totals.update(counts)
        hit_by_game.setdefault(str(clip.game), Counter()).update(counts)
        expected = [frame for frame in event_frames if peak.status[frame] == 2 and eligible[frame]]
        reference = {}
        if audit is not None:
            for index, frame in enumerate(event_frames):
                if frame not in expected or peak.truth[frame] is None:
                    continue
                lower = event_frames[index - 1] + 1 if index else 0
                upper = event_frames[index + 1] if index + 1 < len(event_frames) else len(track)
                location = localize_bounce(labelled_points, frame, peak.truth[frame], start=lower, stop=upper)
                reference[frame] = audit.calibration.project(location.xy)
        game = by_game.setdefault(str(clip.game), {name: Counter() for name in totals})
        game_distances = distances_by_game.setdefault(str(clip.game), {name: [] for name in totals})
        for name, bounces in zip(totals, (learned, fused), strict=True):
            predictions = [b for b in bounces if eligible[b.frame] and peak.status[b.frame] is not None]
            matches = list(paired(expected, predictions))
            counts = Counter(tp=len(matches), fp=len(predictions) - len(matches), fn=len(expected) - len(matches))
            totals[name].update(counts)
            game[name].update(counts)
            event_indices = sorted({s.frame for s in hits} | {b.frame for b in bounces})
            for frame, bounce in matches:
                if reference.get(frame) is None:
                    continue
                index = event_indices.index(bounce.frame)
                left = event_indices[index - 1] + 1 if index else 0
                right = event_indices[index + 1] if index + 1 < len(event_indices) else len(track)
                result = measure_bounce(
                    bounce, track[bounce.frame], court, "singles", trajectory=track, fps=DATASET_FPS,
                    trajectory_start=left, trajectory_stop=right, ball_sigma_calibration=sigma,
                    image_size=LABEL_SIZE, require_plausibility=True,
                )
                if result.court_position_m is not None:
                    error = dist(result.court_position_m, reference[frame])
                    distances[name].append(error)
                    game_distances[name].append(error)
            if name != "learned":
                totals[name]["added"] += sum(b.method == "trajectory_3d" for b in bounces)
                totals[name]["fused"] += sum(b.method == "learned" and b.trajectory is not None for b in bounces)

    def metrics(counts):
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        return {**counts, "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}

    return {"clips": len(clips), "results": {
                name: {**metrics(counts), "matched_position_error_m": quantiles(distances[name])}
                for name, counts in totals.items()},
            "hit": metrics(hit_totals), "hit_by_game": {key: metrics(counts) for key, counts in hit_by_game.items()},
            "player_tracking": detector is not None,
            "by_game": {key: {name: {**metrics(counts), "matched_position_error_m": quantiles(distances_by_game[key][name])}
                              for name, counts in rows.items()}
                        for key, rows in by_game.items()},
            "speeds_kmh": {"n": len(speed), "min": min(speed, default=None), "max": max(speed, default=None),
                           "p10": float(np.percentile(speed, 10)) if speed else None, **quantiles(speed)},
            "average_to_bounce_kmh": quantiles(averages), "speed_counts_by_game": speed_by_game,
            "average_to_launch_ratio": {"min": min(ratios, default=None), "max": max(ratios, default=None),
                                        "p10": float(np.percentile(ratios, 10)) if ratios else None,
                                        **quantiles(ratios)},
            "speed_rejections": dict(omissions), "fit_wall_s": fit_seconds, "wall_s": perf_counter() - start}


def hit_contact_sheet(video, report, output, *, visual_hits=()):
    rows_by_frame = {shot.frame: (shot, False) for shot in report.shots or ()}
    for shot in visual_hits:
        rows_by_frame.setdefault(shot.frame, (shot, True))
    shots = [rows_by_frame[frame] for frame in sorted(rows_by_frame)]
    crop_w, crop_h = 510, 480
    header, label_h, gap = 48, 34, 10
    columns = min(3, max(1, len(shots)))
    rows = max(1, (len(shots) + columns - 1) // columns)
    canvas = np.full((header + rows * (crop_h + label_h + gap),
                      columns * crop_w + (columns + 1) * gap, 3), 245, dtype=np.uint8)
    title = "Contact review at source resolution"
    cv2.putText(canvas, title, (gap, 29), cv2.FONT_HERSHEY_SIMPLEX, .62, (21, 21, 21), 1, cv2.LINE_AA)
    ball = {p.frame: p for p in report.ball or ()}
    players = {row.frame: row.players for row in report.players or ()}
    if shots:
        with open_video(video, frame_indices=[shot.frame for shot, _ in shots]) as (_, frames):
            for i, ((shot, visual), image) in enumerate(zip(shots, frames, strict=True)):
                h, w = image.shape[:2]
                x, y = map(round, shot.position_px)
                cw, ch = min(w, crop_w), min(h, crop_h)
                side_id = {"near": 1, "far": 2}.get(shot.hitter_side)
                player = next((p for p in players.get(shot.frame, ()) if p.player_id == side_id), None)
                cx, cy = x, y
                if player is not None:
                    l, t, r, b = player.box_px
                    cx, cy = round((l + r + x) / 3), round((t + b) / 2)
                    if side_id == 2:
                        cy += 55
                x0 = min(max(0, cx - cw // 2), w - cw)
                y0 = min(max(0, cy - ch // 2), h - ch)
                tile = image[y0:y0 + ch, x0:x0 + cw].copy()
                marker = x - x0, y - y0
                cv2.circle(tile, marker, 11, (15, 15, 15), 4, cv2.LINE_AA)
                cv2.circle(tile, marker, 11, (255, 255, 255), 2, cv2.LINE_AA)
                col, row = i % columns, i // columns
                left, top = gap + col * (crop_w + gap), header + row * (crop_h + label_h + gap)
                canvas[top:top + ch, left:left + cw] = tile
                side = shot.hitter_side or "side unresolved"
                if shot.player_id is None and shot.hitter_side and not visual:
                    side += " inferred"
                evidence = "visual review" if visual else "decoded"
                if not visual and shot.frame in ball and ball[shot.frame].position_px is None:
                    evidence += ", interpolated ball"
                text = f"Frame {shot.frame:03d}  |  {side}  |  {evidence}"
                cv2.putText(canvas, text, (left, top + crop_h + 22), cv2.FONT_HERSHEY_SIMPLEX,
                            .57, (21, 21, 21), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise ValueError(f"Could not write {output}")


def replay(video, cached, event_weights, out, overlay, player_weights=None, contact_sheet=None, *, round2=False):
    if cached.court_landmark_fit is None:
        raise ValueError("Cached replay requires manual court landmarks")
    size = (cached.video.width_px, cached.video.height_px)
    timings = StageTimings()
    start = perf_counter()
    report = analyze(AnalysisConfig(
        video=video, out=out, court=calibrate_landmarks(cached.court_landmark_fit.landmarks_px, size),
        cached_analysis=cached, landmark_fit=cached.court_landmark_fit, analysis_mode=cached.analysis_mode,
        camera_mode=cached.camera_mode, court_kind=cached.court_kind, event_weights=event_weights,
        device="cpu", overlay=overlay, player_weights=player_weights, hit_decoding_round2=round2,
    ), timings=timings)
    wall_s = perf_counter() - start
    if contact_sheet is not None:
        hit_contact_sheet(video, report, contact_sheet)
    far_frames = sum(any(p.player_id == 2 for p in frame.players) for frame in report.players or ())
    return {"wall_s": wall_s, "overlay": overlay,
            "stages_s": {name: stage.seconds for name, stage in timings.stages.items()},
            "detector_frames": {name: timings.stages[name].inference_frames for name in ("players", "players_far")},
            "detector_calls": {name: timings.stages[name].inference_calls for name in ("players", "players_far")},
            "far_player_frames": far_frames,
            "resting_ball_frames": [frame.frame for frame in report.ball or () if frame.resting_ball],
            "shots": len(report.shots or ()), "speeds": sum(s.speed_kmh is not None for s in report.shots or ()),
            "bounces": len(report.bounces or ()), "line_calls": sum(b.line_call is not None for b in report.bounces or ())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigma", type=Path, default=Path("engine/tennis_engine/tracknet_quality_sigma.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    synth = commands.add_parser("synthetic")
    synth.add_argument("--cached", type=Path, required=True)
    synth.add_argument("--repetitions", type=int, default=500)
    synth.add_argument("--seed", type=int, default=869)
    synth.add_argument("--motion-px", type=float)
    synth.add_argument("--labeled-bounces", action="store_true")
    synth.add_argument("--tracked-hitter", action="store_true")
    synth.add_argument("--fps", type=float)
    synth.add_argument("--elevated", action="store_true")
    synth.add_argument("--fixed-camera-fit", action="store_true")
    modes = synth.add_mutually_exclusive_group()
    modes.add_argument("--distractors", action="store_true")
    modes.add_argument("--short-prefix", action="store_true")
    bounces = commands.add_parser("synthetic-bounces")
    bounces.add_argument("--repetitions", type=int, default=40, help="Shots per view, scenario and FPS")
    bounces.add_argument("--seed", type=int, default=2701)
    bounces.add_argument("--timing-only", action="store_true", help="Skip image review for a pre-filter engine")
    games = commands.add_parser("broadcast")
    games.add_argument("--data", type=Path, required=True)
    games.add_argument("--labels", type=Path, required=True)
    games.add_argument("--peaks", type=Path, required=True)
    games.add_argument("--court-weights", type=Path, required=True)
    games.add_argument("--event-weights", type=Path, required=True)
    games.add_argument("--player-weights", type=Path)
    games.add_argument("--round2", action="store_true")
    clip = commands.add_parser("replay")
    clip.add_argument("--video", type=Path, required=True)
    clip.add_argument("--cached", type=Path, required=True)
    clip.add_argument("--event-weights", type=Path, required=True)
    clip.add_argument("--overlay", action="store_true")
    clip.add_argument("--player-weights", type=Path)
    clip.add_argument("--hit-contact-sheet", type=Path)
    clip.add_argument("--round2", action="store_true")
    args = parser.parse_args()
    sigma = BallSigmaCalibration.load(args.sigma)
    if args.command == "synthetic":
        report = synthetic(Analysis.model_validate_json(args.cached.read_bytes()), sigma, args.repetitions, args.seed,
                           motion_px=args.motion_px, labeled_bounces=args.labeled_bounces,
                           tracked_hitter=args.tracked_hitter, fps_override=args.fps, elevated=args.elevated,
                           fixed_camera_fit=args.fixed_camera_fit, distractors=args.distractors,
                           short_prefix=args.short_prefix)
    elif args.command == "synthetic-bounces":
        report = synthetic_bounces(sigma, args.repetitions, args.seed, timing_only=args.timing_only)
    elif args.command == "broadcast":
        report = broadcast(args.data, args.labels, args.peaks, args.court_weights, args.event_weights, sigma,
                           args.out, args.player_weights, round2=args.round2)
    else:
        report = replay(args.video, Analysis.model_validate_json(args.cached.read_bytes()),
                        args.event_weights, args.out, args.overlay, args.player_weights, args.hit_contact_sheet,
                        round2=args.round2)
    write_json(args.out / f"{args.command}.json", report)


if __name__ == "__main__":
    main()
