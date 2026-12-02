"""Coverage against independent simulated truth and cached labelled benchmarks."""

import argparse
import importlib.util
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom

from benchmark_flight import BOUNCE_VIEWS, bounce_camera, bounce_case, simulate
from tennis_engine.ball import BallPoint
from tennis_engine.camera import recover_camera
from tennis_engine.court import COURT_KEYPOINTS, DOUBLES_WIDTH_M, LENGTH_M, NET_Y_M, calibrate, project_points, sidelines
from tennis_engine.court_alignment import PaintDistance, paint_mask
from tennis_engine.court_geometric import fit_geometric
from tennis_engine.court_propagation import propagate_court
from tennis_engine.court_track import CourtKeyframe, CourtSegment, CourtTrack
from tennis_engine.dataset import LABEL_SIZE
from tennis_engine.flight import GRAVITY, fit_flight, project
from tennis_engine.measurement_uncertainty import bundled_ball_sigma, flight_height_uncertainty
from tennis_engine.measurements import measure_bounce, measure_hit_time, player_foot_uncertainty, signed_margin
from tennis_engine.peak_dataset import PeakDataset
from tennis_engine.schema import Shot
from tennis_engine.shot_flight import _ground_measurement
from tennis_engine.stats import serve_binomial_bounds
from tennis_engine.trajectory import TrajectoryConfig


def scalar(region, center, truth):
    if region is None or region.interval is None:
        return None
    lo, hi = region.interval
    half_width = max(center - lo, hi - center)
    return [bool(lo <= truth <= hi), float(abs(truth - center) / half_width), float(hi - lo)]


def joint(region, center, truth):
    if region is None or region.covariance is None:
        return None
    error = np.subtract(center, truth)
    covariance = np.asarray(region.covariance)
    ratio = np.sqrt(error @ np.linalg.solve(covariance, error)) / region.ellipse_radius
    width = 2 * region.ellipse_radius * np.sqrt(np.linalg.eigvalsh(covariance)[-1])
    return [bool(ratio <= 1), float(ratio), float(width)]


def summary(trials):
    issued = [row for row in trials if row is not None]
    n = len(issued)
    covered = sum(row[0] for row in issued)
    return dict(trials=len(trials), issued=n, covered=covered, coverage=covered / n if n else None,
                ratio_p95=float(np.quantile([row[1] for row in issued], .95)) if n else None,
                median_width=float(np.median([row[2] for row in issued])) if n else None)


def bounces_and_hits(rng, repetitions, sigma):
    results = defaultdict(list)
    for fps in (25, 30, 60):
        for view in BOUNCE_VIEWS:
            for scenario in ("rally", "net_zone", "drop"):
                for _ in range(repetitions):
                    court, points, bounce, truth, time, scene = bounce_case(fps, scenario, view, rng, sigma)
                    out = measure_bounce(bounce, points[bounce.frame], court, "singles", trajectory=points,
                                         fps=fps, image_size=LABEL_SIZE, ball_sigma_calibration=sigma)
                    mode = ("snapped" if out.measurement.localization_evidence.method == "frame_snapped"
                            else "subframe")
                    results[f"bounce_time_{mode}_{fps}"].append(scalar(out.time_uncertainty, out.time_s, time))
                    results[f"bounce_position_{mode}_{fps}"].append(
                        joint(out.court_position_uncertainty, out.court_position_m, truth))
                    left, right = sidelines("singles")
                    distance = signed_margin(truth, (left, right, 0, LENGTH_M))[0]
                    results[f"line_distance_{fps}"].append(
                        scalar(out.measurement.signed_distance_uncertainty, out.measurement.signed_distance_m, distance))
                    hit, tracks, expected = airborne_hit(fps, view, rng)
                    hit = measure_hit_time(hit, tracks, fps, LABEL_SIZE, sigma, start=0, stop=len(tracks))
                    results[f"hit_time_{fps}"].append(scalar(hit.time_uncertainty, hit.subframe_time_s, expected))
    return {key: summary(rows) for key, rows in results.items()}


def airborne_hit(fps, view, rng):
    """Known racket strike between two independently integrated airborne arcs."""
    center = max(5, round(.17 * fps)) + 3
    for _ in range(150):
        at = center + rng.uniform(-.5, .5)
        anchor = center + int(rng.choice((-2, -1, 0, 1, 2), p=(.03, .12, .7, .12, .03)))
        times = (np.arange(2 * center + 1) - at) / fps
        origin = rng.uniform((2.1, 2., .85), (8.8, 21.8, 2.65))
        direction = rng.choice((-1., 1.))
        incoming = rng.uniform((-5., 7., -2.0), (5., 25., 2.5)) * (1, direction, 1)
        outgoing = rng.uniform((-8., 9., -1.5), (8., 40., 6.)) * (1, -direction, 1)
        xyz = np.empty((len(times), 3))
        for side, v in ((times < 0., incoming), (times >= 0., outgoing)):
            drag, lift = rng.uniform(.004, .008), rng.uniform(-2., 2., 3)

            def dynamics(_, state):
                return np.r_[state[3:], GRAVITY + lift - drag * np.linalg.norm(state[3:]) * state[3:]]

            duration = times[side][np.argmax(abs(times[side]))]
            solution = solve_ivp(dynamics, (0., duration), np.r_[origin, v], dense_output=True, rtol=1e-8)
            xyz[side] = solution.sol(times[side])[:3].T
        pixels, depth = project(bounce_camera(view, rng), xyz)
        visible = ((depth > 0.) & (xyz[:, 2] > 0.)
                   & np.all((pixels > 0.) & (pixels < np.asarray(LABEL_SIZE)), axis=1))
        if visible[anchor] and visible[:center].sum() >= 4 and visible[center+1:].sum() >= 4:
            break
    else:
        raise RuntimeError("No visible simulated hit")
    tracks = []
    for i, pixel in enumerate(pixels):
        quality, residual = rng.uniform(.48, .92), rng.uniform(0., 4.)
        noise = rng.normal(0., 1.6 + .15 * residual, 2)
        if rng.random() < .04:
            noise += rng.normal(0., 5., 2)
        tracks.append(BallPoint(tuple(pixel + noise), .88, quality=quality, residual_px=residual)
                      if visible[i] and (i == anchor or rng.random() > .15) else None)
    shot = Shot(frame=anchor, time_s=anchor / fps, player_id=None, position_px=tracks[anchor].xy,
                reversal_deg=None)
    return shot, tracks, at / fps


def flights(rng, repetitions):
    results = defaultdict(list)
    for fps in (25, 30, 60):
        for view in ("baseline", "elevated"):
            for i in range(repetitions):
                matrix = bounce_camera(view, rng)
                camera = recover_camera(matrix[:, (0, 1, 3)], LABEL_SIZE)
                if camera is None:
                    continue
                # Include common-mode image calibration error between fit and truth.
                intrinsics = camera.K.copy()
                intrinsics[:2, :2] *= rng.normal(1., .008)
                extrinsics = np.linalg.solve(camera.K, camera.projection)
                extrinsics[:, 3] += rng.normal(0., .025, 3)
                fitted = recover_camera((intrinsics @ extrinsics)[:, (0, 1, 3)], LABEL_SIZE)
                if fitted is None:
                    continue
                fitted = replace(fitted, plane_rms_px=1.7)
                spin = ((0., 0., False), (2400., 0., False), (-1500., 0., False),
                        (1300., 2300., False), (3500., 1600., True))[i % 5]
                try:
                    _, pixels, landing, bounce_s, _, _, trajectory = simulate(
                        [camera] * 220, fps, rng.uniform(40., 200.) / 3.6, rng, spin_rpm=spin, with_ground_truth=True)
                except RuntimeError:
                    continue
                t = np.arange(len(pixels)) / fps
                use = rng.random(len(t)) > .20
                sigma = rng.uniform(1.25, 2.8, (len(t), 2))
                noisy = pixels + rng.normal(0., sigma)
                near = trajectory(0.)[1] >= NET_Y_M
                hint = bounce_s + rng.normal(0, .45 / fps) if i % 2 else None
                fit = fit_flight(t[use], noisy[use], [fitted] * sum(use), sigma[use],
                                 image_size=LABEL_SIZE, frame_period_s=1 / fps,
                                 learned_bounce_s=hint, bound_rebound=True, reject_outliers=hint is not None)
                if fit.reason is not None:
                    use &= t < (hint if hint is not None else bounce_s)
                    fit = fit_flight(t[use], noisy[use], [fitted] * sum(use), sigma[use], image_size=LABEL_SIZE,
                                     frame_period_s=1 / fps, learned_bounce_s=hint, allow_rebound=False,
                                     posterior_side="near" if near else "far")
                x, _, z = trajectory(brentq(lambda d: trajectory(d)[1] - NET_Y_M, 0., bounce_s))[:3]
                clearance = z - (.914 + (1.07 - .914) * abs(2 * x / DOUBLES_WIDTH_M - 1))
                end = min(fit.last_s, bounce_s) if fit.last_s is not None else 0.
                apex = minimize_scalar(lambda t: -trajectory(t)[2], bounds=(0., end), method="bounded")
                peak = max(-apex.fun, trajectory(0.)[2], trajectory(end)[2])
                for kind, center, core, truth in (
                    ("net", fit.net_clearance_m, fit.net_clearance_sigma_m, clearance),
                    ("peak", fit.peak_height_m, fit.peak_height_sigma_m, peak),
                ):
                    results[f"flight_{kind}_{fps}"].append(
                        scalar(flight_height_uncertainty(center, core, kind, fps), center, truth))
                ground_time = ground_position = None
                if fit.crossing is not None and fit.reason is None:
                    corners = project_points(COURT_KEYPOINTS[:4], fitted.projection[:, (0, 1, 3)])
                    geometry = calibrate(corners)
                    court = CourtTrack([CourtSegment(0, 220, (CourtKeyframe(0, geometry),), 1.7)])
                    measured = _ground_measurement(fit.crossing, 0, fit, court, fps, "singles", shot_anchored=True)
                    if measured is not None:
                        _, bounce = measured
                        ground_time = scalar(bounce.time_uncertainty, bounce.time_s, bounce_s)
                        ground_position = joint(bounce.position_uncertainty, bounce.position_m, landing)
                results[f"flight_bounce_time_{fps}"].append(ground_time)
                results[f"flight_bounce_position_{fps}"].append(ground_position)
    return {key: summary(rows) for key, rows in results.items()}


def rendered_players(rng, seeds):
    path = Path(__file__).resolve().parents[1] / "tests" / "test_court_reprojection.py"
    spec = importlib.util.spec_from_file_location("court_sim", path)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    results = {}
    baseline_extrapolation = []
    for view in sim.VIEWS:
        trials = []
        for seed in seeds:
            frames, matrices, obstacles = sim._render(view, seed)
            anchor = len(frames) // 2
            frame = frames[anchor]
            mask = paint_mask(frame)
            paint = PaintDistance.from_mask(mask, obstacles[anchor].players)
            fitted = fit_geometric(frame, mask, paint)
            if fitted is None:
                trials.extend([None] * (12 * len(frames)))
                baseline_extrapolation.extend([None] * (4 * len(frames)))
                continue
            fit_corners = project_points(sim._CORNERS, fitted.calibration.court_to_image)
            signs = np.array([(1, 1), (-1, 1), (1, -1), (-1, -1)])
            sign = min(signs, key=lambda s: np.linalg.norm(fit_corners - project_points(
                sim._CORNERS * s + sim._EXTENT * (s < 0), matrices[anchor])))
            track = CourtTrack(propagate_court(frames, len(frames), [0], {anchor: fitted.calibration},
                                              obstacles.__getitem__))
            for index, matrix in enumerate(matrices):
                fit = track.calibration_at(index)
                for sample in range(12):
                    if sample < 4:
                        behind = rng.uniform(.25, 3.25)
                        truth = (rng.uniform(-.65, DOUBLES_WIDTH_M + .65),
                                 -behind if sample < 2 else LENGTH_M + behind)
                    else:
                        truth = rng.uniform((-.65, .5), sim._EXTENT + (.65, -.5))
                    x, y = project_points([truth * sign + sim._EXTENT * (sign < 0)], matrix)[0]
                    height = rng.uniform(24., 104.)
                    width = height * rng.uniform(.30, .6)
                    # Off-centre stance and a noisy box bottom, including missed
                    # extremities and mild occlusion. No detector is run here.
                    x += rng.normal(0., .10 * width)
                    y += rng.normal(-.025 * height, .065 * height)
                    if rng.random() < .035:
                        y -= .10 * height
                    box = x - width/2, y - height, x + width/2, y
                    foot = fit.project((x, y)) if fit is not None else None
                    region = player_foot_uncertainty(box, foot, index, fit, track, sim.SIZE) if foot else None
                    result = joint(region, foot, truth)
                    trials.append(result)
                    if sample < 4:
                        baseline_extrapolation.append(result)
        results[f"player_{view}"] = summary(trials)
    results["player_behind_either_baseline"] = summary(baseline_extrapolation)
    return results


def binomial_coverage():
    rates = np.linspace(0., 1., 1001)
    output = {}
    for n in (1, 2, 5, 10, 20, 50, 100):
        success = np.arange(n + 1)
        bounds = np.asarray([serve_binomial_bounds(k, n) for k in success]) / 100
        contains = (rates[:, None] >= bounds[:, 0]) & (rates[:, None] <= bounds[:, 1])
        coverage = (contains * binom.pmf(success, n, rates[:, None])).sum(axis=1)
        output[str(n)] = dict(grid_min=float(coverage.min()), grid_median=float(np.median(coverage)))
    return output


def labelled(benchmarks):
    def read(name):
        return json.loads((benchmarks / f"{name}-cleaned-benchmark.json").read_text())
    tracking, events, line = (read(name) for name in ("tracknet", "event", "line-calls"))
    balls = tracking["tracking"]["5"]["counts"]
    hit = events["conditions"]["cleaned_production"]["learned"]["hit"]["4"]["counts"]
    calls = line["metrics"]["intervals_and_calls"]
    return dict(games=tracking["games_evaluated"], ball_visible_within_5px=[balls["tp"], balls["tp"] + balls["fp_visible"]],
                hit_within_4_frames=[hit["tp"], hit["tp"] + hit["fp"]],
                signed_line_distance=[calls["covered"], calls["intervals"]])


def evaluate_ball_peaks(path, sigma):
    """Optional direct pixel interval check if the labelled peak export is available."""
    data = PeakDataset.load(path)
    if data.tracknet_sha256 != sigma.tracknet_sha256:
        raise ValueError("Peak export checkpoint does not match the sigma fit")
    calibration_path = Path(__file__).resolve().parents[1] / "tennis_engine/tracknet_quality_sigma.json"
    raw = json.loads(calibration_path.read_text())
    config = TrajectoryConfig(**raw["trajectory_parameters"])
    games = defaultdict(list)
    for clip in data.clips.values():
        for truth, point in zip(clip.truth, clip.clean(config), strict=True):
            if truth is not None and point is not None:
                scale = sigma.observation_sigma(point, 1.)
                if scale:
                    games[clip.game].append(float(np.linalg.norm(np.subtract(truth, point.xy)) / scale))
    calibration = sorted(games.get(8, ()))
    holdout = games.get(9, []) + games.get(10, [])
    order = int(np.ceil(.95 * (len(calibration) + 1)))
    if not calibration or order > len(calibration) or not holdout:
        raise ValueError("Need eligible game 8 calibration and games 9–10 evaluation detections")
    radius = calibration[order - 1]
    return dict(export_sha256=data.sha256, game_8_n=len(calibration), radius=radius, games_9_10_n=len(holdout),
                covered=sum(value <= radius for value in holdout), coverage=float(np.mean(np.asarray(holdout) <= radius)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--repetitions", type=int, default=45)
    parser.add_argument("--section", choices=("contacts", "flights", "players", "all"), default="all")
    parser.add_argument("--benchmarks", type=Path, default=Path("models/benchmarks"))
    parser.add_argument("--peaks", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sigma = bundled_ball_sigma()
    results = dict(seed=args.seed, repetitions=args.repetitions, cached_labels=labelled(args.benchmarks),
                   serve_binomial=binomial_coverage())
    if args.section in ("contacts", "all"):
        results.update(bounces_and_hits(np.random.default_rng(args.seed), args.repetitions, sigma))
    if args.section in ("flights", "all"):
        results.update(flights(np.random.default_rng(args.seed + 1), args.repetitions))
    if args.section in ("players", "all"):
        results.update(rendered_players(np.random.default_rng(args.seed + 2), range(args.seed, args.seed + 3)))
    if args.peaks:
        results["ball_pixel_coverage"] = evaluate_ball_peaks(args.peaks, sigma)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
