"""Backtest spin from noisy tracked-camera pixels with known 3D truth."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_flight import elevated_camera, moving_cameras, quantiles, simulate
from tennis_engine.ball import BallPoint
from tennis_engine.camera import CourtCameras
from tennis_engine.court_track import CourtTrack
from tennis_engine.dataset import LABEL_SIZE
from tennis_engine.schema import Analysis, Bounce, PlayerObservation, Shot
from tennis_engine.shot_flight import detection_sigma, fit_shots
from tennis_engine.uncertainty import BallSigmaCalibration, write_json


def sample_shot(index, rng):
    family = ("flat", "topspin", "slice", "kick")[index % 4]
    if family == "kick":
        return family, rng.uniform(95, 175), rng.uniform(2500, 4000), rng.choice([-1, 1]) * rng.uniform(900, 2400)
    speed = rng.uniform(40, 200)
    if family == "topspin":
        return family, speed, rng.uniform(1000, 4000), 0.
    if family == "slice":
        side = rng.choice([-1, 1]) * rng.uniform(400, 1500) if index % 8 == 2 else 0.
        return family, speed, -rng.uniform(500, 2500), side
    return family, speed, 0., 0.


def summarize(rows):
    def component(key, truth):
        published = [row for row in rows if row[key] is not None]
        covered = int(sum(row[key + "_range"][0] <= row[truth] <= row[key + "_range"][1] for row in published))
        result = {
            "published": len(published), "publish_rate": len(published) / len(rows), "covered": covered,
            "coverage": covered / len(published) if published else None,
            "omissions": dict(Counter(row[key + "_reason"] for row in rows if row[key] is None)),
        }
        if key == "speed":
            result["error_percent"] = quantiles([100 * abs(row[key] - row[truth]) / row[truth] for row in published])
        else:
            correct = int(sum(np.sign(row[key]) == np.sign(row[truth]) for row in published))
            result.update(error_rpm=quantiles([abs(row[key] - row[truth]) for row in published]),
                          direction_correct=correct, direction_accuracy=correct / len(published) if published else None,
                          false_positives=int(sum(row[truth] == 0 for row in published)),
                          interval_width_rpm=quantiles([row[key + "_range"][1] - row[key + "_range"][0]
                                                        for row in published]))
        return result

    return {key: component(key, truth) for key, truth in
            (("top", "true_top"), ("side", "true_side"), ("speed", "true_speed"))}


def benchmark(cached, calibration, fps, count, seed, *, paired_control=False, tracked_hitter=False):
    if (cached.video.width_px, cached.video.height_px) != LABEL_SIZE:
        raise ValueError("Use the same 1280×720 cache as benchmark_flight.py")
    rng = np.random.default_rng(seed + fps)
    bounce_rng = np.random.default_rng(seed + fps + 1024)
    hitter_rng = np.random.default_rng(seed + fps + 2048)
    court = CourtTrack.from_analysis(cached)
    lookup = CourtCameras(court, LABEL_SIZE)
    indices = np.floor(np.arange(0, cached.video.frames, cached.video.fps / fps)).astype(int)
    cameras = [lookup.at(int(i)) for i in indices]
    if any(camera is None for camera in cameras):
        raise ValueError("Synthetic replay requires a tracked camera at every frame")
    views = {
        "baseline": moving_cameras(cameras, 5 * 30 / fps, seed),
        "elevated": moving_cameras([elevated_camera(cameras[0])] * len(cameras), 5 * 30 / fps, seed),
    }
    detector = [BallPoint(row.position_px, row.confidence, quality=row.quality, residual_px=row.trajectory_residual_px)
                for row in cached.ball if row.position_px is not None]
    rows = []
    start = perf_counter()
    for index in range(count):
        family, speed, top, side = sample_shot(index, rng)
        view = "elevated" if index % 8 >= 4 else "baseline"
        court, cameras = views[view]
        first, pixels, landing, bounce_time, _, hitter = simulate(
            cameras, fps, speed / 3.6, rng, spin_rpm=(top, side, family == "kick"),
        )
        points = [None] * first
        for pixel in pixels:
            example = detector[rng.integers(len(detector))]
            axes = detection_sigma(example, LABEL_SIZE, calibration)
            points.append(None if rng.random() < .20 else BallPoint(
                tuple(pixel + rng.normal(0., axes)), example.confidence,
                quality=example.quality, residual_px=example.residual_px,
            ))
        hit = Shot(frame=first, time_s=first / fps, player_id=None, position_px=tuple(pixels[0]), reversal_deg=None)
        bounces = []
        if (index // 8) % 2 == 0:
            bounce_frame = round(first + bounce_time * fps) + rng.choice([-1, 0, 1], p=[.2, .6, .2])
            bounce_px = court.calibration_at(bounce_frame).unproject(landing) + bounce_rng.normal(0., 2., 2)
            bounces.append(Bounce(frame=bounce_frame, time_s=bounce_frame / fps,
                                  position_px=tuple(bounce_px),
                                  method="learned", court_position_m=None, line_call=None))
        players = {}
        if tracked_hitter:
            hit = hit.model_copy(update={"player_id": 1})
            feet = tuple(hitter + hitter_rng.normal(0., .55, 2))
            x, y = court.calibration_at(first).unproject(feet)
            players[first] = [PlayerObservation(track_id=1, box_px=(x - 8, y - 45, x + 8, y),
                                                foot_m=feet, confidence=.9)]
        args = (points, [hit], bounces, players, court)
        kwargs = dict(fps=fps, image_size=LABEL_SIZE, camera_cuts=[], kind="singles", gap_s=.40,
                      sigma_calibration=calibration)
        shot = fit_shots(*args, **kwargs)[0][0]
        if paired_control:
            control_shot = fit_shots(*args, **kwargs, estimate_spin=False)[0][0]
        else:
            control_shot = shot
        rows.append(dict(family=family, view=view, labeled_bounce=bool(bounces), true_speed=speed,
                         true_top=top, true_side=float(side), top=shot.spin_rpm, top_range=shot.spin.range_rpm,
                         top_reason=shot.spin.evidence.reason, side=shot.sidespin_rpm,
                         side_range=shot.sidespin.range_rpm, side_reason=shot.sidespin.evidence.reason,
                         speed=shot.speed_kmh, speed_range=shot.speed.range_kmh, speed_reason=shot.speed.evidence.reason,
                         control_speed=control_shot.speed_kmh, control_speed_range=control_shot.speed.range_kmh,
                         control_speed_reason=control_shot.speed.evidence.reason))
        if (index + 1) % 40 == 0:
            print(f"{fps} fps: {index + 1}/{count}", flush=True)
    return dict(fps=fps, shots=count, seconds=perf_counter() - start, seed=seed, paired_control=paired_control,
                tracked_hitter=tracked_hitter,
                **summarize(rows),
                baseline_speed=summarize([{**row, "speed": row["control_speed"],
                                           "speed_range": row["control_speed_range"],
                                           "speed_reason": row["control_speed_reason"]} for row in rows])["speed"],
                by_family={family: summarize([row for row in rows if row["family"] == family])
                           for family in sorted({row["family"] for row in rows})}, rows=rows)


def log_iteration(path, change, reports):
    def pair(metrics):
        return "—" if not metrics["n"] else f"{metrics['median']:.2f}/{metrics['p90']:.2f}"

    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    if not path.is_file():
        path.write_text("# Spin backtest iterations\n\n"
                        "Each cell lists 30 fps then 60 fps. Coverage is conditional on publication.\n\n"
                        "| Change | Spin published | RPM error median/p90 | Direction accuracy | Spin coverage | "
                        "Speed error median/p90 (%) | Speed coverage |\n"
                        "|---|---|---|---|---|---|---|\n")
    columns = (
        [f"{r['top']['published']}/{r['shots']} ({percent(r['top']['publish_rate'])})" for r in reports],
        [pair(r["top"]["error_rpm"]) for r in reports],
        [percent(r["top"]["direction_accuracy"]) for r in reports],
        [percent(r["top"]["coverage"]) for r in reports],
        [pair(r["speed"]["error_percent"]) for r in reports],
        [percent(r["speed"]["coverage"]) for r in reports],
    )
    with path.open("a") as log:
        log.write("| " + " | ".join([change, *(" · ".join(col) for col in columns)]) + " |\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cached", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=240, help="shots per frame rate")
    parser.add_argument("--seed", type=int, default=24319)
    parser.add_argument("--iteration")
    parser.add_argument("--paired-control", action="store_true")
    parser.add_argument("--tracked-hitter", action="store_true", help="add an independent, noisy foot position")
    args = parser.parse_args()
    cached = Analysis.model_validate_json(args.cached.read_bytes())
    calibration = BallSigmaCalibration.load(Path(__file__).resolve().parents[1]
                                            / "tennis_engine/tracknet_quality_sigma.json")
    reports = []
    for fps in (30, 60):
        report = benchmark(cached, calibration, fps, args.repetitions, args.seed, paired_control=args.paired_control,
                           tracked_hitter=args.tracked_hitter)
        reports.append(report)
        write_json(args.out / f"spin-{fps}.json", report)
        print(json.dumps({key: report[key] for key in ("fps", "top", "side", "speed", "baseline_speed")}), flush=True)
    if args.iteration:
        log_iteration(args.out.parent / "iterations.md", args.iteration, reports)


if __name__ == "__main__":
    main()
