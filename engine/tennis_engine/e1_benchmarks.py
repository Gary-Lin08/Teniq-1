"""Held-out evaluation for court keypoints and ball events."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .ball import clean_trajectory
from .benchmark_report import run_metadata
from .bounce import detect_bounces
from .court import Calibration, project_points
from .court_dataset import court_label, evenly_sample, read_image, warp_image_and_points
from .court_keypoints import KEYPOINT_CONFIDENCE, WORLD, fit_keypoints, load_court_model, predict_keypoints
from .dataset import DATASET_FPS, LABEL_SIZE, Clip, GameSplit, clip_manifest, list_clips
from .event_dataset import annotated_trajectories, check_split, predicted_trajectories
from .events import EVENT_THRESHOLDS, corrupt_trajectory, load_event_model, predict_events
from .metrics import BounceCounts, _intervals, _pool_bounces, match_events, ratio
from .players import PersonDetector, Player, PlayerTracker
from .shots import detect_shots
from .tracknet import resolve_device

PCK_TOLERANCES = (5, 10, 20)
EVENT_TOLERANCES = (2, 4)


def _setup(choice: str, max_clips: int | None, seed: int) -> torch.device:
    if (max_clips is not None and max_clips < 1) or seed < 0:
        raise ValueError("Invalid benchmark clip limit or seed")
    device = resolve_device(choice)
    cv2.setNumThreads(1)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    cv2.setRNGSeed(seed % (2**31))
    return device


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _checkpoint(sha256: str, state: dict[str, Any]) -> dict[str, Any]:
    return {"sha256": sha256, "steps": state["steps"], "completed_epochs": state["epoch"],
            "base_channels": state["base_channels"], "run_kind": state["run_kind"]}


def _write(out: Path, filename: str, report: dict[str, Any]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)
    return report


def _pan_zoom(frame: int, start: int, end: int, phase: float) -> np.ndarray:
    width, height = LABEL_SIZE
    t = (frame - start) / max(1, end - start) * 2 * np.pi + phase
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), 4 * np.sin(t), 1.16 + .28 * np.cos(t))
    affine[:, 2] += (.17 * width * np.sin(t), .11 * height * np.sin(t + .8))
    return np.vstack((affine, [0, 0, 1]))


def _errors(errors: list[float]) -> dict[str, int | float | None]:
    return {"count": len(errors), "mean": float(np.mean(errors)) if errors else None,
            "median": float(np.median(errors)) if errors else None}


def _court_intervals(
    samples: list[tuple[list[float], list[float], list[float], int, int]], *, count: int, seed: int,
) -> dict:
    draws = (np.random.default_rng(seed).integers(len(samples), size=(count, len(samples))) if len(samples) > 1 else [])
    groups = {name: [] for name in ("argmax_error_px", "confident_error_px", "bounce_error_m",
                                    "homography", "pck", "confidence_gated_pck")}
    for draw in draws:
        errors, confident, bounces, frames, fits = zip(*(samples[i] for i in draw))
        distances = [value for clip in errors for value in clip]
        detected = [value for clip in confident for value in clip]
        groups["argmax_error_px"].append(_errors(distances))
        groups["confident_error_px"].append(_errors(detected))
        groups["bounce_error_m"].append(_errors([value for clip in bounces for value in clip]))
        groups["homography"].append({"success_rate": ratio(sum(fits), sum(frames))})
        for key, values in (("pck", distances), ("confidence_gated_pck", detected)):
            array = np.asarray(values)
            groups[key].append({str(t): ratio(int(np.count_nonzero(array <= t)), len(distances)) for t in PCK_TOLERANCES})
    return {
        key: _intervals(rows, ("success_rate",) if key == "homography" else
                        tuple(map(str, PCK_TOLERANCES)) if key.endswith("pck") else ("mean", "median"))
        for key, rows in groups.items()
    }


def benchmark_court(data: Path, labels: Path, weights: Path, out: Path, *, split: GameSplit,
                    device_choice: str, frames_per_clip: int, max_clips: int | None, seed: int,
                    bootstrap_replicates: int = 2000) -> dict:
    provenance = run_metadata("TrackNet tennis dataset")
    if frames_per_clip < 1 or bootstrap_replicates < 0:
        raise ValueError("Expected a positive court sample count and a nonnegative bootstrap count")
    device = _setup(device_choice, max_clips, seed)
    with weights.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model, state = load_court_model(file, device)
    clips = list_clips(data, split.test)[:max_clips]
    check_split(state, split, held_out=clips)
    conditions = {}
    rng = np.random.default_rng(seed)
    phases = {clip.key: float(rng.uniform(0, 2 * np.pi)) for clip in clips}
    audits = [(clip, court_label(labels, clip)) for clip in clips]
    for condition in ("original", "synthetic_pan_zoom"):
        errors: list[float] = []
        confident_errors: list[float] = []
        bounce_errors: list[float] = []
        supported = dict.fromkeys(PCK_TOLERANCES, 0)
        confident_supported = dict.fromkeys(PCK_TOLERANCES, 0)
        visible = fits = frames = bounces = out_of_frame_bounces = 0
        per_clip = []
        samples = []
        for clip, label in audits:
            if label is None:
                per_clip.append({"clip": clip.key, "accepted_audit": False})
                continue
            sample = {item.frame for item in evenly_sample(clip.labels, frames_per_clip)}
            calibration = label.calibration
            truth_points = project_points(WORLD, calibration.court_to_image)
            clip_fits = clip_frames = clip_bounces = clip_bounce_errors = 0
            start_errors, start_confident, start_bounces = map(len, (errors, confident_errors, bounce_errors))
            for item in clip.labels:
                bounce = item.status == 2 and item.point is not None
                if item.frame not in sample and not bounce:
                    continue
                image = read_image(clip, item)
                matrix = np.eye(3)
                if condition == "synthetic_pan_zoom":
                    matrix = _pan_zoom(item.frame, clip.labels[0].frame, clip.labels[-1].frame, phases[clip.key])
                if condition == "original":
                    truth = truth_points
                    valid = (truth >= 0).all(axis=1) & (truth < LABEL_SIZE).all(axis=1)
                else:
                    image, truth, valid = warp_image_and_points(image, truth_points, matrix)
                predicted, confidence = predict_keypoints(model, image, device)
                fit = fit_keypoints(predicted, confidence, LABEL_SIZE)
                if item.frame in sample:
                    distance = np.linalg.norm(predicted - truth, axis=1)
                    accepted = valid & (confidence >= KEYPOINT_CONFIDENCE)
                    errors.extend(distance[valid].tolist())
                    confident_errors.extend(distance[accepted].tolist())
                    visible += int(valid.sum())
                    for threshold in PCK_TOLERANCES:
                        supported[threshold] += int(np.count_nonzero(valid & (distance <= threshold)))
                        confident_supported[threshold] += int(np.count_nonzero(accepted & (distance <= threshold)))
                    clip_frames += 1
                    clip_fits += fit is not None
                if bounce:
                    assert item.point is not None
                    px = project_points(np.asarray([item.point]), matrix)[0]
                    if not (np.isfinite(px).all() and (px >= 0).all() and (px < LABEL_SIZE).all()):
                        out_of_frame_bounces += 1
                        continue
                    clip_bounces += 1
                    if fit is not None:
                        gt = calibration.project(item.point)
                        pred = fit.calibration.project(tuple(px))
                        if gt is not None and pred is not None:
                            bounce_errors.append(float(np.linalg.norm(np.subtract(gt, pred))))
                            clip_bounce_errors += 1
            frames += clip_frames
            fits += clip_fits
            bounces += clip_bounces
            samples.append((errors[start_errors:], confident_errors[start_confident:], bounce_errors[start_bounces:],
                            clip_frames, clip_fits))
            per_clip.append({"clip": clip.key, "accepted_audit": True, "audit_sha256": label.fingerprint,
                             "sampled_frames": clip_frames, "fits": clip_fits,
                             "visible_bounce_labels": clip_bounces, "bounce_projections": clip_bounce_errors})
        ci = _court_intervals(samples, count=bootstrap_replicates, seed=seed)
        conditions[condition] = {
            "keypoints": {"visible": visible, "argmax_error_px": {**_errors(errors), "ci95": ci["argmax_error_px"]},
                          "confident_error_px": {**_errors(confident_errors), "ci95": ci["confident_error_px"]},
                          "confidence_threshold": KEYPOINT_CONFIDENCE,
                          "pck": {**{str(t): ratio(supported[t], visible) for t in PCK_TOLERANCES}, "ci95": ci["pck"]},
                          "confidence_gated_pck": {**{str(t): ratio(confident_supported[t], visible) for t in PCK_TOLERANCES},
                                                   "ci95": ci["confidence_gated_pck"]}},
            "homography": {"frames": frames, "successful_fits": fits, "success_rate": ratio(fits, frames),
                           "ci95": ci["homography"]},
            "bounce_error_m": {**_errors(bounce_errors), "visible_labels": bounces,
                               "outside_frame_labels": out_of_frame_bounces, "ci95": ci["bounce_error_m"]},
            "clips": per_clip,
        }
    return _write(out, "court-benchmark.json", {
        "schema_version": "tennis-engine.court-benchmark.v1", "split": split.to_dict(),
        **provenance,
        "games_evaluated": sorted({clip.game for clip, label in audits if label is not None}),
        "label_source": "stability and white-line audited Hough pseudo-labels",
        "checkpoint": _checkpoint(checksum, state), "device": str(device), "seed": seed,
        "smoke": max_clips is not None or state["run_kind"] != "training" or not state["epoch"],
        "frames_per_clip": frames_per_clip, "fit_scope": "independent frames before temporal smoothing",
        "bootstrap": {"unit": "accepted_clip", "method": "percentile", "requested_replicates": bootstrap_replicates},
        "clip_label_sha256": clip_manifest(clips), "conditions": conditions,
    })


def _event_scores(counts: BounceCounts) -> dict[str, float | None]:
    return {**counts.scores(), "f1": ratio(2 * counts.tp, 2 * counts.tp + counts.fp + counts.fn)}


def event_metrics(clips: dict[str, tuple[list[int], list[int]]], tolerance: int,
                  draws: np.ndarray) -> dict[str, Any]:
    per_clip = {key: match_events(truth, predictions, tolerance) for key, (truth, predictions) in clips.items()}
    samples = list(per_clip.values())
    total = _pool_bounces(samples)
    scores = _event_scores(total)
    replicas = [_event_scores(_pool_bounces([samples[i] for i in draw])) for draw in draws]
    return {"counts": asdict(total), **scores, "ci95": _intervals(replicas, tuple(scores)),
            "per_clip": {key: asdict(counts) for key, counts in per_clip.items()}}


def _player_tracks(clip: Clip, calibration: Calibration, detector: PersonDetector) -> list[list[Player]]:
    start = clip.labels[0].frame
    tracks: list[list[Player]] = [[] for _ in range(clip.labels[-1].frame - start + 1)]
    tracker = PlayerTracker()
    for label in clip.labels:
        frame = label.frame - start
        tracks[frame] = tracker.update(detector.detect(read_image(clip, label)), calibration, frame)
    return tracks


def benchmark_events(
    data: Path, weights: Path, out: Path, *, split: GameSplit, device_choice: str,
    max_clips: int | None, seed: int, bootstrap_replicates: int, batch: int,
    trajectories_from: Path | None = None, labels: Path | None = None, player_weights: Path | None = None,
    player_clips_per_game: int | None = None,
) -> dict:
    provenance = run_metadata("TrackNet tennis dataset")
    if batch < 1 or bootstrap_replicates < 0:
        raise ValueError("Invalid event batch or bootstrap count")
    if player_clips_per_game is not None and (player_weights is None or player_clips_per_game < 1):
        raise ValueError("--player-clips-per-game requires --player-weights and a positive limit")
    if player_weights is not None and labels is None:
        raise ValueError("--player-weights requires --labels for player projection")
    device = _setup(device_choice, max_clips, seed)
    with weights.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model, state = load_event_model(file, device)
    clips = list_clips(data, split.test)[:max_clips]
    check_split(state, split, held_out=clips)
    tracks = annotated_trajectories(clips)
    runs = {"ground_truth": tracks, "corrupted_ground_truth": tracks}
    tracknet_sha256 = None
    if trajectories_from is not None:
        runs["tracknet"], tracknet_sha256 = predicted_trajectories(
            clips, trajectories_from, split, device, batch=batch, held_out=True)
    calibrations: dict[str, Calibration] = {}
    audit_hashes: dict[str, str] = {}
    players: dict[str, list[list[Player]]] = {}
    for clip in clips:
        label = court_label(labels, clip) if labels is not None else None
        if label is not None:
            calibrations[clip.key] = label.calibration
            audit_hashes[clip.key] = label.fingerprint
    if player_weights is not None:
        player_clips = [clip for clip in clips if clip.key in calibrations]
        if player_clips_per_game is not None:
            player_clips = [
                clip for game in split.test
                for clip in sorted((c for c in player_clips if c.game == game),
                                   key=lambda c: (len(c.labels), c.key))[:player_clips_per_game]
            ]
        if not player_clips:
            raise ValueError("Player-gated evaluation requires accepted court audits")
        detector = PersonDetector(device, player_weights)
        for clip in player_clips:
            players[clip.key] = _player_tracks(clip, calibrations[clip.key], detector)
            print(f"Player tracks evaluated for {clip.key}", flush=True)

    conditions: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    draws = (rng.integers(len(clips), size=(bootstrap_replicates, len(clips)))
             if len(clips) > 1 else np.empty((0, 0), dtype=int))
    for mode, inputs in runs.items():
        methods: dict[str, list] = {"learned": [], "heuristic_trajectory": []}
        if players:
            methods["heuristic_player_gated"] = []
        for i, item in enumerate(inputs):
            key = item.clip.key
            points = item.points
            if mode == "corrupted_ground_truth":
                points = corrupt_trajectory(points, LABEL_SIZE, np.random.default_rng([seed, i]))
            clean = clean_trajectory(points, frame_width=LABEL_SIZE[0], fps=DATASET_FPS)
            calibration = calibrations.get(key)
            lookup = (lambda _: calibration.image_to_court) if calibration is not None else None
            eligible = item.eligible & (item.status >= 0)
            learned = predict_events(model, points, LABEL_SIZE, device, homography_at=lookup,
                                     eligible=[p is not None for p in clean])
            actual = {kind: np.flatnonzero((item.status == status) & eligible).tolist()
                      for status, kind in ((1, "hit"), (2, "bounce"))}
            methods["learned"].append((key, actual, {
                kind: [event.frame for event in learned if event.kind == kind and eligible[event.frame]]
                for kind in actual}))
            bounces = detect_bounces(clean, frame_height=LABEL_SIZE[1], fps=DATASET_FPS)
            for method in methods:
                if method == "learned":
                    continue
                player_track = players.get(key) if method == "heuristic_player_gated" else None
                if method == "heuristic_player_gated" and player_track is None:
                    continue
                hits = detect_shots(clean, player_track, frame_width=LABEL_SIZE[0], fps=DATASET_FPS)
                suppressed = {hit.frame + offset for hit in hits for offset in range(-2, 3)}
                methods[method].append((key, actual, {
                    "hit": [hit.frame for hit in hits if eligible[hit.frame]],
                    "bounce": [event.frame for event in bounces
                               if eligible[event.frame] and event.frame not in suppressed],
                }))
        table = {}
        for method, rows in methods.items():
            method_draws = draws
            if method == "heuristic_player_gated":
                # Include a learned comparison on precisely the same clips.
                n = len(rows)
                method_draws = (np.random.default_rng(seed).integers(n, size=(bootstrap_replicates, n))
                                if n > 1 else np.empty((0, 0), dtype=int))
                selected = [row for row in methods["learned"] if row[0] in players]
                table["learned_on_player_subset"] = _event_table(selected, method_draws)
            table[method] = _event_table(rows, method_draws)
        conditions[mode] = table
    return _write(out, "event-benchmark.json", {
        "schema_version": "tennis-engine.event-benchmark.v1", "split": split.to_dict(),
        **provenance,
        "games_evaluated": sorted({clip.game for clip in clips}),
        "clip_label_sha256": clip_manifest(clips), "checkpoint": _checkpoint(checksum, state),
        "smoke": max_clips is not None or state["run_kind"] != "training" or not state["epoch"],
        "device": str(device), "seed": seed, "tracknet_sha256": tracknet_sha256,
        "event_thresholds": dict(zip(("hit", "bounce"), EVENT_THRESHOLDS)), "source_fps": DATASET_FPS,
        "court_clip_audits": audit_hashes, "player_gated_clips": list(players),
        "player_weights_sha256": _sha256(player_weights) if player_weights is not None else None,
        "player_clips_per_game_limit": player_clips_per_game,
        "bootstrap": {"unit": "clip", "method": "percentile", "requested_replicates": bootstrap_replicates},
        "protocol": {"unknown_status_rows": "excluded", "tracknet_warmup_and_gap_rows": "excluded",
                     "heuristic_trajectory": "direction-change hit detector with player gate disabled"},
        "conditions": conditions,
    })


def _event_table(rows: list[tuple[str, dict[str, list[int]], dict[str, list[int]]]],
                 draws: np.ndarray) -> dict[str, Any]:
    return {
        kind: {str(tolerance): event_metrics({key: (truth[kind], pred[kind]) for key, truth, pred in rows},
                                             tolerance, draws)
               for tolerance in EVENT_TOLERANCES}
        for kind in ("hit", "bounce")
    }
