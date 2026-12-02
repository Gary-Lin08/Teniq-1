"""Replay cached peaks and audit court visibility on the fixed TrackNet split."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np

from .ball import clean_trajectory
from .bounce import detect_bounces
from .court_dataset import court_label
from .court_keypoints import fit_keypoints, load_court_model, predict_keypoints
from .court_track import COURT_STRIDE, CameraCuts, CourtSampler, CourtTrack
from .court_visibility import court_verdict, validate_court
from .dataset import DATASET_FPS, LABEL_SIZE, GameSplit, list_clips
from .e1_benchmarks import _event_table
from .event_dataset import TrajectoryClip, annotated_trajectories, check_split
from .events import load_event_model, predict_events
from .line_benchmark import LINE_K, REFERENCE_NOTE, _evaluate_clip, summarize_line_calls
from .metrics import ClipEvaluation, evaluate_clips
from .peak_dataset import PeakDataset
from .plausibility import plausible_bounce, plausible_hits
from .players import PLAYER_SHORT_SIDE, PLAYER_STRIDE, PersonDetector, interpolate_players, player_keyframes
from .schema import Shot
from .shots import detect_shots, shot_candidates
from .trajectory import TrajectoryConfig
from .uncertainty import BallSigmaCalibration, fit_quality_sigma, inference_device, write_json


def _xy(point):
    return point.xy if point is not None else None


def ball_benchmark(peaks, test, cleaned, out, *, replicates, seed, baseline):
    comparisons = {"raw_top1_replay": [], "cleaned": []}
    for key in test:
        clip = peaks.clips[key]
        eligible = clip.eligible()
        truth = [p for p, use in zip(clip.truth, eligible) if use]
        for mode, points in zip(comparisons, (clip.raw(), cleaned[key]), strict=True):
            pred = [_xy(p) for p, use in zip(points, eligible) if use]
            comparisons[mode].append(ClipEvaluation(key, truth, pred))
    summaries = {mode: evaluate_clips(rows, bootstrap_replicates=replicates, seed=seed)
                 for mode, rows in comparisons.items()}
    report = {
        "tracknet_sha256": peaks.tracknet_sha256, "peak_export_sha256": peaks.sha256,
        "test_games": peaks.split.test, "tuning_games": peaks.split.train + peaks.split.validation,
        "parameters": asdict(TrajectoryConfig()), "clips": len(test),
        "frames": sum(len(row.truth) for row in comparisons["cleaned"]),
        "bootstrap": summaries["cleaned"]["bootstrap"],
        "protocol": "Raw replay thresholds top components at 0.50 on the export mask; "
                    "the original benchmark used a separate 0.50 component mask and compactness filter.",
        **{mode: scores["tracking"]["5"] for mode, scores in summaries.items()},
    }
    if baseline is not None:
        original = json.loads(baseline.read_bytes())
        if (original["checkpoint"]["sha256"] != peaks.tracknet_sha256
                or tuple(original["games_evaluated"]) != peaks.split.test
                or original["frames_scored"] != report["frames"]):
            raise ValueError("Original ball benchmark does not match the held-out export")
        report["original_tracknet_decoder"] = original["tracking"]["5"]
    write_json(out / "trajectory.json", report)


def event_benchmark(peaks, test, cleaned, labels, weights, device, out, *, replicates, seed,
                    player_tracks=None, court_tracks=None, checkpoint_clips=()):
    with weights.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model, state = load_event_model(file, device)
    check_split(state, peaks.split, held_out=checkpoint_clips)
    rows = {}
    for key in test:
        clip = peaks.clips[key]
        mask = clip.eligible() & np.asarray([s is not None for s in clip.status])
        actual = {kind: [i for i, status in enumerate(clip.status) if status == code and mask[i]]
                  for kind, code in (("hit", 1), ("bounce", 2))}
        audit = labels.get(key)
        fit_at = lambda _: audit.calibration if audit is not None else None
        for mode in ("raw", "cleaned", "cleaned_plausibility", "cleaned_production"):
            if mode == "cleaned_production" and court_tracks is None:
                continue
            raw = mode == "raw"
            gated = mode.startswith("cleaned_")
            if mode == "cleaned_production":
                lookup = court_tracks[key].calibration_at
                tracks = player_tracks.get(key) if player_tracks is not None else None
            else:
                lookup, tracks = fit_at, None
            points = clip.raw() if raw else cleaned[key]
            track = clean_trajectory(points, frame_width=LABEL_SIZE[0], fps=DATASET_FPS) if raw else points
            events = predict_events(model, points, LABEL_SIZE, device, fill_gaps=raw,
                                    homography_at=lambda i: fit.image_to_court if (fit := lookup(i)) else None,
                                    eligible=[p is not None for p in track])
            learned_hits = [Shot(frame=e.frame, time_s=None, player_id=None, position_px=track[e.frame].xy,
                                 reversal_deg=None, confidence=e.confidence, method="learned")
                            for e in events if e.kind == "hit"]
            shot_options = {"frame_width": LABEL_SIZE[0], "fps": DATASET_FPS}
            heuristic_hits = (shot_candidates(track, **shot_options) if gated
                              else detect_shots(track, None, **shot_options))
            methods = {
                "learned": (learned_hits, [e.frame for e in events if e.kind == "bounce"]),
                "heuristic_trajectory": (heuristic_hits, [e.frame for e in detect_bounces(
                    track, frame_height=LABEL_SIZE[1], fps=DATASET_FPS)]),
            }
            for method, (hits, bounces) in methods.items():
                if gated:
                    if mode == "cleaned_production" or audit is not None:
                        hits = [hit for hit in hits if lookup(hit.frame) is not None]
                        bounces = [f for f in bounces if plausible_bounce(track[f], lookup(f))]
                    hits = plausible_hits(hits, track, tracks, fps=DATASET_FPS)
                if method == "heuristic_trajectory":
                    nearby = {hit.frame + offset for hit in hits for offset in range(-2, 3)}
                    bounces = [frame for frame in bounces if frame not in nearby]
                predicted = {"hit": [hit.frame for hit in hits if mask[hit.frame]],
                             "bounce": [frame for frame in bounces if mask[frame]]}
                rows.setdefault(mode, {}).setdefault(method, []).append((key, actual, predicted))

    draws = np.random.default_rng(seed).integers(len(test), size=(replicates, len(test)))
    write_json(out / "events.json", {
        "test_games": peaks.split.test, "clips": len(test), "bootstrap_replicates": replicates,
        "tracknet_sha256": peaks.tracknet_sha256, "event_weights_sha256": digest,
        "event_checkpoint_cleaned_input": "trajectory_cleaning" in state,
        "audited_clips": sum(labels.get(key) is not None for key in test),
        "protocol": {
            "raw": "Top-one peak replay with original event preparation.",
            "cleaned": "Linked trajectory with the same event model and audit homographies.",
            "cleaned_plausibility": "Court plausibility where audits exist, hit spacing, player reach unverified.",
            "cleaned_production": ("Learned court visibility and hit spacing with stride player reach checks."
                                   if player_tracks is not None else
                                   "Learned court visibility and hit spacing, player reach unverified."),
        },
        "conditions": {mode: {method: _event_table(items, draws) for method, items in methods.items()}
                       for mode, methods in rows.items()},
    })


def line_benchmark(peaks, splits, labels, cleaned, out, *, replicates, seed, raw_sigma):
    pixel_pairs = [(p, truth) for key, clip in peaks.clips.items() if clip.game in peaks.split.train
                   for p, truth, use in zip(cleaned[key], clip.truth, clip.eligible())
                   if use and p is not None and truth is not None]
    fitted = fit_quality_sigma(pixel_pairs, tracknet_sha256=peaks.tracknet_sha256)
    audited = {key: label for key, label in labels.items() if label is not None}

    def evaluate(partition, sigma, clean):
        samples, details = [], []
        for truth in annotated_trajectories(splits[partition]):
            key = truth.clip.key
            if key not in audited:
                continue
            peak = peaks.clips[key]
            points = cleaned[key] if clean else peak.raw()
            prediction = TrajectoryClip(truth.clip, points, truth.status, peak.eligible())
            rows, detail = _evaluate_clip(truth, prediction, audited[key], sigma=sigma, seed=seed,
                                          already_clean=clean)
            samples.append(rows)
            details.append(detail)
        return samples, details

    # Fit the interval multiplier on game 8 only. The finite-sample rank
    # correction counts one extra future observation when choosing the cutoff.
    choices = []
    for cutoff in (.35, .45, .50, .55, .60):
        sigma = fitted.model_copy(update={"min_quality": cutoff})
        samples, _ = evaluate("validation", sigma, True)
        scores = sorted(abs(s.reference_distance_m - s.predicted_distance_m) / (LINE_K * s.sigma_m)
                        for clip in samples for s in clip if s.sigma_m and s.predicted_distance_m is not None)
        rank = int(np.ceil(.95 * (len(scores) + 1))) - 1
        if rank >= len(scores):
            continue
        sigma = sigma.model_copy(update={"interval_scale": max(1., float(scores[rank]) * (1 + 1e-9))})
        validation, _ = evaluate("validation", sigma, True)
        summary = summarize_line_calls(validation, bootstrap_replicates=0, seed=seed)["metrics"]
        calls = summary["intervals_and_calls"]
        # Prefer correct decisive calls per reference, accounting for abstentions.
        n_decisive = calls["calls"] * (1 - calls["uncertain_rate"])
        utility = n_decisive * (calls["agreement_among_decisive"] or 0)
        choices.append((utility, calls["intervals"], -cutoff, sigma))
    if not choices:
        raise ValueError("Too few paired validation bounce intervals to fit 95% coverage")
    _, _, _, sigma = max(choices, key=lambda choice: choice[:3])
    write_json(out / "ball_sigma.json", {
        **sigma.model_dump(), "pixel_fit_games": peaks.split.train, "interval_fit_games": peaks.split.validation,
        "trajectory_parameters": asdict(TrajectoryConfig()), "pixel_fit_pairs": len(pixel_pairs),
    })
    report = {"protocol": REFERENCE_NOTE, "event_anchor": "labelled_status_2_frame",
              "pixel_fit_games": peaks.split.train, "interval_fit_games": peaks.split.validation,
              "test_games": peaks.split.test, "sigma": sigma.model_dump(), "conditions": {}}
    original = BallSigmaCalibration.load(raw_sigma) if raw_sigma is not None else None
    if original is not None and original.tracknet_sha256 not in (None, peaks.tracknet_sha256):
        raise ValueError("Raw sigma model was fitted with a different TrackNet checkpoint")
    for partition in ("validation", "test"):
        report["conditions"][partition] = {}
        for mode, calibration, clean in (("raw_replay", original, False), ("cleaned", sigma, True)):
            samples, details = evaluate(partition, calibration, clean)
            report["conditions"][partition][mode] = {
                **summarize_line_calls(samples, bootstrap_replicates=replicates, seed=seed), "per_clip": details,
            }
    write_json(out / "line-calls.json", report)


def court_benchmark(clips, weights, device, out, *, player_weights=None):
    model, state = load_court_model(weights, device)
    check_split(state, GameSplit(), held_out=clips)
    detector = (PersonDetector(device, player_weights, short_side=PLAYER_SHORT_SIDE)
                if player_weights is not None else None)
    report, tracks, players = {}, {}, {}
    for clip in clips:
        count = clip.labels[-1].frame - clip.labels[0].frame + 1
        anchors = player_keyframes(0, count, PLAYER_STRIDE)
        detected = {}
        scenes = []
        cuts = CameraCuts()

        def infer(image):
            fit = fit_keypoints(*predict_keypoints(model, image, device), LABEL_SIZE)
            return fit if fit is not None and validate_court(fit.calibration, image).accepted else None

        sampler = CourtSampler(COURT_STRIDE, LABEL_SIZE, infer)
        start = 0
        scene_starts = [0]
        for label in clip.labels:
            i = label.frame - clip.labels[0].frame
            image = cv2.imread(str(clip.path / label.file_name))
            if image is None:
                raise ValueError(f"Could not read frame {clip.key}/{label.file_name}")
            if image.shape[1::-1] != LABEL_SIZE:
                image = cv2.resize(image, LABEL_SIZE, interpolation=cv2.INTER_AREA)
            if cuts.update(image):
                scenes.extend(sampler.finish(start, i - 1, LABEL_SIZE, min_fits=2))
                sampler = CourtSampler(COURT_STRIDE, LABEL_SIZE, infer)
                start = i
                scene_starts.append(i)
            sampler.update(i, image, cuts.moving)
            if detector is not None and i in anchors:
                detected[i] = detector.detect(image)
        scenes.extend(sampler.finish(start, count - 1, LABEL_SIZE, min_fits=2))
        good = [s for s in scenes if s.keyframes]
        calibrated = sum(s.end_frame - s.start_frame + 1 for s in good)
        verdict = court_verdict(calibrated, count)
        court = CourtTrack(good if verdict == "visible" else [])
        tracks[clip.key] = court
        if detector is not None:
            players[clip.key] = interpolate_players(detected, court, count, PLAYER_STRIDE, scene_starts)
        report[clip.key] = {"frames": count, "calibrated": calibrated, "verdict": verdict}
    n = sum(item["frames"] for item in report.values())
    calibrated = sum(item["calibrated"] for item in report.values())
    write_json(out / "court.json", {"test_games": [9, 10], "clips": len(report), "frames": n,
                                    "calibrated_frames": calibrated, "calibrated_fraction": calibrated / n,
                                    "per_clip": report})
    return tracks, players if detector is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--event-weights", type=Path)
    parser.add_argument("--data", type=Path, help="TrackNet dataset root")
    parser.add_argument("--labels", type=Path, help="Court audit root")
    parser.add_argument("--court-weights", type=Path, help="Also evaluate full-frame test court visibility")
    parser.add_argument("--player-weights", type=Path, help="Also evaluate stride player reach on test")
    parser.add_argument("--raw-sigma", type=Path)
    parser.add_argument("--ball-baseline", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps", "auto"))
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if (args.labels is not None or args.court_weights is not None) and args.data is None:
        parser.error("--labels and --court-weights require --data")
    if args.player_weights is not None and args.court_weights is None:
        parser.error("--player-weights requires --court-weights")
    peaks = PeakDataset.load(args.peaks)
    if peaks.split != GameSplit():
        parser.error("Accuracy evaluation requires the standard game split")
    test = [key for key, clip in peaks.clips.items() if clip.game in peaks.split.test]
    cleaned = {key: clip.clean() for key, clip in peaks.clips.items()
               if args.labels is not None or key in test}
    bootstrap = dict(replicates=args.bootstrap_replicates, seed=args.seed)
    ball_benchmark(peaks, test, cleaned, args.out, baseline=args.ball_baseline, **bootstrap)
    device = inference_device(args.device)
    splits = {}
    labels = {}
    if args.data is not None:
        splits = {part: list_clips(args.data, getattr(peaks.split, part)) for part in ("validation", "test")}
        if set(test) != {clip.key for clip in splits["test"]}:
            raise ValueError("Cached peaks and dataset must contain the same complete held-out clips")
        for clips in splits.values():
            for clip in clips:
                peaks.clips[clip.key].check_labels(clip)
                if args.labels is not None:
                    labels[clip.key] = court_label(args.labels, clip)
    if args.labels is not None:
        line_benchmark(peaks, splits, labels, cleaned, args.out, raw_sigma=args.raw_sigma, **bootstrap)
    if args.event_weights is not None:
        event_benchmark(peaks, test, cleaned, labels, args.event_weights, device, args.out,
                        checkpoint_clips=splits.get("test", ()), **bootstrap)
    if args.court_weights is not None:
        court, players = court_benchmark(splits["test"], args.court_weights, device, args.out,
                                         player_weights=args.player_weights)
        if args.event_weights is not None:
            event_benchmark(peaks, test, cleaned, labels, args.event_weights, device, args.out,
                            court_tracks=court, player_tracks=players, checkpoint_clips=splits["test"], **bootstrap)


if __name__ == "__main__":
    main()
