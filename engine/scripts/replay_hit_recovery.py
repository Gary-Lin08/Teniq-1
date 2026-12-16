"""Development-only decoder comparison. No images, player boxes or homographies."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tennis_engine.ball import BallPoint
from tennis_engine.dataset import DATASET_FPS, LABEL_SIZE, list_clips
from tennis_engine.event_dataset import annotated_trajectories
from tennis_engine.events import load_event_model, predict_events
from tennis_engine.hit_decoding import HIT_THRESHOLD, RECOVERY_THRESHOLD, decode_strokes
from tennis_engine.metrics import BounceCounts, match_events
from tennis_engine.schema import Shot

DEV = ("clay_am_40s", "felix", "hard_pro_40s", "tennis_demo3")


def amateur(root):
    for name in DEV:
        fixture = json.loads((root / "fixtures" / f"{name}_event.json").read_text())
        labels = json.loads((root / "gt" / f"{name}.events_gt.json").read_text())
        truth = [e["frame"] for e in labels["events"] if e["label"] == "H"]
        points = [BallPoint(tuple(xy), 1. if real else .5, interpolated=not real) if xy else None
                  for xy, real in zip(fixture["kalman_centers"], fixture["kalman_is_real"], strict=True)]
        fps = fixture["fps"]
        yield name, points, (fixture["width"], fixture["height"]), fps, truth, round(.15 * fps)


def validation(root):
    for track in annotated_trajectories(list_clips(root, [8])):
        truth = [i for i, status in enumerate(track.status) if status == 1]
        yield track.clip.key, track.points, LABEL_SIZE, DATASET_FPS, truth, 4


def replay(model, clips):
    rows = {}
    for name, points, size, fps, truth, tolerance in clips:
        events = predict_events(model, points, size, torch.device("cpu"), fps=fps,
                                eligible=[p is not None for p in points], hit_threshold=RECOVERY_THRESHOLD)
        hits = [Shot(frame=e.frame, time_s=e.frame / fps, position_px=points[e.frame].xy,
                     player_id=None, reversal_deg=None, method="learned", confidence=e.confidence)
                for e in events if e.kind == "hit"]
        row = {}
        for mode in ("baseline", "recovery"):
            strokes = decode_strokes(
                [s for s in hits if s.confidence >= HIT_THRESHOLD], points, None,
                fps=fps, image_size=size, calibration_at=lambda _: None,
                recover_hits=mode == "recovery",
                recovery_proposals=[s for s in hits if s.confidence < HIT_THRESHOLD],
                bounce_frames=[e.frame for e in events if e.kind == "bounce"],
            )
            frames = [s.shot.frame for s in strokes]
            row[mode] = vars(match_events(truth, frames, tolerance))
            if mode == "baseline":
                baseline = set(frames)
            else:
                assert baseline.issubset(frames)
                row["added"] = sorted(set(frames) - baseline)
        rows[name] = row

    totals = {}
    for mode in ("baseline", "recovery"):
        counts = BounceCounts(*(sum(row[mode][key] for row in rows.values()) for key in ("tp", "fp", "fn")))
        totals[mode] = {**vars(counts), **counts.scores()}
    return {"pooled": totals, "clips": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--amateur-data", type=Path, help="Directory containing fixtures/ and gt/")
    parser.add_argument("--tracknet-data", type=Path, help="Directory containing game8/")
    args = parser.parse_args()
    if not args.amateur_data and not args.tracknet_data:
        parser.error("Provide at least one development dataset.")
    torch.set_num_threads(1)
    model, _ = load_event_model(args.weights, torch.device("cpu"))
    report = {"weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest()}
    if args.amateur_data:
        report["amateur"] = replay(model, amateur(args.amateur_data))
    if args.tracknet_data:
        report["validation"] = replay(model, validation(args.tracknet_data))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
