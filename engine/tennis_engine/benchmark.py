"""Run a native TrackNet checkpoint on labeled, game-level held-out clips."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .ball import BallPoint, clean_trajectory, decode_heatmap
from .benchmark_report import run_metadata
from .bounce import detect_bounces
from .coreml import CoreMLHeatmaps, ball_geometry
from .dataset import (
    DATASET_FPS, LABEL_SIZE, GameSplit, SplitName, TrackNetDataset, clip_manifest, list_clips, trailing_frame_indices,
)
from .metrics import ClipEvaluation, evaluate_clips, frame_outcomes, match_bounces, TOLERANCES
from .tracknet import load_model, model_input, resolve_device


@torch.inference_mode()
def benchmark(
    data: Path, weights: Path, out: Path, *, split: SplitName = "test",
    split_config: GameSplit | None = None, device_choice: str = "auto", batch: int = 2,
    max_clips: int | None = None, bootstrap_replicates: int = 2000, seed: int = 17,
    ball_package: Path | None = None, coreml_compute_units: str = "ALL",
) -> dict:
    """Evaluate raw decoded locations and bounces from the cleaned trajectory."""
    provenance = run_metadata("TrackNet tennis dataset")
    if batch < 1 or (max_clips is not None and max_clips < 1) or bootstrap_replicates < 0 or seed < 0:
        raise ValueError("Invalid benchmark configuration")
    device = resolve_device("cpu" if ball_package is not None else device_choice)
    cv2.setNumThreads(1)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    with weights.open("rb") as source:
        checkpoint_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        model, state = load_model(source, device)
    coreml = None
    if ball_package is not None:
        coreml = CoreMLHeatmaps(ball_package, coreml_compute_units)
        if (coreml.metadata.get("tennis_engine_model") != "tracknet"
                or coreml.metadata.get("checkpoint_sha256") != checkpoint_sha256
                or ball_geometry(coreml.metadata) != (model.input_size, model.outputs_per_window)):
            raise ValueError("Core ML package does not match the benchmark TrackNet checkpoint")
    trained_split = GameSplit.from_dict(state["split"])
    selected = split_config or trained_split
    if selected != trained_split:
        raise ValueError("Benchmark split config must match the checkpoint's declared game split")
    clips = list_clips(data, selected.games(split))[:max_clips]
    if split == "test":
        held_out = set(clip_manifest(clips).values())
        seen = set(state.get("training_labels", {}).values()) | set(state.get("validation_labels", {}).values())
        if held_out & seen:
            raise ValueError("A test label file duplicates one recorded in training or validation")
    dataset = TrackNetDataset(clips, with_targets=False, input_size=model.input_size,
                              outputs_per_window=model.outputs_per_window)
    eligible = [set(trailing_frame_indices(clip)) for clip in clips]
    if not all(eligible):
        missing = ", ".join(clip.key for clip, indices in zip(clips, eligible) if not indices)
        raise ValueError(f"No consecutive three-frame windows in these clips: {missing}")

    points: list[list[BallPoint | None]] = [[None] * len(clip.labels) for clip in clips]
    for images, _, windows in DataLoader(dataset, batch_size=batch):
        inputs = model_input(images, device)
        maps = (model(inputs).sigmoid().cpu().numpy() if coreml is None else
                np.concatenate([coreml.predict(sample[None]) for sample in inputs.numpy()], axis=0))
        for heatmap, index in zip(maps, windows.tolist()):
            clip_index, _ = dataset.windows[index]
            for frame, channel in zip(dataset.output_indices(index), heatmap):
                if frame in eligible[clip_index]:
                    points[clip_index][frame] = decode_heatmap(channel, LABEL_SIZE)

    evaluated = []
    for clip, track, scored in zip(clips, points, eligible):
        # Preserve JPEG frame numbers across missing labels so temporal windows cannot span them.
        origin = clip.labels[0].frame
        dense: list[BallPoint | None] = [None] * (clip.labels[-1].frame - origin + 1)
        for point, label in zip(track, clip.labels):
            dense[label.frame - origin] = point
        cleaned = clean_trajectory(dense, frame_width=LABEL_SIZE[0], fps=DATASET_FPS)
        bounce_frames = {item.frame + origin for item in detect_bounces(
            cleaned, frame_height=LABEL_SIZE[1], fps=DATASET_FPS)}
        evaluated.append(ClipEvaluation(
            clip.key,
            [label.point for i, label in enumerate(clip.labels) if i in scored],
            [point.xy if point is not None else None for i, point in enumerate(track) if i in scored],
            [label.frame for i, label in enumerate(clip.labels) if i in scored and label.status == 2],
            [label.frame for i, label in enumerate(clip.labels) if i in scored and label.frame in bounce_frames],
        ))
    per_clip = [{
        "clip": clip.key, "label_sha256": clip.label_sha256,
        "label_frames": len(clip.labels), "scored_frames": len(result.truth),
        "visible_frames": sum(point is not None for point in result.truth),
        "tracking_counts": {
            str(tolerance): asdict(frame_outcomes(result.truth, result.predictions, tolerance).counts)
            for tolerance in TOLERANCES
        },
        "bounce_counts": asdict(match_bounces(result.true_bounces, result.predicted_bounces)),
    } for clip, result in zip(clips, evaluated)]
    smoke = max_clips is not None or state.get("run_kind") != "training" or not state.get("epoch")
    report = {
        "schema_version": "tennis-engine.benchmark.v1",
        **provenance,
        "split": split, "game_split": selected.to_dict(), "games_evaluated": sorted({c.game for c in clips}),
        "clip_count": len(clips), "frames_scored": sum(len(result.truth) for result in evaluated),
        "frames_excluded": sum(item["label_frames"] - item["scored_frames"] for item in per_clip),
        "smoke": smoke, "device": str(device), "frame_size_px": LABEL_SIZE, "fps": DATASET_FPS,
        "backend": "coreml" if coreml is not None else "torch",
        "coreml_compute_units": coreml_compute_units if coreml is not None else None,
        "coreml_compute_precision": coreml.metadata.get("compute_precision") if coreml is not None else None,
        "checkpoint": {"sha256": checkpoint_sha256, "steps": state.get("steps", 0),
                       "arch": model.arch, "input_size": model.input_size, "outputs_per_window": model.outputs_per_window,
                       "completed_epochs": state.get("epoch", 0),
                       "base_channels": state["base_channels"], "run_kind": state.get("run_kind"),
                       "seed": state.get("seed")},
        "protocol": {"heatmap_threshold": 0.5, "tracking_input": "raw_decoded_points",
                     "scored_frames": "frames with two consecutive predecessors",
                     "in_frame_visibility_codes": [1, 2, 3], "bounce_target_status": 2,
                     "bounce_input": "cleaned_trajectory", "bounce_max_interpolated_gap_frames": 3},
        "clips": per_clip,
        **evaluate_clips(evaluated, bootstrap_replicates=bootstrap_replicates, seed=seed),
    }
    out.mkdir(parents=True, exist_ok=True)
    table = benchmark_markdown(report)
    with TemporaryDirectory(dir=out) as temporary:
        staging = Path(temporary)
        (staging / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "benchmark.md").write_text(table, encoding="utf-8")
        for name in ("benchmark.json", "benchmark.md"):
            (staging / name).replace(out / name)
    print(table, end="")
    return report


def benchmark_markdown(report: dict) -> str:
    """Render metric values and available clip-bootstrap intervals."""
    def cell(row: dict, key: str, percent: bool = True) -> str:
        value = row[key]
        if value is None:
            return "—"
        interval = row["ci95"][key]["interval"]
        fmt = ".1%" if percent else ".2f"
        if interval is None:
            return format(value, fmt)
        low, high = (format(bound, fmt) for bound in interval)
        return f"{value:{fmt}} [{low}, {high}]"

    split = report["split"]
    games = ", ".join(str(game) for game in report["games_evaluated"])
    lines = [
        "# TrackNet benchmark",
        "",
        f"Split **{split}**. Games **{games}**. "
        f"Clips **{report['clip_count']}**. Scored frames **{report['frames_scored']}**.",
        "",
    ]
    if report["smoke"]:
        lines.extend(["Smoke run. Use these values only to verify the pipeline.", ""])
    if report["bootstrap"]["replicates"]:
        lines.extend(["Brackets give 95% percentile intervals from resampling clips.", ""])
    elif report["clip_count"] == 1:
        lines.extend(["Clip-bootstrap intervals require at least two clips.", ""])
    lines.extend([
        "| Tolerance (px at 1280×720) | Precision | Recall | F1 | Accuracy | Mean TP error (px) | Median TP error (px) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tolerance, row in report["tracking"].items():
        values = [cell(row, key) for key in ("precision", "recall", "f1", "accuracy")]
        values.extend(cell(row, key, False) for key in ("mean_error_px", "median_error_px"))
        lines.append("| " + " | ".join([tolerance, *values]) + " |")
    bounce = report["bounce"]
    counts = bounce["counts"]
    lines.extend([
        "", "| Bounce tolerance | Precision | Recall | TP | FP | FN |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| ±2 frames | {cell(bounce, 'precision')} | {cell(bounce, 'recall')} | "
        f"{counts['tp']} | {counts['fp']} | {counts['fn']} |",
        "", "An em dash marks an undefined metric.", "",
    ])
    return "\n".join(lines)
