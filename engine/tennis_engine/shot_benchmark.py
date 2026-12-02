"""Interactively label candidate shots and benchmark saved labels."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_args

import cv2
import numpy as np
from pydantic import Field, TypeAdapter

from .benchmark_report import run_metadata
from .metrics import _intervals, ratio
from .schema import Analysis, EngineModel, ShotType
from .video import open_video

TYPES = get_args(ShotType)


class Label(EngineModel):
    frame: int = Field(ge=0)
    type: ShotType


class Labels(EngineModel):
    video: str | None = None
    dataset: str | None = None
    split: str | None = None
    labels: list[Label]


def read_labels(path: Path) -> Labels:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return Labels(labels=TypeAdapter(list[Label]).validate_python(data))
    return Labels.model_validate(data)


def label_shots(
    video: Path, analysis: Analysis, out: Path, *, dataset: str | None = None, split: str | None = None,
) -> Labels:
    shots = {shot.frame: shot for shot in analysis.shots or ()}
    if not shots:
        raise ValueError("The analysis contains no shot candidates to label")
    if out.exists():
        previous = read_labels(out)
        if previous.video not in (None, analysis.video.filename):
            raise ValueError("Existing labels are for a different analysis video")
        if any(label.frame not in shots for label in previous.labels):
            raise ValueError("An existing label does not match a candidate in this analysis")
        dataset, split = dataset or previous.dataset, split or previous.split
        labels = {item.frame: item for item in previous.labels}
    else:
        labels = {}
    out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> Labels:
        result = Labels(video=analysis.video.filename, dataset=dataset, split=split,
                        labels=[labels[frame] for frame in sorted(labels)])
        with TemporaryDirectory(dir=out.parent) as temporary:
            staged = Path(temporary) / "labels.json"
            staged.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
            staged.replace(out)
        return result

    pending = set(shots) - labels.keys()
    if not pending:
        return save()
    with TemporaryDirectory(prefix="tennis-shot-review-") as temp, open_video(video) as (_, frames):
        for frame, image in enumerate(frames):
            if frame not in pending:
                continue
            if image.shape[:2] != (analysis.video.height_px, analysis.video.width_px):
                raise ValueError("Source video dimensions do not match the analysis")
            shot = shots[frame]
            preview = Path(temp) / f"shot-{frame}.jpg"
            cv2.circle(image, tuple(map(round, shot.position_px)), 12, (0, 222, 244), 2)
            if not cv2.imwrite(str(preview), image):
                raise ValueError("Could not write the shot preview image")
            print(f"Frame {frame}. Open preview {preview} or review the source video.")
            while True:
                try:
                    selected = input(f"{'/'.join(TYPES)}, enter to skip, or q to save and quit: ").strip().lower()
                except EOFError:
                    return save()
                if selected in TYPES or selected in ("", "q"):
                    break
            if selected == "q":
                return save()
            if selected:
                labels[frame] = Label(frame=frame, type=selected)
                save()
            pending.remove(frame)
            if not pending:
                break
    if pending:
        raise ValueError("Source video ended before the analysis shot frames")
    return save()


def benchmark_shots(labels: Labels, analysis: Analysis, *, replicates: int = 2000, seed: int = 17) -> dict:
    if replicates < 0 or seed < 0:
        raise ValueError("Bootstrap count and seed must be nonnegative")
    if not labels.labels:
        raise ValueError("No labelled shots are available")
    if labels.video not in (None, analysis.video.filename):
        raise ValueError("Labels and analysis refer to different videos")
    frames = [item.frame for item in labels.labels]
    if any(frame >= analysis.video.frames for frame in frames) or len(set(frames)) != len(frames):
        raise ValueError("Labels must have unique frame indices within the analysis video")
    by_frame = {shot.frame: shot.classification.type if shot.classification else "unknown"
                for shot in analysis.shots or ()}
    rally_of = {frame: rally.rally_id for rally in analysis.rallies or () for frame in rally.shot_frames or ()}
    groups = defaultdict(lambda: np.zeros((len(TYPES), len(TYPES)), dtype=np.int64))
    for item in labels.labels:
        # Unassigned labels share a group rather than assuming independent observations.
        groups[rally_of.get(item.frame)][TYPES.index(item.type), TYPES.index(by_frame.get(item.frame, "unknown"))] += 1
    samples = np.stack(list(groups.values()))
    matrix = samples.sum(axis=0)
    draws = (np.random.default_rng(seed).integers(len(samples), size=(replicates, len(samples)))
             if len(samples) > 1 else [])
    replicas = [samples[draw].sum(axis=0) for draw in draws]

    def scores(table: np.ndarray, i: int) -> dict:
        return {"precision": ratio(int(table[i, i]), int(table[:, i].sum())),
                "recall": ratio(int(table[i, i]), int(table[i, :].sum()))}

    rows = {}
    for index, kind in enumerate(TYPES):
        rows[kind] = {"support": int(matrix[index, :].sum()), **scores(matrix, index),
                      "ci95": _intervals([scores(row, index) for row in replicas], ("precision", "recall"))}
    return {"schema_version": "tennis-engine.shot-benchmark.v1",
            **run_metadata(labels.dataset or analysis.video.filename), "split": labels.split,
            "class_order": TYPES, "confusion_matrix": matrix.tolist(), "classes": rows,
            "bootstrap": {"unit": "observed_rally", "groups": len(samples), "replicates": len(replicas), "seed": seed}}
