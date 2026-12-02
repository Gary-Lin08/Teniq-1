"""Clip-local event supervision from annotations or native TrackNet predictions."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .ball import BallPoint, decode_heatmap
from .court_dataset import court_label
from .dataset import LABEL_SIZE, Clip, GameSplit, TrackNetDataset
from .events import HomographyAt, corrupt_trajectory, trajectory_features
from .peak_dataset import PeakDataset
from .tracknet import load_model, model_input

IGNORE_STATUS = -100


@dataclass(frozen=True)
class TrajectoryClip:
    clip: Clip
    points: list[BallPoint | None]
    status: np.ndarray
    eligible: np.ndarray


def annotated_trajectories(clips: Sequence[Clip]) -> list[TrajectoryClip]:
    tracks = []
    for clip in clips:
        start = clip.labels[0].frame
        length = clip.labels[-1].frame - start + 1
        points: list[BallPoint | None] = [None] * length
        status = np.full(length, IGNORE_STATUS, dtype=np.int64)
        eligible = np.zeros(length, dtype=bool)
        for label in clip.labels:
            index = label.frame - start
            if label.point is not None:
                points[index] = BallPoint(label.point, 1.)
            # Missing status is unlabelled, including any blank visible rows.
            if label.status is not None:
                status[index] = label.status
            eligible[index] = True
        tracks.append(TrajectoryClip(clip, points, status, eligible))
    return tracks


def peak_trajectories(clips: Sequence[Clip], peaks: PeakDataset) -> list[TrajectoryClip]:
    tracks = []
    for track in annotated_trajectories(clips):
        cached = peaks.clips[track.clip.key]
        cached.check_labels(track.clip)
        if (cached.frames[0] != track.clip.labels[0].frame or len(cached.frames) != len(track.points)
                or cached.game != track.clip.game):
            raise ValueError(f"Cached peaks do not match timeline for {track.clip.key}")
        tracks.append(TrajectoryClip(track.clip, cached.clean(), track.status, track.eligible & cached.eligible()))
    return tracks


def check_split(state: dict[str, Any], split: GameSplit, *, held_out: Sequence[Clip] = ()) -> None:
    if GameSplit.from_dict(state.get("split", {})) != split:
        raise ValueError("The checkpoint's declared game split must match the requested split")
    seen = set(state.get("training_labels", {}).values()) | set(state.get("validation_labels", {}).values())
    if seen & {clip.label_sha256 for clip in held_out}:
        raise ValueError("A held-out label file duplicates a training or validation label file")


def predicted_trajectories(
    clips: Sequence[Clip], checkpoint: Path, split: GameSplit, device: torch.device,
    *, batch: int, held_out: bool,
) -> tuple[list[TrajectoryClip], str]:
    tracks, fingerprint, _ = tracknet_predictions(clips, checkpoint, split, device, batch=batch, held_out=held_out)
    return tracks, fingerprint


@torch.inference_mode()
def tracknet_predictions(
    clips: Sequence[Clip], checkpoint: Path, split: GameSplit, device: torch.device,
    *, batch: int, held_out: bool,
) -> tuple[list[TrajectoryClip], str, bool]:
    with checkpoint.open("rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model, state = load_model(file, device)
    check_split(state, split, held_out=clips if held_out else ())
    dataset = TrackNetDataset(clips, with_targets=False, input_size=model.input_size,
                              outputs_per_window=model.outputs_per_window)
    tracks = annotated_trajectories(clips)
    with_windows = {clip_index for clip_index, _ in dataset.windows}
    if len(with_windows) != len(clips):
        missing = ", ".join(clip.key for i, clip in enumerate(clips) if i not in with_windows)
        raise ValueError(f"No consecutive three-frame windows in these clips: {missing}")
    for track in tracks:
        track.points[:] = [None] * len(track.points)
        track.eligible[:] = False
    for images, _, indices in DataLoader(dataset, batch_size=batch):
        heatmaps = model(model_input(images, device)).sigmoid().cpu().numpy()
        for heatmap, index in zip(heatmaps, indices.tolist()):
            clip_index, _ = dataset.windows[index]
            track = tracks[clip_index]
            for label_index, channel in zip(dataset.output_indices(index), heatmap):
                frame = track.clip.labels[label_index].frame - track.clip.labels[0].frame
                track.points[frame] = decode_heatmap(channel, LABEL_SIZE)
                track.eligible[frame] = True
    bounded = state.get("run_kind") != "training" or not state.get("epoch")
    return tracks, fingerprint, bounded


class EventDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, tracks: Sequence[TrajectoryClip], *, labels: Path | None,
                 augment: bool, predicted: bool, seed: int, fill_gaps: bool = True) -> None:
        self.tracks, self.augment, self.predicted = tracks, augment, predicted
        self.seed, self.epoch = seed, 0
        self.fill_gaps = fill_gaps
        self.courts = [court_label(labels, item.clip) if labels is not None else None for item in tracks]
        self.manifest = {item.clip.key: label.fingerprint for item, label in zip(tracks, self.courts)
                         if label is not None}

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        track = self.tracks[index]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        points = track.points
        if not self.predicted and (rng.random() < .85 if self.augment else index % 2):
            points = corrupt_trajectory(points, LABEL_SIZE, rng)
        court = self.courts[index]
        lookup: HomographyAt | None = None
        if court is not None and (not self.augment or rng.random() < .7):
            matrix = court.calibration.image_to_court
            lookup = lambda _: matrix
        features = trajectory_features(points, LABEL_SIZE, lookup, fill_gaps=self.fill_gaps)
        target = np.where(track.eligible, track.status, IGNORE_STATUS)
        return torch.from_numpy(features.T.copy()), torch.from_numpy(target)


def collate_trajectories(samples: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    length = max(target.numel() for _, target in samples)
    features = torch.zeros((len(samples), samples[0][0].shape[0], length))
    targets = torch.full((len(samples), length), IGNORE_STATUS)
    for i, (sample, target) in enumerate(samples):
        features[i, :, :len(target)] = sample
        targets[i, :len(target)] = target
    return features, targets
