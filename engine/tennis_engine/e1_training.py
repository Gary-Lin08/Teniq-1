"""Training loops for court keypoints and trajectory events."""

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .court_dataset import CourtDataset
from .court_keypoints import COURT_FORMAT, CourtKeypointNet
from .dataset import clip_manifest, list_clips
from .event_dataset import (
    EventDataset, annotated_trajectories, check_split, collate_trajectories, peak_trajectories, predicted_trajectories,
)
from .events import EVENT_FORMAT, EventNet
from .peak_dataset import PeakDataset
from .tracknet import resolve_device
from .trajectory import TrajectoryConfig
from .training import TrainingConfig, _atomic_save, _autocast, _configure

Dataset = CourtDataset | EventDataset


@dataclass(frozen=True)
class E1TrainingConfig(TrainingConfig):
    labels: Path | None = None
    frames_per_clip: int = 24
    trajectories_from: Path | None = None
    initialize_from: Path | None = None
    peaks: Path | None = None


def _court_loss(logits: Tensor, targets: Tensor) -> Tensor:
    weights = 1 + 128 * targets
    losses = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    return (weights * losses).sum() / weights.sum()


def _event_loss(logits: Tensor, targets: Tensor) -> Tensor:
    weights = logits.new_tensor([1., 24., 24.], dtype=torch.float32)
    losses = F.cross_entropy(logits.float(), targets, weight=weights, reduction="sum")
    normalizer = (targets == 0).sum() + 24 * (targets > 0).sum()
    return losses / normalizer.clamp(min=1)


def train_court(config: E1TrainingConfig) -> Path:
    if config.labels is None or config.frames_per_clip < 1:
        raise ValueError("Court training requires --labels and a positive --frames-per-clip")
    return _train(config, court=True)


def train_events(config: E1TrainingConfig) -> Path:
    return _train(config, court=False)


def _train(config: E1TrainingConfig, *, court: bool) -> Path:
    if (min(config.epochs, config.batch, config.base_channels) < 1
            or min(config.workers, config.checkpoint_every) < 0 or not 0 <= config.seed < 2**32
            or not math.isfinite(config.learning_rate) or config.learning_rate <= 0
            or (config.max_steps is not None and config.max_steps < 1)):
        raise ValueError("Invalid training configuration")
    last = config.out / "last.pt"
    if last.exists() and (config.resume is None or config.resume.resolve() != last.resolve()):
        raise ValueError("Existing output may only be resumed from its last.pt")
    if config.resume is not None and config.initialize_from is not None:
        raise ValueError("Choose either --resume or --initialize-from")
    device = resolve_device(config.device)
    _configure(config.seed, device)
    train_clips = list_clips(config.data, config.split.train)
    val_clips = list_clips(config.data, config.split.validation)
    train_manifest, val_manifest = clip_manifest(train_clips), clip_manifest(val_clips)
    if set(train_manifest.values()) & set(val_manifest.values()):
        raise ValueError("Training and validation share a duplicate label file")
    fingerprint = None
    training: Dataset
    validation: Dataset
    loss_fn: Callable[[Tensor, Tensor], Tensor]
    model: nn.Module
    if court:
        assert config.labels is not None
        training = CourtDataset(train_clips, config.labels, config.frames_per_clip, augment=True, seed=config.seed)
        validation = CourtDataset(val_clips, config.labels, config.frames_per_clip, augment=False, seed=config.seed)
        model = CourtKeypointNet(config.base_channels)
        loss_fn = _court_loss
        format_name = COURT_FORMAT
    else:
        if config.peaks is not None:
            if config.trajectories_from is not None:
                raise ValueError("Choose either --peaks or --trajectories-from")
            peaks = PeakDataset.load(config.peaks)
            if peaks.split != config.split:
                raise ValueError("Peak export split must match event training split")
            train_tracks, val_tracks = peak_trajectories(train_clips, peaks), peak_trajectories(val_clips, peaks)
            fingerprint = peaks.sha256
        elif config.trajectories_from is None:
            train_tracks = annotated_trajectories(train_clips)
            val_tracks = annotated_trajectories(val_clips)
        else:
            tracks, fingerprint = predicted_trajectories(train_clips + val_clips, config.trajectories_from,
                                                         config.split, device, batch=config.batch, held_out=False)
            train_tracks, val_tracks = tracks[:len(train_clips)], tracks[len(train_clips):]
        settings = dict(labels=config.labels, predicted=fingerprint is not None, seed=config.seed,
                        fill_gaps=config.peaks is None)
        training = EventDataset(train_tracks, augment=True, **settings)
        validation = EventDataset(val_tracks, augment=False, **settings)
        model = EventNet(config.base_channels)
        loss_fn = _event_loss
        format_name = EVENT_FORMAT
    if not len(training) or not len(validation):
        raise ValueError("Training and validation both need eligible examples")
    provenance = {
        "format": format_name, "split": config.split.to_dict(),
        "training_labels": train_manifest, "validation_labels": val_manifest,
        "training_court_audits": training.manifest, "validation_court_audits": validation.manifest,
        "trajectories_sha256": fingerprint, "frames_per_clip": config.frames_per_clip if court else None,
        "base_channels": config.base_channels, "seed": config.seed, "batch": config.batch,
        "learning_rate": config.learning_rate,
    }
    if config.peaks is not None and not court:
        provenance.update(trajectory_cleaning=asdict(TrajectoryConfig()), tracknet_sha256=peaks.tracknet_sha256)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    epoch = cursor = step = seen = 0
    total_loss = 0.
    best_loss = None
    initial_run = None
    if config.resume is not None:
        state = torch.load(config.resume, map_location="cpu", weights_only=True)
        if any(state.get(key) != value for key, value in provenance.items()):
            raise ValueError("Resume requires the original split, data, architecture and training settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        epoch, cursor, step = state["epoch"], state["batch_index"], state["steps"]
        seen, total_loss, best_loss = state["seen"], state["train_loss_sum"], state["best_validation_loss"]
        initial_run = state.get("initialize_from_sha256")
    elif config.initialize_from is not None:
        with config.initialize_from.open("rb") as file:
            initial_run = hashlib.file_digest(file, "sha256").hexdigest()
            file.seek(0)
            state = torch.load(file, map_location="cpu", weights_only=True)
        check_split(state, config.split)
        if any(state.get(key) != provenance[key] for key in
               ("format", "base_channels", "training_labels", "validation_labels")):
            raise ValueError("Initialization requires a matching event architecture and split label manifests")
        model.load_state_dict(state["model"])
    if epoch >= config.epochs or (config.max_steps is not None and step >= config.max_steps):
        raise ValueError("Raise the epoch or step limit above the checkpoint cursor")

    def loader(data: Dataset, indices: list[int] | range) -> DataLoader:
        return DataLoader(Subset(data, indices), batch_size=config.batch, num_workers=config.workers,
                          collate_fn=None if court else collate_trajectories, pin_memory=device.type == "cuda",
                          generator=torch.Generator().manual_seed(config.seed))

    def batch_loss(features: Tensor, targets: Tensor) -> Tensor:
        features = features.to(device, dtype=torch.float32, non_blocking=True)
        if court:
            features.div_(255)
        with _autocast(device):
            return loss_fn(model(features), targets.to(device, non_blocking=True))

    config.out.mkdir(parents=True, exist_ok=True)
    run_kind = "training" if config.max_steps is None else "bounded_training"
    batches = math.ceil(len(training) / config.batch)
    with (config.out / "training.jsonl").open("a", encoding="utf-8") as log:
        def emit(event: str, **values: Any) -> None:
            line = json.dumps({"event": event, **values}, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)

        def save(*, best: bool = False) -> None:
            payload = {
                **provenance, "initialize_from_sha256": initial_run, "run_kind": run_kind,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else {},
                "epoch": epoch, "batch_index": cursor, "steps": step,
                "seen": seen, "train_loss_sum": total_loss, "best_validation_loss": best_loss,
            }
            if best:
                _atomic_save(config.out / "best.pt", payload)
            _atomic_save(last, payload)

        emit("start", device=str(device), split=config.split.to_dict(), steps=step,
             train_examples=len(training), validation_examples=len(validation), run_kind=run_kind)
        while epoch < config.epochs:
            started, start_seen = perf_counter(), seen
            training.epoch = epoch
            order = torch.randperm(len(training), generator=torch.Generator().manual_seed(config.seed + epoch))
            model.train()
            for features, targets in loader(training, order[cursor * config.batch:].tolist()):
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(features, targets)
                value = float(loss.item())
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite loss at step {step + 1}")
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                cursor += 1
                step += 1
                seen += len(features)
                total_loss += value * len(features)
                if config.checkpoint_every and step % config.checkpoint_every == 0:
                    save()
                    emit("checkpoint", steps=step, epoch=epoch + 1, batch_index=cursor, loss=value)
                if config.max_steps is not None and step >= config.max_steps:
                    break
            seconds = perf_counter() - started
            count = len(validation) if config.max_steps is None else min(len(validation), 8 * config.batch)
            model.eval()
            with torch.inference_mode():
                value = sum(batch_loss(features, targets).item() * len(features)
                            for features, targets in loader(validation, range(count))) / count
            if not math.isfinite(value):
                raise RuntimeError("Non-finite validation loss")
            complete = cursor == batches
            emit("validation", steps=step, epoch=epoch + 1, epoch_complete=complete,
                 train_loss=total_loss / seen, validation_loss=value, validation_examples=count,
                 train_examples_per_second=(seen - start_seen) / seconds)
            improved = complete and count == len(validation) and (best_loss is None or value < best_loss)
            if improved:
                best_loss = value
            if complete:
                epoch, cursor, seen, total_loss = epoch + 1, 0, 0, 0.
            save(best=improved)
            if config.max_steps is not None and step >= config.max_steps:
                break
        emit("stop", checkpoint=str(last), steps=step, completed_epochs=epoch)
    return last
