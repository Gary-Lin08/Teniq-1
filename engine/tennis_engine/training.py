"""Deterministic split-aware TrackNet training with resumable epoch cursors."""

import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .dataset import GameSplit, TrackNetDataset, clip_manifest, list_clips
from .tracknet import CHECKPOINT_FORMAT, INPUT_SIZE, BallModel, create_model, load_model, model_input, read_checkpoint, resolve_device


@dataclass(frozen=True)
class TrainingConfig:
    data: Path
    out: Path
    split: GameSplit = GameSplit()
    epochs: int = 20
    batch: int = 4
    device: str = "auto"
    max_steps: int | None = None
    resume: Path | None = None
    seed: int = 17
    workers: int = 0
    base_channels: int | None = None
    learning_rate: float = 0.001
    checkpoint_every: int = 250
    arch: str = "tracknet"
    input_size: tuple[int, int] | None = None
    teacher: Path | None = None
    distill_weight: float = 0.5


def _configure(seed: int, device: torch.device) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Some CUDA and MPS kernels (e.g. nll_loss2d on CUDA) have no deterministic
    # implementation; keep determinism everywhere else and warn for those ops.
    torch.use_deterministic_algorithms(True, warn_only=device.type in {"mps", "cuda"})
    cv2.setNumThreads(1)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))


def _autocast(device: torch.device) -> Any:
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def _loss(logits: Tensor, targets: Tensor) -> Tensor:
    # A ball spans a tiny fraction of the output plane. Weight the Gaussian
    # core so background pixels cannot swamp its gradients.
    valid = targets >= 0
    targets = targets.clamp_min(0)
    pixel_loss = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    weights = (1 + 256 * targets) * valid
    return ((weights * pixel_loss).flatten(1).sum(1) / weights.flatten(1).sum(1)).mean()


def _training_loss(
    logits: Tensor, targets: Tensor, inputs: Tensor, teacher: BallModel | None, weight: float,
) -> Tensor:
    loss = _loss(logits, targets)
    if teacher is None or weight == 0:
        return loss
    # The legacy teacher predicts only the newest input frame. Padded slots
    # contribute no distillation signal. The first two student maps use GT only.
    with torch.no_grad():
        teacher_inputs = F.interpolate(inputs, size=teacher.input_size[::-1], mode="bilinear",
                                       align_corners=False)
        teacher_maps = teacher(teacher_inputs).float().sigmoid()
        teacher_maps = F.interpolate(teacher_maps, size=logits.shape[-2:], mode="bilinear",
                                     align_corners=False)
    student_maps = logits[:, -1:].float().sigmoid()
    valid = targets[:, -1:] >= 0
    mse = ((student_maps - teacher_maps).square() * valid).sum() / valid.sum().clamp_min(1)
    return loss + weight * mse


def _loader(
    data: TrackNetDataset | Subset, config: TrainingConfig, device: torch.device, seed: int,
) -> DataLoader:
    return DataLoader(data, batch_size=config.batch, num_workers=config.workers,
                      pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def _validate(
    model: BallModel, data: TrackNetDataset, config: TrainingConfig, device: torch.device
) -> tuple[float, int]:
    model.eval()
    # Bounded smoke runs use at most eight validation batches.
    samples = len(data)
    if config.max_steps is not None:
        samples = min(samples, min(config.max_steps, 8) * config.batch)
    subset = Subset(data, range(samples))
    total_loss = 0.0
    for images, targets, _ in _loader(subset, config, device, config.seed):
        with _autocast(device):
            loss = _loss(model(model_input(images, device)),
                         targets.to(device, non_blocking=True))
        total_loss += float(loss.item()) * len(images)
    average = total_loss / samples
    if not math.isfinite(average):
        raise RuntimeError("Non-finite validation loss")
    return average, samples


def _atomic_save(path: Path, payload: dict[str, Any]) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(config: TrainingConfig) -> Path:
    """Train from scratch or resume at the next minibatch of the original permutation."""
    if (min(config.epochs, config.batch) < 1
            or min(config.workers, config.checkpoint_every) < 0
            or not 0 <= config.seed < 2**32
            or not math.isfinite(config.learning_rate) or config.learning_rate <= 0
            or not math.isfinite(config.distill_weight) or config.distill_weight < 0
            or (config.max_steps is not None and config.max_steps < 1)):
        raise ValueError("Invalid training configuration")
    if config.teacher is not None and config.arch != "lite":
        raise ValueError("--teacher requires --arch lite")
    last = config.out / "last.pt"
    if last.exists() and config.resume is None:
        raise ValueError("Output already contains last.pt. Choose a new directory or supply --resume")

    device = resolve_device(config.device)
    _configure(config.seed, device)
    model = create_model(config.arch, config.base_channels, config.input_size).to(device)
    train_clips = list_clips(config.data, config.split.train)
    val_clips = list_clips(config.data, config.split.validation)
    geometry = {"input_size": model.input_size, "outputs_per_window": model.outputs_per_window}
    training = TrackNetDataset(train_clips, **geometry)
    validation = TrackNetDataset(val_clips, **geometry)
    if not len(training) or not len(validation):
        raise ValueError("Training and validation each require at least one window")
    teacher = None
    teacher_sha = None
    if config.teacher is not None:
        with config.teacher.open("rb") as source:
            teacher_sha = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            teacher, teacher_state = load_model(source, device)
        if teacher.outputs_per_window != 1:
            raise ValueError("Distillation requires a newest-frame TrackNet teacher")
        if "split" in teacher_state and GameSplit.from_dict(teacher_state["split"]) != config.split:
            raise ValueError("Teacher and student must use the same game split")
        del teacher_state
    provenance = {
        "split": config.split.to_dict(),
        "training_labels": clip_manifest(train_clips),
        "validation_labels": clip_manifest(val_clips),
        "seed": config.seed, "batch": config.batch,
        "base_channels": model.base_channels,
        "learning_rate": config.learning_rate, "arch": model.arch, **geometry,
        "teacher_sha256": teacher_sha, "distill_weight": config.distill_weight if teacher is not None else 0.,
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    epoch, batch_index, step = 0, 0, 0
    train_loss_sum, seen = 0.0, 0
    best_loss: float | None = None
    if config.resume is not None:
        state = read_checkpoint(config.resume)
        legacy = {"arch": "tracknet", "input_size": INPUT_SIZE, "outputs_per_window": 1,
                  "teacher_sha256": None, "distill_weight": 0.}
        if any(state.get(key, legacy.get(key)) != value for key, value in provenance.items()):
            raise ValueError("Resume requires the original split, label manifests and training settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        epoch, batch_index, step = state["epoch"], state["batch_index"], state["steps"]
        train_loss_sum, seen = state["train_loss_sum"], state["seen"]
        best_loss = state["best_validation_loss"]
    if epoch >= config.epochs or (config.max_steps is not None and step >= config.max_steps):
        raise ValueError("Raise the epoch or step limit above the checkpoint cursor")

    config.out.mkdir(parents=True, exist_ok=True)
    run_kind = "bounded_training" if config.max_steps is not None else "training"
    with (config.out / "training.jsonl").open("a", encoding="utf-8") as log:
        def emit(event: str, **values: Any) -> None:
            line = json.dumps({"event": event, **values}, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)

        def save(*, best: bool = False) -> None:
            state = {
                "format": CHECKPOINT_FORMAT, **provenance, "run_kind": run_kind,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "batch_index": batch_index,
                "steps": step, "train_loss_sum": train_loss_sum, "seen": seen,
                "best_validation_loss": best_loss,
            }
            _atomic_save(last, state)
            if best:
                _atomic_save(config.out / "best.pt", state)

        emit("start", device=str(device), arch=model.arch, **geometry, teacher_sha256=teacher_sha,
             train_windows=len(training), validation_windows=len(validation),
             split=config.split.to_dict(), steps=step, run_kind=run_kind)
        batches_per_epoch = math.ceil(len(training) / config.batch)
        while epoch < config.epochs:
            order = torch.randperm(len(training), generator=torch.Generator().manual_seed(
                config.seed + epoch)).tolist()
            remaining = Subset(training, order[batch_index * config.batch:])
            model.train()
            epoch_start, already_seen = perf_counter(), seen
            for images, targets, _ in _loader(remaining, config, device, config.seed + epoch):
                optimizer.zero_grad(set_to_none=True)
                with _autocast(device):
                    inputs = model_input(images, device)
                    loss = _training_loss(model(inputs), targets.to(device, non_blocking=True),
                                          inputs, teacher, config.distill_weight)
                loss_value = float(loss.item())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite training loss at step {step + 1}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                seen += len(images)
                train_loss_sum += loss_value * len(images)
                batch_index += 1
                step += 1
                if config.max_steps is not None and step >= config.max_steps:
                    break
                if config.checkpoint_every and step % config.checkpoint_every == 0:
                    save()
                    emit("checkpoint", epoch=epoch + 1, steps=step, train_loss=loss_value)

            train_loss = train_loss_sum / seen
            train_seconds = perf_counter() - epoch_start
            validation_loss, validation_samples = _validate(model, validation, config, device)
            complete = batch_index == batches_per_epoch
            emit("validation", epoch=epoch + 1, epoch_complete=complete, steps=step,
                 train_loss=train_loss, validation_loss=validation_loss,
                 validation_samples=validation_samples, validation_windows=len(validation),
                 train_windows_per_second=(seen - already_seen) / train_seconds)
            improved = (complete and validation_samples == len(validation)
                        and (best_loss is None or validation_loss < best_loss))
            if improved:
                best_loss = validation_loss
            if complete:
                epoch, batch_index = epoch + 1, 0
                seen, train_loss_sum = 0, 0.0
            save(best=improved)
            if config.max_steps is not None and step >= config.max_steps:
                break
        emit("stop", checkpoint=str(last), steps=step, completed_epochs=epoch)
    return last
