"""Train and evaluate the ball network under the WASB tennis protocol.

Train on games 1-7, test on games 8-10.  No model selection on the test games: the
reported checkpoint is the exponential moving average at the end of the fixed schedule.
Per-epoch test numbers are logged for monitoring only.

  python -m ballnet.train --data DATA --out RUN                # train, then export + score
  python -m ballnet.train --data DATA --out RUN --export-only  # export peaks from RUN/last.pt
"""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SOURCE, TEST_GAMES, TRAIN_GAMES, Windows, decode, load_clips
from .model import BallNet, quality_focal_loss


PRECISION = {"fp16": torch.float16, "bf16": torch.bfloat16}


def autocast(device, precision):
    """fp16 overflows above 65504 and turned a run to NaN; bf16 keeps the float32 range, fp32 is exact."""
    return torch.autocast(device.type, dtype=PRECISION.get(precision), enabled=device.type == "cuda" and precision in PRECISION)


def layout(device):
    return torch.channels_last if device.type == "cuda" else torch.contiguous_format


@torch.inference_mode()
def clip_heatmaps(model, clip, size, device, batch, workers, flip, precision="fp32"):
    """Mean probability map per frame over every window that contains the frame (step 1)."""
    frames = model.frames
    loader = DataLoader(Windows([clip], size, frames), batch_size=batch, num_workers=workers)
    width, height = size
    total = torch.zeros((len(clip), height, width), device=device)
    count = torch.zeros(len(clip), device=device)
    start = 0
    for inputs, _ in loader:
        inputs = inputs.to(device, non_blocking=True).contiguous(memory_format=layout(device))
        with autocast(device, precision):
            probability = model(inputs).float().sigmoid()
            if flip:
                probability = (probability + model(inputs.flip(-1)).float().sigmoid().flip(-1)) / 2
        for k in range(frames):
            index = torch.arange(start + k, start + k + len(inputs), device=device)
            total.index_add_(0, index, probability[:, k])
            count.index_add_(0, index, torch.ones(len(inputs), device=device))
        start += len(inputs)
    return (total / count.clamp(min=1)[:, None, None]).cpu().numpy()


@torch.no_grad()
def recalibrate(model, clips, size, device, *, batch=16, workers=8, batches=300, seed=0):
    """Re-estimate BatchNorm statistics for the averaged weights on un-augmented training windows.

    The averaged weights inherit running statistics from the last few augmented mini-batches of the
    raw model, which makes held-out scores jump between checkpoints.  A cumulative average over
    plain training frames removes that noise and uses no test data.
    """
    norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Windows(clips, size, model.frames), batch_size=batch, shuffle=True, drop_last=True,
                        num_workers=workers, generator=generator)
    model.train()
    for index, (inputs, _) in enumerate(loader):
        if index >= batches:
            break
        with autocast(device, "fp32"):
            model(inputs.to(device, non_blocking=True).contiguous(memory_format=layout(device)))
    model.eval()


def export(model, clips, size, device, out, *, batch=16, workers=8, flip=True, checkpoint_sha=""):
    model.eval()
    document = {"tracknet_sha256": checkpoint_sha, "label_size": list(SOURCE), "peak_format": ["x", "y", "peak", "area_px"],
                "split": {"train": [1, 2, 3, 4, 5, 6, 7], "validation": [8], "test": [9, 10]}, "clips": {}}
    counts = {}
    for clip in clips:
        heatmaps = clip_heatmaps(model, clip, size, device, batch, workers, flip)
        peaks = [[list(c) for c in decode(heatmap, threshold=.3)] for heatmap in heatmaps]
        document["clips"][clip.key] = {"game": clip.game, "frames": list(range(len(clip))),
                                       "gt": [list(p) if p is not None else None for p in clip.points],
                                       "status": [s if s in (0, 1, 2) else 0 for s in clip.status], "peaks": peaks}
        c = counts.setdefault(clip.game, dict(tp=0, fp1=0, fp2=0, fn=0, tn=0))
        for point, visible, row in zip(clip.points, clip.visible, peaks):
            best = row[0] if row and row[0][2] >= .5 else None
            if visible:
                if best is None:
                    c["fn"] += 1
                elif math.hypot(best[0] - point[0], best[1] - point[1]) < 4:
                    c["tp"] += 1
                else:
                    c["fp1"] += 1
            else:
                c["fp2" if best is not None else "tn"] += 1
    out.write_text(json.dumps(document))
    return counts


def f1(counts, games):
    tp = sum(counts[g]["tp"] for g in games if g in counts)
    fp = sum(counts[g]["fp1"] + counts[g]["fp2"] for g in games if g in counts)
    fn = sum(counts[g]["fn"] for g in games if g in counts)
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, nargs=2, default=(512, 288))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--games", type=int, nargs="*", default=None, help="Override training games (smoke tests).")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--export-games", type=int, nargs="*", default=list(range(1, 11)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--no-recalibrate", action="store_true")
    parser.add_argument("--export-name", default="peaks")
    args = parser.parse_args()
    size = tuple(args.size)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    model = BallNet().to(device).to(memory_format=layout(device))
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)

    if not args.export_only:
        clips = load_clips(args.data, args.games or TRAIN_GAMES)
        dataset = Windows(clips, size, augment=True)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                            pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
        steps = args.max_steps or args.epochs * len(loader)
        warmup = min(500, steps // 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1., (s + 1) / max(1, warmup)) * (
            .5 * (1 + math.cos(math.pi * min(1., s / steps)))))
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and args.precision == "fp16")
        state_path = args.out / "last.pt"
        step, epoch = 0, 0
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
            step, epoch = state["step"], state["epoch"]
            print(json.dumps({"resumed": True, "step": step, "epoch": epoch}), flush=True)
        test_clips = load_clips(args.data, TEST_GAMES) if not args.games else []
        log = open(args.out / "training.jsonl", "a")
        print(json.dumps({"windows": len(dataset), "steps": steps, "size": size, "batch": args.batch}), flush=True)
        def restore():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
            return state["step"], state["epoch"]

        restores = 0
        while step < steps:
            model.train()
            started, seen, running, bad = time.time(), 0, 0., 0
            for inputs, targets in loader:
                inputs = inputs.to(device, non_blocking=True).contiguous(memory_format=layout(device))
                targets = targets.to(device, non_blocking=True)
                with autocast(device, args.precision):
                    logits = model(inputs)
                loss = quality_focal_loss(logits, targets)
                if not torch.isfinite(loss):
                    bad += 1
                    print(json.dumps({"step": step, "non_finite_loss": bad}), flush=True)
                    if bad >= 5:
                        break
                    continue
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                step += 1
                decay = min(.999, (1 + step) / (10 + step))
                with torch.no_grad():
                    for target, source in zip(ema.parameters(), model.parameters()):
                        target.lerp_(source, 1 - decay)
                    for target, source in zip(ema.buffers(), model.buffers()):
                        target.copy_(source)
                running += loss.item()
                seen += 1
                if step % 100 == 0:
                    print(json.dumps({"step": step, "loss": running / seen, "windows_per_s": seen * args.batch / (time.time() - started),
                                      "lr": schedule.get_last_lr()[0]}), flush=True)
                if step >= steps:
                    break
            healthy = bad == 0 and all(torch.isfinite(t).all() for t in list(model.parameters()) + list(model.buffers()))
            if not healthy:  # roll back to the last checkpoint written by a clean epoch
                restores += 1
                if restores > 3 or not state_path.exists():
                    raise RuntimeError("training diverged repeatedly")
                step, epoch = restore()
                print(json.dumps({"restored_to_step": step, "restores": restores}), flush=True)
                continue
            epoch += 1
            record = {"epoch": epoch, "step": step, "loss": running / max(1, seen), "minutes": (time.time() - started) / 60}
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "step": step, "epoch": epoch,
                        "size": size}, state_path)
            if test_clips and (epoch % args.eval_every == 0 or step >= steps):
                probe = copy.deepcopy(ema)
                recalibrate(probe, clips, size, device, workers=args.workers, batches=150)
                counts = export(probe, test_clips, size, device, args.out / "peaks-test-monitor.json", workers=args.workers, flip=False)
                del probe
                record["monitor_test_raw_f1_4px"] = f1(counts, TEST_GAMES)["f1"]
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)

    state_path = args.out / "last.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    ema.load_state_dict(state["ema"])
    size = tuple(state.get("size", size))
    sha = hashlib.sha256(state_path.read_bytes()).hexdigest()
    if not args.no_recalibrate:
        recalibrate(ema, load_clips(args.data, args.games or TRAIN_GAMES), size, device, workers=args.workers)
        torch.save({"ema": ema.state_dict(), "size": size, "source_sha256": sha}, args.out / "final.pt")
    name = args.export_name
    clips = load_clips(args.data, args.export_games)
    counts = export(ema, clips, size, device, args.out / f"{name}.json", workers=args.workers, flip=True, checkpoint_sha=sha)
    summary = {"checkpoint_sha256": sha, "size": size, "raw_top1_4px": {
        "games 8-10": f1(counts, (8, 9, 10)), "games 9-10": f1(counts, (9, 10)), "games 1-7 (train)": f1(counts, TRAIN_GAMES)}}
    summary["recalibrated"] = not args.no_recalibrate
    (args.out / f"summary-{name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
