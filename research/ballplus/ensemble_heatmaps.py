"""GPU-only probability-map ensemble for BallNet final.pt checkpoints.

Each model uses its saved input size, step-1 window averaging and optional flip
from ballnet.train.clip_heatmaps. Bilinear align_corners=False maps target centre
j+.5 to (j+.5)*input_width/output_width, matching ballnet.data's convention.
Average probabilities equally (no logit averaging), then reuse decode at .3,
top=3. Source coordinates and clip metadata match ballnet.train.export.
This entry point is intended for the GPU server, not laptop evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ballnet.data import SOURCE, decode, load_clips
from ballnet.model import BallNet
from ballnet.train import clip_heatmaps, layout


def resample(probability: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """N,H,W to N,Hout,Wout by pixel-centre aligned bilinear sampling."""
    return F.interpolate(probability[:, None].float(), size=(grid[1], grid[0]),
                         mode="bilinear", align_corners=False)[:, 0]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, nargs="+", default=[8, 9, 10])
    parser.add_argument("--grid", type=int, nargs=2, default=[768, 432], metavar=("W", "H"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--no-flip", action="store_true")
    args = parser.parse_args()
    device, grid = torch.device(args.device), tuple(args.grid)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("GPU-only entry point: run on a CUDA server")
    if min(grid) <= 0 or args.batch <= 0 or args.workers < 0:
        parser.error("grid and batch must be positive; workers must be nonnegative")
    models, sources = [], []
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        size = tuple(state["size"])
        if len(size) != 2 or min(size) <= 0:
            raise ValueError(f"invalid checkpoint size: {path}")
        model = BallNet().to(device).to(memory_format=layout(device))
        model.load_state_dict(state["ema"])
        models.append((model.eval(), size))
        sources.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": size})
    document = {"tracknet_sha256": "", "label_size": list(SOURCE),
                "peak_format": ["x", "y", "peak", "area_px"],
                "split": {"train": list(range(1, 8)), "validation": [8], "test": [9, 10]},
                "ensemble": {"method": "equal mean probability maps", "grid": grid,
                             "resize": "bilinear align_corners=False", "flip": not args.no_flip,
                             "precision": args.precision, "decode_threshold": .3, "top": 3,
                             "inputs": sources}, "clips": {}}
    clips = load_clips(args.data, args.games)
    if not clips:
        raise ValueError("no clips for requested games")
    for clip in clips:
        # One model's maps at a time; resize in batches to bound GPU memory.
        mean = np.zeros((len(clip), grid[1], grid[0]), dtype=np.float32)
        for model, size in models:
            maps = clip_heatmaps(model, clip, size, device, args.batch, args.workers,
                                 not args.no_flip, precision=args.precision)
            for start in range(0, len(clip), args.batch):
                stop = start + args.batch
                resized = resample(torch.from_numpy(maps[start:stop]).to(device), grid)
                mean[start:stop] += resized.cpu().numpy() / len(models)
            del maps
        peaks = [[list(c) for c in decode(h, threshold=.3)] for h in mean]
        document["clips"][clip.key] = {"game": clip.game, "frames": list(range(len(clip))),
                                       "gt": [list(p) if p is not None else None for p in clip.points],
                                       "status": [s if s in (0, 1, 2) else 0 for s in clip.status],
                                       "peaks": peaks}
        print(json.dumps({"clip": clip.key, "frames": len(clip)}), flush=True)
        del mean
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
