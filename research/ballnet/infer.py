"""Streaming video inference: source pixel indices, step-one probability averaging.

OpenCV applies supported orientation metadata before coordinates are assigned.
Frames use BGR order to match data.Windows and the trained checkpoint. Heatmap
memory is bounded by batch size; JSON frames are written incrementally to disk.
"""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import SOURCE, decode
from .model import BallNet
from .tracking import HIGH, LOW, track_stream


@dataclass(frozen=True)
class Letterbox:
    """Integer resize and padding; inverse uses actual per-axis resize scales."""
    source: tuple[int, int]
    target: tuple[int, int]

    @property
    def geometry(self):
        w, h = self.source
        tw, th = self.target
        scale = min(tw / w, th / h)
        rw, rh = min(tw, max(1, round(w * scale))), min(th, max(1, round(h * scale)))
        return rw, rh, (tw - rw) // 2, (th - rh) // 2

    def apply(self, image):
        rw, rh, left, top = self.geometry
        canvas = np.zeros((self.target[1], self.target[0], 3), np.uint8)
        canvas[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        return canvas

    def to_source(self, x, y):
        rw, rh, left, top = self.geometry
        return ((x + .5 - left) * self.source[0] / rw - .5,
                (y + .5 - top) * self.source[1] / rh - .5)

    def to_model(self, x, y):
        rw, rh, left, top = self.geometry
        return ((x + .5) * rw / self.source[0] + left - .5,
                (y + .5) * rh / self.source[1] + top - .5)


def decode_source(heatmap, transform, threshold=LOW):
    """Wrap data.decode, suppress padding, invert its fixed SOURCE convention."""
    heatmap = heatmap.copy()
    rw, rh, left, top = transform.geometry
    # The network protocol emits one heatmap pixel per model input pixel.
    if heatmap.shape != (transform.target[1], transform.target[0]):
        raise ValueError("heatmap size must match model input size")
    heatmap[:top] = 0
    heatmap[top + rh:] = 0
    heatmap[:, :left] = 0
    heatmap[:, left + rw:] = 0
    found = []
    for x, y, score, area in decode(heatmap, threshold=threshold, top=3):
        mx = (x + .5) * transform.target[0] / SOURCE[0] - .5
        my = (y + .5) * transform.target[1] / SOURCE[1] - .5
        sx, sy = transform.to_source(mx, my)
        # Extreme border heatmap pixels can map between an edge and its centre.
        sx = min(transform.source[0] - 1., max(0., sx))
        sy = min(transform.source[1] - 1., max(0., sy))
        found.append((sx, sy, score, area))
    return found


def auto_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    size = tuple(int(v) for v in state["size"])
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("checkpoint size must contain positive width and height")
    model = BallNet()
    model.load_state_dict(state["ema"])
    return model.to(device).eval(), size


def _windows(frames):
    frames = iter(frames)
    buffer = deque()
    for i in range(3):
        image = next(frames, None)
        if image is None:
            break
        buffer.append((i, image))
    if not buffer:
        return
    if len(buffer) < 3:
        while len(buffer) < 3:
            buffer.append(buffer[-1])
    yield tuple(buffer)
    for i, image in enumerate(frames, start=3):
        buffer.popleft()
        buffer.append((i, image))
        yield tuple(buffer)


@torch.inference_mode()
def iter_heatmaps(model, frames, *, batch=4, device="cpu", flip=False):
    """Yield (frame, mean probability, window contributions), bounded memory.

    For clips shorter than three frames, repeat the last frame to form one
    window and average all output slots referring to each real frame.
    """
    if batch < 1:
        raise ValueError("batch must be positive")
    device = torch.device(device)
    windows = iter(_windows(frames))
    total, counts = {}, {}
    while True:
        group = []
        for _ in range(batch):
            window = next(windows, None)
            if window is None:
                break
            group.append(window)
        if not group:
            break
        arrays = [np.concatenate([image for _, image in window], axis=2).transpose(2, 0, 1) for window in group]
        inputs = torch.from_numpy(np.stack(arrays)).to(device=device, dtype=torch.float32) / 255.
        context = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with context:
            probability = model(inputs).float().sigmoid()
            if flip:
                probability = (probability + model(inputs.flip(-1)).float().sigmoid().flip(-1)) / 2
        probabilities = probability.cpu().numpy()
        for window, maps in zip(group, probabilities):
            for (index, _), heatmap in zip(window, maps):
                if index not in total:
                    total[index], counts[index] = heatmap.copy(), 1
                else:
                    total[index] += heatmap
                    counts[index] += 1
            index = window[0][0]
            yield index, total.pop(index) / counts[index], counts.pop(index)
    for index in sorted(total):
        yield index, total[index] / counts[index], counts[index]


def infer_video(video, output, *, checkpoint=None, model=None, size=None, batch=4,
                device=None, flip=False, threshold=LOW):
    """Write JSON incrementally and return metadata (no per-frame list in RAM).

    Inject model and size for tests; production loads EMA weights from checkpoint.
    Output coordinates refer to the decoded, orientation-corrected source image.
    """
    torch.set_num_threads(2)
    if not 0 < threshold <= LOW:
        raise ValueError("threshold must be in (0, 0.3] to preserve tracker candidates")
    device = auto_device() if device is None else torch.device(device)
    if model is None:
        if checkpoint is None:
            raise ValueError("checkpoint is required unless a model is supplied")
        model, size = load_checkpoint(checkpoint, device)
    if size is None:
        raise ValueError("model input size is required")
    model = model.to(device).eval()
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable fps metadata")
        ok, first = capture.read()
        if not ok:
            raise ValueError("Video contains no decodable frames")
        source = (first.shape[1], first.shape[0])
        transform = Letterbox(source, tuple(size))
        metadata = {"fps": fps, "size": list(source),
                    "checkpoint_sha256": checkpoint_sha256(checkpoint) if checkpoint else None,
                    "parameters": {"model_size": list(size), "batch": batch, "flip": flip,
                                   "device": str(device), "precision": "bf16" if device.type == "cuda" else "fp32",
                                   "threshold": threshold, "window": 3, "step": 1,
                                   "channel_order": "BGR", "short_clip": "repeat_last",
                                   "coordinates": "oriented_source_pixel_indices",
                                   "tracker": {"high": HIGH, "low": LOW, "reference_fps": 30,
                                               "reference_width": 1280, "reach": 3,
                                               "gate_base": 30, "gate_per_speed": .5}}}
        def frames():
            yield transform.apply(first)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != source:
                    raise ValueError("Video resolution changes midstream")
                yield transform.apply(frame)
        def candidates():
            for _, heatmap, _ in iter_heatmaps(model, frames(), batch=batch, device=device, flip=flip):
                yield decode_source(heatmap, transform, threshold)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w") as handle:
            handle.write(json.dumps(metadata)[:-1] + ', "frames": [')
            count = 0
            for i, (row, prediction) in enumerate(track_stream(candidates(), fps=fps, width=source[0])):
                selected = next((c for c in row if prediction and (c[0], c[1]) == prediction.xy), None)
                record = {"frame": i, "x": selected[0] if selected else None,
                          "y": selected[1] if selected else None, "score": selected[2] if selected else None,
                          "source": ("detected" if row[0][2] >= HIGH else "tracked") if selected else None,
                          "candidates": [{"x": c[0], "y": c[1], "score": c[2], "area_px": c[3]} for c in row]}
                handle.write(("," if i else "") + json.dumps(record, allow_nan=False))
                count += 1
            handle.write('], "frame_count": ' + str(count) + "}\n")
        return {**metadata, "frame_count": count}
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/wasb512/final.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--flip", action="store_true")
    args = parser.parse_args()
    print(json.dumps(infer_video(args.video, args.out, checkpoint=args.checkpoint,
                                batch=args.batch, device=args.device, flip=args.flip)))


if __name__ == "__main__":
    main()
