"""Convert the final ball tracker to Core ML and time it on Apple silicon (run on the Mac Mini).

Two numbers, reported separately:
  1. model-only latency of one Core ML call (3 frames in, 3 heat maps out), per compute unit;
  2. end-to-end time per frame on a whole video: decode + letterbox + inference + decoding/tracking,
     with the same step-1 window schedule the benchmark numbers use (one call per frame).
Also checks the Core ML output against PyTorch on real frames.
"""
import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import coremltools as ct
import cv2
import numpy as np
import torch

from ballnet.infer import Letterbox, checkpoint_sha256, infer_video, load_checkpoint

UNITS = {"cpu_and_ne": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL,
         "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu_only": ct.ComputeUnit.CPU_ONLY}


class CoreMLShim(torch.nn.Module):
    """Lets ballnet.infer drive a Core ML model: torch tensor in, logits out, time accumulated."""
    def __init__(self, mlmodel):
        super().__init__()
        self.mlmodel, self.seconds, self.calls = mlmodel, 0., 0

    def forward(self, inputs):
        out = []
        for item in inputs.numpy():
            start = time.perf_counter()
            logits = self.mlmodel.predict({"frames": item[None].astype(np.float32)})["logits"]
            self.seconds += time.perf_counter() - start
            self.calls += 1
            out.append(logits[0])
        return torch.from_numpy(np.stack(out).astype(np.float32))


def peak(heatmap):
    return np.unravel_index(heatmap.argmax(), heatmap.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calls", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, size = load_checkpoint(args.checkpoint, "cpu")
    example = torch.rand(1, 9, size[1], size[0])
    traced = torch.jit.trace(model, example, check_trace=False)
    package = args.out / "ballnet-hr768.mlpackage"
    converted = ct.convert(traced, inputs=[ct.TensorType(name="frames", shape=example.shape, dtype=np.float32)],
                           outputs=[ct.TensorType(name="logits")], convert_to="mlprogram",
                           compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13)
    converted.save(str(package))

    # real frames for the parity check and as timing input
    capture = cv2.VideoCapture(str(args.video))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    frames = []
    while len(frames) < 150:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    frames = frames[::10]  # 15 frames spread over 5 s; windows of 3 are not consecutive, fine for parity and timing
    source = (frames[0].shape[1], frames[0].shape[0])
    box = Letterbox(source, tuple(size))
    windows = [np.ascontiguousarray(np.concatenate([box.apply(f) for f in frames[i:i + 3]], axis=2).transpose(2, 0, 1)[None],
                                    dtype=np.float32) / 255. for i in range(len(frames) - 2)]
    with torch.inference_mode():
        reference = [model(torch.from_numpy(w)).sigmoid().numpy() for w in windows]

    hardware = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    report = {"schema_version": "teniq.coreml-performance.v1", "date": time.strftime("%Y-%m-%d"),
              "hardware": hardware, "os": "macOS " + platform.mac_ver()[0], "backend": "Core ML (mlprogram)",
              "precision": "FP16", "coremltools": ct.__version__, "torch": torch.__version__,
              "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
              "model_input": {"name": "frames", "shape": list(example.shape), "layout": "3 consecutive BGR frames, float32 in [0,1]"},
              "model_output": {"name": "logits", "shape": [1, 3, size[1], size[0]]},
              "frames_per_call": 3, "model_only": {}, "end_to_end": {}, "parity": {}}
    for name, unit in UNITS.items():
        ml = ct.models.MLModel(str(package), compute_units=unit)
        outputs = [1 / (1 + np.exp(-ml.predict({"frames": w})["logits"].astype(np.float64))) for w in windows]
        diff = max(float(np.abs(o - r).max()) for o, r in zip(outputs, reference))
        shifts = [float(np.hypot(*np.subtract(peak(o[0, c]), peak(r[0, c])))) for o, r in zip(outputs, reference)
                  for c in range(3) if r[0, c].max() >= .5]
        report["parity"][name] = {"windows": len(windows), "max_abs_probability_difference": diff,
                                  "heatmaps_with_ball": len(shifts), "max_peak_shift_px": max(shifts) if shifts else None}
        for _ in range(20):
            ml.predict({"frames": windows[0]})
        times = []
        for i in range(args.calls):
            start = time.perf_counter()
            ml.predict({"frames": windows[i % len(windows)]})
            times.append((time.perf_counter() - start) * 1000)
        times.sort()
        report["model_only"][name] = {"calls": args.calls, "median_ms_per_call": statistics.median(times),
                                      "p10_ms": times[int(.1 * len(times))], "p90_ms": times[int(.9 * len(times))],
                                      "note": "ml.predict wall time from Python, includes input/output copies"}
        print(name, report["model_only"][name], report["parity"][name], flush=True)

    for name in ("cpu_and_ne", "all"):
        shim = CoreMLShim(ct.models.MLModel(str(package), compute_units=UNITS[name]))
        start = time.perf_counter()
        meta = infer_video(args.video, args.out / f"e2e-{name}.json", model=shim, size=tuple(size), batch=1, device="cpu")
        total = time.perf_counter() - start
        n = meta["frame_count"]
        report["end_to_end"][name] = {
            "video": args.video.name, "source_size": meta["size"], "video_fps": meta["fps"], "frames": n, "model_calls": shim.calls,
            "schedule": "window 3, step 1 (one call per frame, each frame averaged over 3 windows), no flip",
            "ms_per_frame_total": total / n * 1000, "ms_per_frame_inference": shim.seconds / n * 1000,
            "ms_per_frame_decode_preprocess_postprocess": (total - shim.seconds) / n * 1000,
            "frames_per_second": n / total, "realtime_factor": (n / total) / meta["fps"],
            "pipeline": "OpenCV decode -> letterbox -> Core ML -> sigmoid, 3-window mean -> blob decode -> hysteresis tracker -> JSON"}
        print("e2e", name, report["end_to_end"][name], flush=True)
    report["limitations"] = [
        "Measured on a Mac Mini, not on an iPhone; phone Neural Engines and thermal limits differ.",
        "Python driver: per-call overhead and single-threaded pre/post-processing are included; a native app would be faster.",
        "Step-1 schedule is the accuracy-benchmark setting; a step-3 schedule needs a third of the calls but its accuracy has not been measured."]
    (args.out / "ballnet-coreml-performance.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
