# Model card

Teniq-1 uses three learned models plus several model-free components. **This repository does not distribute
trained weights yet**: the models were trained on the TrackNet tennis dataset, and we have not yet confirmed that its
terms allow redistributing derived weights. Weights will be published once that is confirmed, or after retraining on
footage we own. You can train your own with [engine/TRAINING.md](engine/TRAINING.md).

| Model | File | Input | Output | Training data |
|---|---|---|---|---|
| Ball (TrackNet-style encoder–decoder) | `models/tracknet.pt` | 3 consecutive RGB frames, 640×360 | Per-pixel ball heatmap | TrackNet tennis dataset, games 1–7 train, 8 val, 9–10 test |
| Court keypoints | `models/court.pt` | 1 RGB frame, 640×360 | 14 court keypoint heatmaps | Same split; audited pseudo-labels |
| Events (temporal CNN) | `models/events.pt` | Ball trajectory features ± court projection | Per-frame none / hit / bounce | Same split |
| Person detector | TorchVision Faster R-CNN MobileNetV3-Large FPN (COCO_V1) | Frame or far-court crop | Person boxes | COCO (official TorchVision weights, BSD) |

## Variants

Teniq-1 ships in two ball-model sizes. Court, event and player models are shared. Both rows below are the raw
TrackNet output on the same held-out games (9–10, 3,675 frames), before trajectory cleaning; 95 % clip-bootstrap
intervals are in the JSON files.

| Variant | Ball checkpoint | Input | Width | Ball F1 @ 5 px (raw) | Bounce recall | Core ML, M1 Pro ANE | Benchmark |
|---|---|---|---|---|---|---|---|
| **Teniq-1-Pro** | `models/tracknet.pt` | 640×360, 1 frame out | 64 | 0.73 | 0.79 | 39 ms / frame | [`tracknet-benchmark.json`](models/benchmarks/tracknet-benchmark.json) |
| **Teniq-1-Lite** | `models/tracknet-lite.pt` | 512×288, 3 frames out | 48 | 0.69 | 0.74 | 4.6 ms / 3 frames | [`tracknet-lite-benchmark.json`](models/benchmarks/tracknet-lite-benchmark.json) |

Pro is the default. Select Lite with `teniq analyze clip.mp4 --weights models/tracknet-lite.pt`; the architecture is
read from the checkpoint. With trajectory cleaning, Pro reaches F1 0.83 at 5 px
([`tracknet-cleaned-benchmark.json`](models/benchmarks/tracknet-cleaned-benchmark.json)); Lite has no cleaned
benchmark yet. Timings: [`tracknet-coreml-performance.json`](models/benchmarks/tracknet-coreml-performance.json).

**Model-free components:** the geometric court fitter (works without `court.pt`), per-frame court propagation, trajectory
cleaning, RANSAC arc association, and the 3D ballistic flight fit with gravity and drag.

## Evaluation

See [engine/BENCHMARKS.md](engine/BENCHMARKS.md) and [`models/benchmarks/`](models/benchmarks). Headline test-split
results: court 228/228 at 2.15 px median; ball F1 0.83 at 5 px; bounce F1 0.80; hit F1 0.58; zero wrong decisive line
calls, with 19 % marked uncertain (all 56 decisive calls were on in-balls, so out-call accuracy is unmeasured).

## Limitations

- **Broadcast-trained.** The learned models only saw elevated broadcast cameras. The geometric fitter covers other
  court views, but ball and event accuracy on amateur phone footage is lower and not yet benchmarked with labels.
- **Low frame rates and small balls** (24–30 fps, distant camera) reduce detections. Speed is often withheld
  (3 / 12 shots published on our amateur test clips).
- **Hit detection** is the weakest stage (F1 0.58), mostly from missed near-player contacts.
- **Shot type** is measured only for forehands and backhands on one professional practice video (10 / 13 correct on held-out rallies, 0 wrong). Serve, volley and overhead rules are unit-tested but not benchmarked.
- **Top-down drone views:** players are found in only a minority of frames (194 of 1,425 on our 60 fps clay drone clip), so most hits come from ball direction changes alone.
- **Line calls** on automatically calibrated (geometric) courts are withheld until reprojection uncertainty is modelled
  for that path.

## Intended use

Practice and match review for recreational players and coaches. Not for officiating, betting or any decision with
material consequences.
