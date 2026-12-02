# Model card

Tennis AI uses three learned models plus several model-free components. **This repository does not distribute
trained weights yet**: the models were trained on the TrackNet tennis dataset, and we have not yet confirmed that its
terms allow redistributing derived weights. Weights will be published once that is confirmed, or after retraining on
footage we own. You can train your own with [engine/TRAINING.md](engine/TRAINING.md).

| Model | File | Input | Output | Training data |
|---|---|---|---|---|
| Ball (TrackNet-style encoder–decoder) | `models/tracknet.pt` | 3 consecutive RGB frames, 640×360 | Per-pixel ball heatmap | TrackNet tennis dataset, games 1–7 train, 8 val, 9–10 test |
| Court keypoints | `models/court.pt` | 1 RGB frame, 640×360 | 14 court keypoint heatmaps | Same split; audited pseudo-labels |
| Events (temporal CNN) | `models/events.pt` | Ball trajectory features ± court projection | Per-frame none / hit / bounce | Same split |
| Person detector | TorchVision Faster R-CNN MobileNetV3-Large FPN (COCO_V1) | Frame or far-court crop | Person boxes | COCO (official TorchVision weights, BSD) |

**Model-free components:** the geometric court fitter (works without `court.pt`), per-frame court propagation, trajectory
cleaning, RANSAC arc association, and the 3D ballistic flight fit with gravity and drag.

## Evaluation

See [engine/BENCHMARKS.md](engine/BENCHMARKS.md) and [`models/benchmarks/`](models/benchmarks). Headline test-split
results: court 228/228 at 2.15 px median; ball F1 0.83 at 5 px; bounce F1 0.79; hit F1 0.58; zero wrong decisive line
calls, with 19 % marked uncertain.

## Limitations

- **Broadcast-trained.** The learned models only saw elevated broadcast cameras. The geometric fitter covers other
  court views, but ball and event accuracy on amateur phone footage is lower and not yet benchmarked with labels.
- **Low frame rates and small balls** (24–30 fps, distant camera) reduce detections. Speed is often withheld
  (2/17 shots published on our amateur test clips).
- **Hit detection** is the weakest stage (F1 0.58), mostly from missed near-player contacts.
- **Top-down drone views** detect no players, so hits come from ball direction changes alone.
- **Line calls** on automatically calibrated (geometric) courts are withheld until reprojection uncertainty is modelled
  for that path.

## Intended use

Practice and match review for recreational players and coaches. Not for officiating, betting or any decision with
material consequences.
