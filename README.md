<h1 align="center">Teniq</h1>

<p align="center">
  <b>Open models and benchmarks for tennis video analysis, by Cerebel.</b><br/>
  Court calibration from any camera angle · ball tracking · bounces and line calls · 3D shot speed with error bars
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0b6b45"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-0b6b45">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-100%25%20local-0b6b45">
  <a href="https://github.com/Gary-Lin08/Teniq/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Gary-Lin08/Teniq/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <img src="docs/media/demo-rally.gif" width="88%" alt="Handheld amateur rally: tracked court lines, ball trail, bounce markers, live minimap and a measured shot speed" />
</p>

Teniq (Tennis + IQ) is the **analysis engine and benchmark suite** behind the Tennis AI app. Give it a match video filmed on a phone, from any side of the court. It finds the court, follows the ball and the players, detects hits and bounces, calls lines, and estimates shot speed. **Every number comes with an uncertainty, and the engine says “unreliable” instead of guessing.** Everything runs locally.

The goal is a model that is measurably better than commercial tennis-analysis apps, checked on public, reproducible benchmarks. The web and macOS apps built on this engine live in [Gary-Lin08/tennis-ai-app](https://github.com/Gary-Lin08/tennis-ai-app).

## Highlights

- **Court calibration from any angle.** A learned keypoint model handles broadcast views. A geometric line fitter handles everything else: behind the baseline, side-on, handheld and top-down drone. The court is then tracked through every frame of a moving camera, and frames where it can't be tracked are marked lost.
- **Ball tracking.** A TrackNet-style heatmap network plus a physics-aware trajectory cleaner. On the same checkpoint, the cleaner lifts F1 from 0.73 to **0.83**.
- **Hits, bounces and line calls.** A temporal event model with physical constraints. Line calls carry a propagated confidence interval; close or ambiguous calls are marked *uncertain* instead of being guessed.
- **3D shot speed.** A ballistic flight fit with gravity and drag, using a per-frame camera so a moving phone works too. RANSAC arc association rejects spare balls lying on court. Speeds are published only with a range and only when the fit passes its gates.
- **Spin (experimental).** Top/back and side spin from the 3D flight fit, published only when the data support a Magnus model, with a 95 % range.
- **Private by design.** No telemetry, no cloud calls, no account. Runs offline on CPU, CUDA or Apple Silicon.

<p align="center">
  <img src="docs/media/demo-aerial.gif" width="60%" alt="Top-down drone footage: geometric court calibration and ball tracking" /><br/>
  <sub>Top-down drone footage, calibrated automatically by the geometric fitter.</sub>
</p>

## Benchmarks

Broadcast numbers use held-out games of the public TrackNet tennis dataset (Huang et al., 2019), with 2,000-sample clip-level bootstrap. Full protocol and confidence intervals: [engine/BENCHMARKS.md](engine/BENCHMARKS.md) · raw results in [`models/benchmarks/`](models/benchmarks).

| Task | Metric | Result |
|---|---|---|
| Court calibration | Homographies found / clips · median error vs audited line labels | **228 / 228 · 2.15 px** |
| Ball tracking (≤ 5 px) | Precision / recall / F1 | 0.90 / 0.77 / **0.83** |
| Bounce detection | F1 · median landing-position error | 0.79 · 0.13 m |
| Line calls | Wrong decisive calls (in↔out) · share marked uncertain | **0 / 56** · 19 % |
| Hit detection | F1 | 0.58 *(weakest stage; see roadmap)* |
| Shot speed (synthetic, spin-free flights) | Median / p90 error · range covers truth | 1.9 % / 5.4 % · 100 % |
| Shot speed (synthetic, mixed spin) | Median / p90 error · range covers truth | 2.5 % / 7.5 % · 99 % (30 fps); 2.1 % / 7.2 % · 98 % (60 fps) |

**On real amateur phone footage** (10 free-licence clips, no manual help):

| | Result |
|---|---|
| Court | 4 / 4 clips with a visible court calibrated automatically; 6 / 6 partial or close-up views correctly refused |
| Court tracking | Independent per-frame check: ≥ 98 % line coverage and ≤ 2 px frame-to-frame jitter on a static drone shot |
| Shot speed | Published for 2 / 17 shots; the rest are withheld (ball out of frame, 24–25 fps, too few detections) |

We report what fails as well as what works. The amateur numbers above are the honest baseline we are working to raise.

### Comparison with other models

A head-to-head against open models (TrackNet v1–v3, WASB, MonoTrack, TennisCourtDetector, E2E-Spot) and commercial apps on the same held-out clips is in progress. Results will be added here only once every system has been run under the same protocol.

## Quick start

```sh
pip install ./engine
tennis-engine analyze match.mp4 -o out/match \
  --weights models/tracknet.pt --court-weights models/court.pt \
  --event-weights models/events.pt --overlay
```

Outputs `analysis.json` (frame-indexed ball, players, court track, shots, bounces, line calls, rallies) and an annotated video. The schema is documented in [engine/README.md](engine/README.md). For a review UI (timeline, overlay, minimap, bounce map), use the [Tennis AI app](https://github.com/Gary-Lin08/tennis-ai-app).

**Model weights:** this repository ships code, not weights. See [MODEL_CARD.md](MODEL_CARD.md) for training data, licence status and how to train your own with [engine/TRAINING.md](engine/TRAINING.md). The court geometric fitter needs no weights.

## How it works

```mermaid
flowchart LR
  V[Video] --> C[Court<br/>learned keypoints + geometric fitter<br/>per-frame tracking]
  V --> B[Ball<br/>TrackNet heatmaps<br/>trajectory cleaning]
  V --> P[Players<br/>near + far side detection]
  C --> E[Events<br/>hits · bounces]
  B --> E
  P --> E
  E --> F[3D flight fit<br/>speed · landing · net clearance]
  C --> F
  F --> L[Line calls<br/>with confidence intervals]
  L --> R[Rallies · stats · overlay]
```

| Path | What's there |
|---|---|
| [`engine/`](engine) | Python analysis engine: models, calibration, tracking, flight physics, benchmarks, CLI |
| [`models/benchmarks/`](models/benchmarks) | Published benchmark results |
| [`legacy/ios-app/`](legacy/ios-app) | First prototype (March 2026): SwiftUI app with on-device Core ML ball and pose models |

## Roadmap

- [ ] Open amateur benchmark: our own labelled phone footage (hits, bounces, shot types, radar-gun speeds, high-speed-camera line references), released with labels and scripts
- [ ] Hit detection F1 ≥ 0.95, plus shot-type classification (forehand, backhand, serve, volley, overhead, slice)
- [ ] Speed coverage ≥ 90 % of shots at 60 fps
- [ ] Automatic scoring and highlight cuts
- [ ] Spin estimation from trajectory curvature; 3D replay viewer
- [ ] Two-phone fusion for true 3D line calls
- [ ] Head-to-head results against open and commercial models (see above)

Ideas and footage contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Project history

- **March 2026:** first prototype, an iOS app running ball detection and pose-based shot recognition on device with Core ML (preserved in [`legacy/ios-app/`](legacy/ios-app) and in this repository's commit history).
- **December 2026:** the Python analysis engine and benchmark suite are published here, and the repository is renamed from Tennis-AI to Teniq. The apps moved to [tennis-ai-app](https://github.com/Gary-Lin08/tennis-ai-app) so this repository can focus on the model.

## My role

I started this project and lead it: product direction, system design, evaluation methodology, and verifying every result. Much of the implementation was written with AI coding assistants (Claude Code and Codex) working from my specifications. Every accuracy claim here is checked against an independent measurement, not the tool's own report. The archived iOS prototype in `legacy/` was my first version.

## Acknowledgements

TrackNet (Huang et al., 2019) for the ball-network design and dataset · TorchVision for the person detector · demo footage from [Pexels](https://www.pexels.com) and [Mixkit](https://mixkit.co) under their free licences. See [NOTICE](NOTICE).

## License

Code is licensed under [Apache-2.0](LICENSE). Model weights are not distributed; see [MODEL_CARD.md](MODEL_CARD.md).
