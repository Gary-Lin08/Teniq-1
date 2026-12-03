<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
  <img src="docs/media/banner-light.svg" width="100%" alt="Teniq-1: models and benchmarks for tennis video analysis, by Cerebel">
</picture>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0b6b45"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-0b6b45">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-100%25%20local-0b6b45">
  <a href="https://github.com/Gary-Lin08/Teniq-1/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Gary-Lin08/Teniq-1/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <img src="docs/media/demo-pro.gif" width="92%" alt="Professional practice rally on a hard court: tracked court lines, players, ball trail, bounce calls, court map and measured shot speeds with ranges" /><br/>
  <sub>Professional practice rally, one fixed camera, no manual input. All values on screen come from <code>analysis.json</code>.</sub>
</p>

Teniq-1 is a set of models and an analysis engine for tennis match video. From a single fixed or handheld camera it calibrates the court, tracks the ball and both players, detects hits and bounces, calls lines and estimates shot speed. Speeds and line calls are reported with a range; when the evidence is too weak, the value is withheld instead of guessed.

The web and macOS apps built on the engine are in [tennis-ai-app](https://github.com/Gary-Lin08/tennis-ai-app).

## Install

Python 3.11 or newer. Install into a virtual environment (on macOS, `pip install` outside one is often refused):

```sh
python3 -m venv teniq-env
source teniq-env/bin/activate
pip install "git+https://github.com/Gary-Lin08/Teniq-1.git#subdirectory=engine"
```

In a new terminal, run `source teniq-env/bin/activate` again before using `teniq`.

## Quick start

```sh
teniq analyze match.mp4 -o out/ --overlay --download-detector
```

This writes `out/analysis.json` and `out/overlay.mp4`, with a progress bar and time remaining for each stage. `--download-detector` fetches the official TorchVision COCO models on first use: the person detector (74 MB) and, when a ball model is given, the pose model used for shot type (226 MB).

Without model weights the engine calibrates the court and tracks players; ball, bounce, line-call and speed results are marked unavailable. With weights:

```sh
teniq analyze match.mp4 -o out/ --overlay --download-detector \
  --weights tracknet.pt --court-weights court.pt --event-weights events.pt
```

Two ball-model sizes exist: **Teniq-1-Pro** (default) and **Teniq-1-Lite** (`--weights tracknet-lite.pt`, about 25× faster on the Neural Engine, raw ball F1 0.69 vs 0.73). See [MODEL_CARD.md](MODEL_CARD.md#variants).

Teniq-1 weights are not published yet (dataset licence review). [MODEL_CARD.md](MODEL_CARD.md) covers training data and status, and [engine/TRAINING.md](engine/TRAINING.md) explains how to train your own. The output format and all CLI options are in [engine/README.md](engine/README.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/pipeline-dark.svg">
  <img src="docs/media/pipeline-light.svg" width="100%" alt="Teniq-1 pipeline: video to court, ball and players, then events, then a 3D flight fit, then line calls and analysis.json">
</picture>

## Benchmarks

Held-out games of the public TrackNet tennis dataset (Huang et al., 2019), clip-level bootstrap. Confidence intervals, protocol and limits: [engine/BENCHMARKS.md](engine/BENCHMARKS.md#1-release-benchmarks).

| Task | Metric | Result |
|---|---|---|
| Court calibration | Homographies found / clips · median error vs audited line labels | **228 / 228 · 2.15 px** |
| Ball tracking (≤ 5 px) | Precision / recall / F1 | 0.90 / 0.77 / **0.83** |
| Bounce detection | F1 · median landing-position error | 0.80 · 0.13 m |
| Line calls | Wrong decisive calls (in↔out) · share marked uncertain | **0 / 56** · 19 % *(all 56 were in-balls; out-calls unmeasured)* |
| Hit detection | F1 | 0.58 *(weakest stage; see roadmap)* |
| Shot speed (synthetic, spin-free flights) | Median / p90 error · range covers truth | 1.9 % / 5.4 % · 100 % |
| Shot speed (synthetic, mixed spin) | Median / p90 error · range covers truth | 2.5 % / 7.5 % · 99 % (30 fps); 2.1 % / 7.2 % · 98 % (60 fps) |

On phone and tripod footage with no manual input:

| Footage | Court | Published shot speeds |
|---|---|---|
| 10 amateur clips (Pexels, Mixkit) | 4 / 4 full-court views calibrated. 3 panning half-court views: verified segments only (41 / 463, 4 / 312, 193 / 748 frames). 3 views with no determinable court: refused | 3 / 12 shots |
| 1 professional practice clip (demo above) | Calibrated on every frame | 8 / 16 shots |

Shot type (forehand / backhand) on held-out rallies of the professional practice video, labelled by hand: **10 / 13 correct, 0 wrong, 3 withheld** (previous engine: 2 / 13). Serves, volleys and overheads are not yet benchmarked. Labels and protocol: [`stroke-type-benchmark.json`](models/benchmarks/stroke-type-benchmark.json).

Unpublished speeds are withheld for a stated reason, such as the ball leaving the frame, a low frame rate or too few detections.

A same-protocol comparison with other open models and commercial apps is in progress and will be added when complete.

## Roadmap

- Open amateur benchmark with labelled phone footage, radar-gun speeds and line references
- Hit detection (current F1 0.58); shot-type benchmark for serves, volleys and more footage
- Published speeds for most shots at 60 fps
- Release of Teniq-1-Lite weights

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

TrackNet (Huang et al., 2019) · TorchVision · demo footage from [Pexels](https://www.pexels.com/video/10378830/). See [NOTICE](NOTICE).

## License

Code: [Apache-2.0](LICENSE).
