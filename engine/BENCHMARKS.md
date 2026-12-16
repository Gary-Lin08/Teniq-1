# Teniq-1 benchmarks

Results are grouped by how much weight they can carry:

1. [Release benchmarks](#1-release-benchmarks): held-out test games, released checkpoints, bootstrap intervals. These are the numbers in the README.
2. [Real footage without ground truth](#2-real-footage-without-ground-truth): what the engine publishes or refuses on phone and tripod clips.
3. [Synthetic experiments](#3-synthetic-experiments): simulated flights and rendered courts with known truth. The simulator and fitter share camera models, so these test the maths, not real-world accuracy.
4. [Development results](#4-development-results): measured on data that was also used for tuning.
5. [Pipeline smoke runs](benchmarks/smoke-runs.md): bounded runs that check the benchmark code. Not results.

## 1. Release benchmarks

Public TrackNet tennis dataset (Huang et al., 2019), broadcast footage. Split by game: train 1–7, validation 8, test 9–10 (21 clips, 3,675 scored frames). Intervals are 95 % percentile bootstrap over clips (2,000 replicates). The JSON files in [`models/benchmarks/`](../models/benchmarks) hold denominators, per-clip results, checkpoint hashes and label hashes.

| Task | Metric | Estimate | 95 % interval | JSON |
|---|---|---:|---|---|
| Court calibration | Homographies found | 228 / 228 frames | 1.00–1.00 | [court](../models/benchmarks/court-benchmark.json) |
| Court calibration | Median keypoint error (3,192 keypoints, audited Hough labels) | 2.15 px | 1.85–2.42 px | [court](../models/benchmarks/court-benchmark.json) |
| Ball, Pro, cleaned (≤ 5 px) | Precision / recall / F1 | 0.90 / 0.77 / **0.83** | F1 0.81–0.85 | [tracknet-cleaned](../models/benchmarks/tracknet-cleaned-benchmark.json) |
| Ball, Pro, raw (≤ 5 px) | Precision / recall / F1 | 0.74 / 0.72 / 0.73 | F1 0.69–0.76 | [tracknet](../models/benchmarks/tracknet-benchmark.json) |
| Ball, Lite, raw (≤ 5 px) | Precision / recall / F1 | 0.71 / 0.67 / 0.69 | F1 0.62–0.74 | [tracknet-lite](../models/benchmarks/tracknet-lite-benchmark.json) |
| Bounce detection (± 4 frames) | Precision / recall / F1 | 0.79 / 0.81 / **0.80** | F1 0.69–0.89 | [event-cleaned](../models/benchmarks/event-cleaned-benchmark.json) |
| Hit detection (± 4 frames) | Precision / recall / F1 | 0.87 / 0.43 / **0.58** | F1 0.46–0.68 | [event-cleaned](../models/benchmarks/event-cleaned-benchmark.json) |
| Bounce position | Median court error (74 pairs) | 0.13 m | 0.10–0.20 m | [line-calls-cleaned](../models/benchmarks/line-calls-cleaned-benchmark.json) |
| Line calls | Wrong decisive calls · uncertain share | 0 / 56 · 19 % | uncertain 10–29 % | [line-calls-cleaned](../models/benchmarks/line-calls-cleaned-benchmark.json) |
| Shot type (forehand / backhand) | Held-out rallies of one pro practice video | 10 / 13 correct, 0 wrong, 3 withheld | — | [stroke-type](../models/benchmarks/stroke-type-benchmark.json) |

Read these with the following limits:

- **One broadcast dataset.** Camera height, venue and video quality are narrow. Amateur phone footage is not covered by these numbers.
- **Court labels are automatic.** The court reference is audited Hough line labels, not survey measurements.
- **Line calls only tested on balls that landed in.** All 56 decisive calls were on in-balls. The 8 out-ball references were all marked uncertain or unavailable, so the out-call error rate is unmeasured. With zero errors in 56, the one-sided 95 % upper bound on the in-ball error rate is about 5 %.
- **Hit detection misses more than half of contacts** (recall 0.43), mostly near-player hits.
- **Shot type** uses 34 hand-labelled hits from one video; the 13-shot test split is small.
- **Speed** has no real-footage reference. Speed accuracy is synthetic only (section 3).

Apple Neural Engine timing (M1 Pro, Core ML, model call only; excludes decoding, player detection and fitting): Pro 39 ms per frame, Lite 4.6 ms per 3-frame call. Source: [tracknet-coreml-performance.json](../models/benchmarks/tracknet-coreml-performance.json).

## 2. Real footage without ground truth

No reference speeds or line positions exist for these clips. The numbers count what the engine published and what it refused, checked by eye.

| Footage | Court | Published shot speeds |
|---|---|---|
| 10 amateur clips (Pexels, Mixkit) | 4 / 4 full-court views calibrated. 3 panning half-court views: verified segments only (41 / 463, 4 / 312, 193 / 748 frames). 3 views with no determinable court: refused | 3 / 12 shots |
| 1 professional practice clip | Calibrated on every frame | 8 / 16 shots |

On four amateur clips, 0 of 19 detected bounces received a line call: all were withheld because the intervals were too wide (see section 3, geometric court reprojection error).

## 3. Synthetic experiments

### Synthetic launch speed

Each row compares the original and calibrated launch-speed outputs on identical trials. Error is absolute relative error. Coverage is the fraction of published ranges containing the simulated launch speed.

| Protocol | Published old → new | Median / p90 error old → new | Coverage old → new | Median full width old → new |
|---|---:|---:|---:|---:|
| Historical spin-free, 23.98 fps | 396/500 → 396/500 | 1.79% / 4.97% → 1.91% / 5.39% | 392/396 (99.0%) → 396/396 (100.0%) | 14.3% → 35.1% |
| Mixed spin, 30 fps holdout | 403/640 → 403/640 | 2.70% / 10.69% → 2.46% / 7.47% | 347/403 (86.1%) → 398/403 (98.8%) | 13.2% → 34.6% |
| Mixed spin, 60 fps holdout | 401/640 → 401/640 | 2.31% / 9.28% → 2.11% / 7.17% | 337/401 (84.0%) → 393/401 (98.0%) | 11.7% → 34.1% |

The historical protocol uses the tracked Mixkit-869 view and seed 869. The mixed holdout uses seed 49871 with panning and elevated views, flat shots, topspin, backspin, slices and kick serves. Both use 40–200 km/h launches, detector-scale pixel noise and 20% dropout. The mixed generator varies drag and lift and adds noisy bounce labels on half of its trials. The fitter and simulator use the same camera calibration. The median width is relative to the reported speed. Real clip replays have no reference launch speeds.

Coverage above is conditional on publishing a range. Counting withheld trials as misses, the calibrated ranges cover the truth on 398 / 640 (62 %) trials at 30 fps and 393 / 640 (61 %) at 60 fps.

### Geometric court reprojection error

Automatically calibrated (geometric and tracked) courts now report a per-frame reprojection error, so line calls
on phone footage can carry an honest court term. The estimate combines perpendicular paint residuals, motion-
compensated frame-to-frame jitter and the projective fit covariance at the bounce point, with a 1.5 px floor.

Synthetic check (rendered courts with known homographies, paint noise, occlusion and jitter; true error measured at
random on-court points):

| View | Frames with an estimate | True error within 1× estimate | Within 2× |
|---|---:|---:|---:|
| Behind baseline | 45 / 45 | 83.0 % | 100 % |
| Side-on | 45 / 45 | 81.5 % | 100 % |
| High drone | 37 / 45 | 88.8 % | 100 % |
| Low phone | 30 / 45 | 69.9 % | 100 % |

On four amateur clips the estimate was at least the independently measured line distance on all 1,000 paired
frames. Court error is now available for 17 of 19 detected bounces, but all 19 calls remain withheld: the bounce
timing and ball terms keep the intervals too wide, or the far court is too foreshortened. Making those calls
requires higher frame rates and better bounce timing, not a looser gate.

### Phone behind baseline court calibration

Single-frame geometric calibration at 960×540, OpenCV 4.14, synthetic seed 83127 (development stress test, not a held-out benchmark). 72 low-camera views cross heights 1.2 / 1.8 / 2.5 m, setbacks 0 / 2 / 4 / 6 m behind the baseline, bottom crops of 0 / 15 / 30 % of the near baseline and roll ±2°, with horizontal FOV 65–110°, a translucent net, a foreground occluder and sensor noise. Ground error is the per-view P95 over a 41×81 on-court grid restricted to visible pixels (and to the support polygon for partial fits). A wrong fit has P95 above 0.50 m. Simulator and fitter share a pinhole model, so these are geometry tests only.

| Path | Accepted | Median / max view P95 | Wrong fits |
|---|---:|---:|---:|
| Low phone, automatic | 35 / 72 | 0.306 / 3.051 m | 16 / 35 accepted |
| Low phone, `--court-points` (visible landmarks, 0.75 px marking noise) | 54 / 72 | 0.232 / 0.790 m | 3 / 54 accepted |
| Elevated, oblique, side and high controls, automatic | 72 / 72 | 0.157 / 0.477 m | 0 / 72 |

Automatic calibration is not reliable for low phone views: 16 of 35 accepted views are wrong by more than 0.5 m. Candidate geometric gates were tried and dropped because further seeds exposed aliases and stricter checks rejected valid controls. Marked points cut wrong fits to 3 of 54; the 18 refusals have fewer than four usable visible landmarks. Real-footage metre accuracy is unmeasured.

```sh
PYTHONPATH=engine python engine/scripts/benchmark_court_phone.py --out engine/runs/amateur-court/phone --seed 83127
PYTHONPATH=engine python engine/scripts/benchmark_court_phone.py --family controls --out engine/runs/amateur-court/controls --seed 83127
```

### Bounce timing and position (synthetic)

Held-out synthetic contacts (720 per frame rate, including net-zone landings and drop shots). Coverage is the share
of true positions inside the boundary-normal ±1.96σ interval; a missing interval counts as a miss.

| FPS | Sub-frame share | Position error median / p90 (m) | Coverage |
|---:|---:|---:|---:|
| 25 | 40.7 % → 66.1 % | 0.165 / 0.530 → 0.134 / 0.408 | 94.3 % → 96.0 % |
| 30 | 41.4 % → 68.8 % | 0.143 / 0.501 → 0.120 / 0.362 | 93.3 % → 95.4 % |
| 60 | 23.8 % → 69.7 % | 0.114 / 0.363 → 0.096 / 0.254 | 92.1 % → 97.4 % |

A ball-shadow check now rejects bounce candidates where the ball is visibly airborne (for example a pass over the
net). It kept all 2,160 simulated ground contacts. On the amateur clips it removed one false bounce (a net pass on
mixkit-880); all remaining line calls are still withheld under the unchanged limits.

### Uncertainty

Coverage is conditional on issuing a region. Synthetic ground truth comes from seeded local-contact, mixed-spin flight and rendered-court trials. The player test uses simulated box errors. Flight truth uses independent numerical integration. Coverage on unlabelled match footage remains unknown.

| Measurement | Method and conditions | Covered / issued |
|---|---|---|
| Hit time | Resolved image kink, 25 / 30 / 60 fps | 703/714 (98.5%) · 693/703 (98.6%) · 784/808 (97.0%) |
| Bounce time | Image intersection, 25 / 30 / 60 fps | 559/577 (96.9%) · 582/597 (97.5%) · 600/614 (97.7%) |
| Bounce time | Frame-snapped timing, 25 / 30 / 60 fps | 311/323 (96.3%) · 291/303 (96.0%) · 270/286 (94.4%) |
| Bounce position | Joint image-to-court ellipse, sub-frame, 25 / 30 / 60 fps | 545/577 (94.5%) · 577/597 (96.6%) · 587/610 (96.2%) |
| Bounce position | Joint image-to-court ellipse, frame-snapped, 25 / 30 / 60 fps | 282/291 (96.9%) · 261/266 (98.1%) · 243/249 (97.6%) |
| Bounce time | Shot-anchored 3D crossing, 25 / 30 / 60 fps | 152/153 (99.3%) · 175/176 (99.4%) · 166/169 (98.2%) |
| Bounce position | Shot-anchored 3D ellipse, 25 / 30 / 60 fps | 153/153 (100.0%) · 176/176 (100.0%) · 169/169 (100.0%) |
| Player foot position | Box proxy and court Jacobian, baseline / side-on / drone / low phone | 470/481 (97.7%) · 460/461 (99.8%) · 391/398 (98.2%) · 241/242 (99.6%) |
| Player foot position | Subset behind either baseline | 405/408 (99.3%) |
| Net clearance | Conditional flight covariance, 25 / 30 / 60 fps | 157/158 (99.4%) · 175/177 (98.9%) · 164/171 (95.9%) |
| Peak height | Conditional flight covariance, 25 / 30 / 60 fps | 157/159 (98.7%) · 177/181 (97.8%) · 167/171 (97.7%) |
| Signed line distance | Legacy image boundary-normal interval, 25 / 30 / 60 fps | 868/868 (100.0%) · 863/863 (100.0%) · 859/859 (100.0%) |
| Launch speed | Existing mixed-spin holdout, 30 / 60 fps | 398/403 (98.8%) · 393/401 (98.0%) |
| Top/backspin | Existing Magnus holdout, 30 / 60 fps | 13/13 (100.0%) · 19/19 (100.0%) |
| Sidespin | Existing Magnus holdout, 30 / 60 fps | 9/9 (100.0%) · 17/17 (100.0%) |
| Serve-in percentages | Clopper–Pearson, exact binomial enumeration over 1,001 rates for n=1, 2, 5, 10, 20, 50, 100 | 95.04% minimum |

Games 9–10 cached labels give 69/69 signed line-distance intervals covering the reference, which uses auto-labelled court geometry. The ball benchmark gives 2,771/3,056 visible detections within 5 px. The learned hit benchmark gives 40/46 predictions matched within four frames. These fixed-tolerance results leave coverage of the new per-observation ball sigma and real sub-frame hit intervals unmeasured.

## 4. Development results

### Experimental hit recovery

We tuned the optional second pass on the two coordinate replays below. The input contains no court projection or players. Game 8 uses annotated ball positions, which bypass tracker errors. The amateur clips use a different tracker. These measurements cannot update the release estimates above.

| Development replay | Mode | TP | FP | FN | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| Game 8, nine clips | Default | 39 | 5 | 10 | 88.6% | 79.6% |
| Game 8, nine clips | Recovery | 42 | 5 | 7 | 89.4% | 85.7% |
| Amateur, four clips | Default | 16 | 23 | 67 | 41.0% | 19.3% |
| Amateur, four clips | Recovery | 21 | 23 | 62 | 47.7% | 25.3% |

The [per-clip report](benchmarks/hit-recovery-dev.json) includes the event checkpoint SHA-256 and added frame indices. The decoder uses the same local peaks for both modes. Only recovery considers extra peaks down to 0.15. We match hits one-to-one within four frames on Game 8 and round(0.15 × fps) frames on the [amateur fixtures](https://github.com/David-dsv/tennis-bounce-hit-benchmark). This hit-only comparison includes every H label regardless of tags and uses Kalman centres with predicted samples marked interpolated. It differs from the upstream joint hit/bounce scorer.

Run from `engine/` with local copies of the inputs. The script selects only Game 8 and the four development clips listed in its source.

```sh
PYTHONPATH=. python scripts/replay_hit_recovery.py --weights /path/to/events.pt \
  --tracknet-data /path/to/Dataset --amateur-data /path/to/amateur-bench/data
```

For a separate blind check we froze the decoder before replaying seven 30 Hz video excerpts. The two modes produced the same 50 hit frames. Recovery did not improve coverage on that sample. This count alone cannot establish accuracy.

Use `PYTHONPATH=. python scripts/replay_hit_csv.py input.csv WIDTH HEIGHT` for one 30 Hz scene. Supply one row per frame with header `frame,x,y,confidence,hit,bounce`. Start at zero, use source pixels, leave both coordinates empty when missing, and supply hit and bounce probabilities. To supply raw logits instead, include a `none` column and provide all three logits. The output lists baseline hits, hits with recovery enabled, and raw bounce proposals before downstream filtering.

### Far-side player detection (amateur footage, small self-labelled set)

40 uniformly spaced frames per clip on four amateur clips, far player labelled from source-resolution crops
(158 confident labels; 2 unsure excluded). The same set was used for tuning and evaluation, so treat this as a
development result until an independent labelled set exists.

| Clip | Far recall before → after (IoU ≥ 0.3) | False positives before → after |
|---|---:|---:|
| mixkit-880 | 0 / 38 → 38 / 38 | 0 → 0 |
| pexels-10390967 | 12 / 40 → 40 / 40 | 7 → 6 |
| pexels-992693 | 21 / 40 → 40 / 40 | 0 → 0 |
| pexels-8224226 | 24 / 40 → 40 / 40 | 5 → 5 |

Higher-resolution court-guided crops of the far half, a lower score floor only inside the far search area, and
bounded interpolation between detections. Near-player observations are unchanged.
