# Inference settings and validation

## 3D flight measurements

Measured on the local arm64 CPU. The cached `869.mp4` landmark replay reused all ball and player observations and regenerated the tracked court and overlay. The `trajectory_3d` stage added **0.376 s** across 482 frames and 10 hit hypotheses. End-to-end replay took **28.16 s**, including **12.05 s** for court tracking and **10.28 s** for pose. Stage totals can overlap. Five speed estimates had too few detections or insufficient span, three failed the fit residual gate, and two had ambiguous depth. The clip retained six bounce events and issued two line calls. The frame-386 line call used the 3D covariance.

| Synthetic test through tracked 869 cameras | Result |
| --- | ---: |
| Simulated shots, 40–200 km/h | 500 |
| Accepted launch speeds | 396 / 500 (79.2%) |
| Absolute speed error, median / p90 | 1.99 / 7.19 km/h |
| Relative speed error, median / p90 | 1.79% / 4.97% |
| Range coverage among accepted speeds | 392 / 396 (99.0%) |
| Recovered bounces | 260 / 500 (52.0%) |
| Bounce distance error, median / p90 | 0.091 / 0.352 m |
| Bounce time error, median / p90 | 0.029 / 0.086 frames |
| Total simulation and fit wall time | 51.14 s |

The synthetic run uses seed 869, 20% independent dropout, detector-scale Gaussian pixel noise from the cached quality distribution, and independently integrated drag drawn from 0.0055–0.007 m⁻¹. Error quantiles are conditional on accepted speed or recovered bounce. The simulator and fitter share the cameras reconstructed from the measured homographies.

| TrackNet games 9–10, 21 clips | Learned | Learned + 3D |
| --- | ---: | ---: |
| Bounce F1 at ±2 frames | 0.788 | 0.788 |
| Bounce TP / FP / FN | 78 / 22 / 20 | 78 / 22 / 20 |
| Matched positions with audited reference | 61 | 61 |
| Position error, median / p90 | 0.128 / 0.665 m | 0.201 / 0.643 m |

The broadcast run used cached TrackNet peaks and learned court tracks for all 3,717 frames. The 3D stage took 7.37 s of 75.77 s total. It associated 15 fitted positions with learned events and added zero event frames. The position references use annotated pixels projected through audited court homographies. The archived 0.127 m median and 0.564 m p90 use labelled bounce-frame anchors on 74 positions. The paired comparison above uses each branch's detected anchors. Launch speeds were issued for 10 of 80 hypotheses. The minimum, p10, median, p90 and maximum were 42.0, 64.2, 103.3, 161.2 and 164.2 km/h. The dataset has no speed labels.

Both `analyze` and `profile` accept the following options.

| Option | Default behavior |
| --- | --- |
| `--player-stride` | 15 frames. The CPU detector also runs at calibrated segment endpoints and within two frames of each hit or bounce candidate. The sampler checks intermediate frames when two anchors disagree. |
| `--player-short-side` | 480 pixels, capped at the original short side. Reduced-resolution detections use a 0.35 confidence floor. Set this to 0 to use the original TorchVision resize and 0.65 floor. |
| `--court-stride` | 6 frames during stable learned calibration. Camera motion and unstable fits trigger dense inference. Set this to 1 for full-rate inference. |
| `--ball-batch-size` | 2 windows in a channels-last Torch batch. Each Core ML prediction has a fixed batch of 1. |
| `--ball-backend` | Selects Core ML when a matching package loads successfully, then falls back to Torch if needed. `--ball-backend coreml` requires the package and runtime. |
| `--coreml-compute-units` | `ALL`. Core ML chooses the hardware within this policy. `CPU_AND_NE` limits its choices to CPU and Neural Engine. |
| `--sequential` | Disables analysis workers for a matched timing or output comparison. |

Player boxes are mapped back to source pixels before court filtering. The court filter allows 1.5 m beyond each sideline and 4 m beyond each baseline. Association uses IoU against the last box and its constant-velocity prediction. Matched boxes are interpolated between observations within a calibrated segment.

The learned court sampler compares thumbnail tiles to identify widespread motion. Once the fit is stable, the existing corner smoother spans the deliberately skipped frames. If a sampled fit fails or the geometry changes substantially, the sampler evaluates the frames it held in reserve.

On `869.mp4`, fixed stride 6 retained 10 of the 47 calibrated frames and shifted some corners by up to 389 px. The stability guard reproduced all 47 calibrated frames and their corners exactly by running all 482 learned fits. Striding saves work when the model produces stable consecutive fits.

The player comparison on this clip counts a missing box as zero IoU and uses the reference player's court half as the pairing key. At 480 pixels, the fixed stride with the reduced-resolution confidence floor reached 0.633 median IoU. The extra samples brought the median to 0.831. Both runs contained zero detected hits and bounces.

## Offline Core ML export

Export the matching TrackNet and court checkpoints as fixed-shape ML Programs. TrackNet receives `1×9×360×640` normalized RGB and the court model receives `1×3×360×640` normalized RGB. The default uses FP16 compute and FP32 input and probability heatmaps.

```sh
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine export-coreml \
  --weights models/tracknet.pt --out models/tracknet.mlpackage
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine export-coreml \
  --model court --weights models/court.pt --out models/court.mlpackage
```

The analyzer discovers the TrackNet package next to `--weights` or in the default models directory. Use `--ball-package` for a separate location. The court export is available for use by Core ML consumers. Analysis uses the Torch court checkpoint.

On 23 windows from `869.mp4`, CPU-only Core ML FP16 had a maximum probability error of 0.106652. Twenty-one peaks were within one heatmap pixel of Torch FP32. The full FP16 run produced 53 observed ball frames. The Torch reference had 9.

`--precision mixed` uses FP16 for the deepest encoder block and first decoder convolution. On the same 23 windows, it matched all peak coordinates and the nine observed ball frames. Its maximum probability error was 0.011007. On the full clip it added observed ball frames 263, 268 and 368. The nine shared observed positions moved by at most 0.739 source pixels. The `--precision float32` export matched all 23 peaks, with a maximum probability error of 0.000001416, and preserved the full-clip set of observed and interpolated frames.

## Profiling

The profile JSON has total wall time, per-stage timings, effective backends and model frame and call counts. Decode counts include repeated passes. The `--reference` switch uses single-window Torch FP32 TrackNet, full-rate court inference and the original CPU player detector settings.

The matched CPU FP32 Core ML run used 31 player detector frames versus 472 in the archived per-frame reference. Its median box IoU was 0.831 overall, 0.806 for the far court half and 0.932 for the near half. A one-to-one track ID remap agreed on 83.9% of reference boxes. Both reports had zero hits and bounces, so the clip has no hitter attribution comparison. The nine observed and eight interpolated ball frames matched, with a maximum source-coordinate difference of 0.00000113 px.

The rerun of the CPU reference took 1,808.5 s. The matched Core ML CPU runs took 421.1 s in FP32 and 338.5 s in mixed precision. These are stage profiles taken under different machine loads. The 20 s target remains unverified on MPS and Neural Engine.

```sh
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine profile \
  --video /tmp/demo/869.mp4 --device mps --ball-backend coreml \
  --models-dir /tmp/tennis-profile/exported --weights models/tracknet.pt --court-weights models/court.pt \
  --ball-package /tmp/tennis-profile/exported/tracknet-mixed.mlpackage \
  --coreml-compute-units ALL --out /tmp/tennis-profile/mps-ane-stride.json
```

Within the sandbox, set `TMPDIR` to a writable directory and use `--device cpu --coreml-compute-units CPU_ONLY` to measure Core ML on CPU.

### Paired arm64 full-analysis profiles

Measured on MacBookPro18,3 with Torch 2.9.1, the Torch CPU device, and the full FP16 TrackNet Core ML package under the `ALL` compute-unit policy. Profiles include overlay rendering. Each unmodified `bede748` control ran immediately before its candidate. Other jobs shared the machine.

The court probe pass retrieves BGR images only at its original probe indices. Paint extraction combines the pixel tests and court refinements reuse the expanded exclusion mask when the radius matches.

| Clip | Source duration (s) | Total wall (s), before → after | Total process CPU (s), before → after | After / duration |
| --- | ---: | ---: | ---: | ---: |
| mixkit-880 | 18.44 | 167.82 → 203.47 | 290.00 → 307.61 | 11.04× |
| pexels-992693 | 13.44 | 232.78 → 266.96 | 252.15 → 252.38 | 19.86× |
| pexels-8224226, 1080p at 30 fps | 10.53 | 172.44 → 138.41 | 228.82 → 214.22 | 13.14× |

| Clip | Decode wall / stage-thread CPU (s), before → after | Court wall / stage-thread CPU (s), before → after |
| --- | ---: | ---: |
| mixkit-880 | 3.87 / 2.58 → 4.15 / 2.39 | 121.81 / 20.88 → 133.03 / 21.64 |
| pexels-992693 | 12.18 / 5.37 → 10.41 / 4.10 | 157.40 / 34.03 → 159.44 / 31.22 |
| pexels-8224226 | 7.34 / 4.60 → 5.75 / 3.32 | 146.85 / 36.25 → 114.31 / 30.58 |

All three `analysis.json` files matched byte-for-byte. Stage-thread CPU measures timed caller threads. Total process CPU also includes native workers. Stage wall times overlap. Far-player inference varied from 42.34 to 79.13 wall seconds while taking 10.15 to 10.43 seconds of stage-thread CPU in the pexels-992693 pair.

With `--sequential` on pexels-8224226, total wall time was 204.68 → 172.86 s and total process CPU was 240.73 → 233.99 s. Decode process CPU was 14.70 → 12.77 s and court process CPU was 46.97 → 42.59 s. The reports matched the concurrent baseline byte-for-byte.

## Lite TrackNet

Lite uses 512×288 inputs by default and predicts the three input frames in chronological order. It advances by three frames within each continuous shot. The last frame repeats to pad short windows at scene boundaries and at the end of the clip. Only real output frames are decoded or included in the training loss. Width and height can both be configured in multiples of eight. `model-info` counts trainable parameters and estimates convolution FLOPs per input window with two operations per multiply-accumulate.

The CUDA wrapper defaults to 15 epochs. Pass `--batch`, `--workers` and `--resume runs/tracknet-lite/last.pt` as needed. With a teacher, all real output channels receive the usual ground-truth loss. The newest channel of each full window also receives a probability heatmap MSE weighted by `--distill-weight` (default 0.5). The teacher runs in evaluation mode with gradients disabled, on the student RGB window resized to the teacher input geometry. Its probability heatmap is resized back to the student geometry. Resume checks the teacher checkpoint hash and weight along with the model and split settings.

```sh
bash engine/scripts/train_lite_gpu.sh data/Dataset runs/tracknet-lite \
  --teacher runs/tracknet/best.pt --distill-weight 0.5 --batch 4 --workers 4
PYTHONPATH=engine python3 -m tennis_engine benchmark-tracknet --data data/Dataset \
  --split test --weights runs/tracknet/best.pt --out runs/tracknet/benchmark-test --device cuda
PYTHONPATH=engine python3 -m tennis_engine benchmark-tracknet --data data/Dataset \
  --split test --weights runs/tracknet-lite/best.pt --out runs/tracknet-lite/benchmark-test --device cuda
```

Use identical held-out label manifests. The tracking and bounce benchmarks score the common frame set with two consecutive labeled predecessors. The proposed accuracy tolerance is a maximum decrease of 2 absolute percentage points in both F1 and recall at 4 px (1280×720) versus the full Torch checkpoint. Apply it to the deployed Lite package using `benchmark-tracknet --ball-package`; the benchmark verifies that the package came from the supplied checkpoint. Check end-to-end speed on the 482-frame `869.mp4` profile with overlay and the same court and player settings as the full-model run. The wall-time target is below the source duration of 20.103 s.

```sh
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine export-coreml \
  --weights runs/tracknet-lite/best.pt --out runs/tracknet-lite/best.mlpackage \
  --precision float16 --compute-plan-out runs/tracknet-lite/best.compute-plan.json
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine coreml-compute-plan \
  --package /tmp/tennis-profile/exported/tracknet-mixed.mlpackage \
  --compute-plan-out /tmp/tennis-profile/exported/tracknet-mixed.compute-plan.json
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine benchmark-tracknet \
  --data data/Dataset --split test --weights runs/tracknet-lite/best.pt \
  --ball-package runs/tracknet-lite/best.mlpackage --out runs/tracknet-lite/benchmark-coreml
PYTHONPATH=engine /opt/miniconda3/bin/python3 -m tennis_engine profile \
  --video /tmp/demo/869.mp4 --device mps --models-dir runs/tracknet-lite \
  --weights runs/tracknet-lite/best.pt --ball-backend coreml --ball-package runs/tracknet-lite/best.mlpackage \
  --court-weights models/court.pt --coreml-compute-units ALL --out /tmp/tennis-profile/mps-lite-869.json
```

Lite exports FP16 input, compute and output with folded batch normalization, convolutions, additive skips and fixed nearest-neighbor upsampling. Compute plan JSON reports Core ML's anticipated per-operation device and supported devices on the current hardware. If the operating system lacks access to the runtime API, it records the error. Stage timings can overlap. During the initial decode, the CPU player worker calculates likely stride anchors from court observations. Final court segments, event neighborhoods and adaptive refinement determine which detections are used. The profile's actual inference counts include any speculative work.
