# Inference settings and validation

## 3D flight measurements

Measured on the local arm64 CPU. The cached `869.mp4` landmark replay reused all ball and player observations and regenerated the tracked court and overlay. The `trajectory_3d` stage added **0.376 s** across 482 frames and 10 hit hypotheses. End-to-end replay took **28.16 s**, including **12.05 s** for court tracking and **10.28 s** for pose. Stage totals can overlap. Five speed estimates had too few detections or insufficient span, three failed the fit residual gate, and two had ambiguous depth. The clip retained six bounce events and issued two line calls. The frame-386 line call used the 3D covariance.

| Historical spin-free test through tracked 869 cameras | Original result |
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

| Synthetic launch speed | Published old → new | Median / p90 relative error old → new | Coverage old → new |
|---|---:|---:|---:|
| Historical spin-free replay, 23.98 fps | 396/500 → 396/500 | 1.79% / 4.97% → 1.91% / 5.39% | 99.0% → 100.0% |
| Mixed-spin holdout, 30 fps | 403/640 → 403/640 | 2.70% / 10.69% → 2.46% / 7.47% | 86.1% → 98.8% |
| Mixed-spin holdout, 60 fps | 401/640 → 401/640 | 2.31% / 9.28% → 2.11% / 7.17% | 84.0% → 98.0% |

The mixed-spin holdout adds panning and elevated views, spinning shots, variable lift and noisy bounce labels. The calibrated median full width was 34.6% and 34.1% of launch speed at 30 and 60 fps. The refit changed the point estimate on 173 and 178 published shots, respectively. Coverage and error are conditional on publication. See [the synthetic launch-speed benchmark](../BENCHMARKS.md#synthetic-launch-speed).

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
| `--ball-batch-size` | 2 windows in a channels-last Torch batch. The analyzer sends one window per Core ML call. |
| `--ball-backend` | Selects Core ML when a matching package loads successfully, then falls back to Torch if needed. `coreml` requires the package and runtime. Packages marked experimental require `coreml-experimental` and an explicit `--ball-package`. |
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

The Core ML analysis path normalizes each resized RGB frame to FP32 once. It reuses contiguous input storage across consecutive three-frame windows and resets it at each camera cut. Lite windows still repeat the last frame for a short scene or clip tail and decode only the real frames.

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

### TrackNet on M1 Pro

These runs used macOS 26.6.2, OpenCV 4.12.0, PyTorch 2.9.1 and coremltools 9.0. Both versions used the same batch-one FP16 TrackNet package with Core ML `ALL`, the same court and event weights, the local player detector, `--device cpu --sequential` and overlay. Ball and court timings exclude video decode. CPU includes the analysis process and its children.

| Clip | Source duration (s) | Ball preprocessing (ms/frame) | Ball stage (s) | Analyze wall (s) | Process CPU (s) | Court (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mixkit-880, 720p at 23.98 fps | 18.44 | 4.56–5.16 → 0.51 | 93.17 → 88.29 | 133.59 → 127.76 | 209.49 → 204.64 | 25.03 → 24.10 |
| pexels-992693, 1080p at 25 fps | 13.44 | 6.55–6.97 → 2.72 | 72.96 → 69.95 | 160.13 → 153.47 | 235.18 → 229.39 | 43.70 → 41.50 |
| pexels-8224226, 1080p at 30 fps | 10.53 | 6.55–6.71 → 2.71 | 65.58 → 65.15 | 144.20 → 148.71 | 210.69 → 213.37 | 46.73 → 50.29 |

Preprocessing was timed in a separate full-clip pass and includes resizing, normalization, window assembly and host layout conversion. The before ranges are two baseline passes. All 1,088 packed input windows matched byte-for-byte. The three pairs of `analysis.json` files were also byte-identical. On the 30 fps clip, ball tracking took 6.19 times the source duration after the change.

| Model call (ms per predicted window) | mixkit-880 | pexels-992693 | pexels-8224226 |
| --- | ---: | ---: | ---: |
| Torch CPU, batch 2 | 886.31 | 934.15 | 857.72 |
| Core ML `ALL` | 219.00 | 201.65 | 200.70 |
| Core ML `CPU_AND_GPU` | 216.59 | 219.27 | 202.78 |
| Core ML `CPU_AND_NE` | 201.23 | 218.54 | 208.76 |
| Core ML `CPU_ONLY` | 204.78 | 204.09 | 213.59 |

Each row uses 24 real windows per clip after warm-up. Core ML timings include its native I/O and any internal transfers. The runtime listed CPU and Neural Engine devices. Torch MPS was unavailable. The Core ML compute plans for `ALL`, `CPU_AND_NE` and `CPU_ONLY` all preferred CPU for the package's 18 convolutions. The Core ML policies matched all 72 sampled heatmaps. The first and repeated `ALL` calls ranged from 198 to 264 ms per window across the three clips.

### TrackNet Neural Engine placement

Run #35 used the same M1 Pro and checkpoint. The stock ML Program has a fixed `1×9×360×640` input, 18 FP16 convolutions, folded batch normalization, three nearest-neighbor upsampling operations and FP32 I/O. The stock plans under `ALL`, `CPU_AND_NE` and `CPU_ONLY` preferred CPU for all 18 convolutions and nine other reported operations. In the `CPU_AND_NE` plan, every convolution listed both CPU and Neural Engine under supported devices. The plan API exposes device preference, supported devices and estimated costs. It has no per-operation rejection reason field.

E5RT logged a permission error creating its default cache. With the cache redirected into the writable run directory, both the stock TrackNet model and a fixed FP16 convolution control logged `MILCompilerForANE error: failed to compile ANE model using ANEF. Error=issueSandboxExtensionForPath:error:: file access failure`. The control also logged IOSurface shared-event failures. Its six 64-channel convolutions on 112×112 features all preferred CPU. Warm latency was 4.42 ms under `CPU_AND_NE` and 4.49 ms under `CPU_ONLY`. The stock model still preferred CPU for all 18 convolutions. Repeating with temporary and cache paths without spaces also failed ANE compilation. No ANE execution was verified in this session.

The four structural exports use the same checkpoint and folded normalization. The spatial-axis swap transposes convolution kernels and restores the original heatmap orientation. One resize replacement uses stride-two depthwise transposed convolutions with unit weights. The fused variant combines each resize and subsequent convolution into a stride-two transposed convolution with a derived kernel. The split variant runs the encoder and decoder as two ML Programs within one Core ML pipeline and passes FP16 activations between them.

Each model-call mean covers 24 warmed windows per clip. Model loading, video decode and peak decoding are outside the call timer. The plan column includes ordinary and transposed convolutions. No reported operation preferred ANE in any row.

| Export and timing policy | ANE-preferred convolutions | mixkit-880 (ms) | pexels-992693 (ms) | pexels-8224226 (ms) | Changed ranked peak lists / 72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock, `ALL` | 0/18 | 204.31 | 204.96 | 210.84 | 0 |
| Stock, `CPU_AND_NE` | 0/18 | 203.30 | 207.46 | 207.45 | 0 |
| Stock, `CPU_ONLY` | 0/18 | 217.99 | 215.77 | 204.85 | 0 |
| FP16 I/O, `CPU_AND_NE` | 0/18 | 199.97 | 199.56 | 198.25 | 72 |
| Mixed compute, `CPU_AND_NE` | 0/18 | 300.24 | 294.47 | 293.22 | 72 |
| FP32 compute, `CPU_ONLY` timing | 0/18 | 323.98 | 325.99 | 326.01 | 72 |
| Spatial-axis swap, `CPU_AND_NE` | 0/18 | 196.57 | 195.76 | 196.12 | 72 |
| Depthwise resize replacement, `CPU_AND_NE` | 0/21 | 221.28 | 219.15 | 216.90 | 0 |
| Fused resize and convolution, `CPU_AND_NE` | 0/18 | 222.89 | 218.26 | 216.89 | 72 |
| Split encoder and decoder, `CPU_AND_NE` | 0/18 | 198.43 | 198.71 | 199.39 | 0 |

The FP32 placement came from its `CPU_AND_NE` plan. The mixed and FP32 timing processes each repeated the stock `ALL` control. Their stock means ranged from 196.02 to 199.87 ms/window. The depthwise resize replacement and split pipeline matched all 72 stock heatmaps byte-for-byte.

The spatial-axis swap had the lowest warmed mean among the four structural exports. Its full analyses used `--ball-backend coreml-experimental` with an explicit package. Each stock and swap run used `ALL`, CPU Torch, `--sequential`, the same local weights and overlay. Full wall time includes model loading and output writing. Position deltas use source pixels at frames with positions in both reports.

| Clip | Wall time (s) | Ball stage (s) | Observed frames | Interpolated frames | Changed ball rows | Max observed / interpolated delta (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mixkit-880 | 125.87 → 125.65 | 87.64 → 86.52 | 265 → 265 | 15 → 15 | 440 | 0.052 / 0.034 |
| pexels-992693 | 148.48 → 148.25 | 67.60 → 65.60 | 297 → 297 | 23 → 23 | 334 | 0.092 / 0.007 |
| pexels-8224226 | 145.20 → 135.96 | 64.40 → 61.03 | 172 → 173 | 31 → 30 | 314 | 0.136 / 0.070 |

Frame 88 of pexels-8224226 switched from interpolated to observed and moved 0.420 px, the largest change across the three tracks when comparing across both position types. Hit and bounce frame sets were identical on each clip. The hit/bounce counts were 0/5, 6/10 and 5/0, respectively. All 11 hit records and all 15 bounce records changed. The three complete reports differed from stock. The exports, per-operation plans, timings, and frame-level comparisons are in `runs/ane-35/`.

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
