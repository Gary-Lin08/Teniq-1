# Handoff spec: integrating the new models into the Teniq engine (2026-12-02)

For whoever maintains the Teniq-1 repository (`Gary-Lin08/Teniq-1`). Paths in this file are relative to the training folder;
this work does not modify the Teniq-1 engine. Scores are as in `release/benchmarks/*.json`, and public wording follows [claims.md](claims.md).

## 1. Final ball-tracking model (BallNet hr768)

| Item | Content |
|---|---|
| Weights | `runs/hr768/final.pt` (PyTorch, about 6 MB) |
| sha256 | `b33850277e563bb2645c173a809e7a534353875f35aef620160bf5b21e572906` |
| Parameters | 1.48 million (lightweight HRNet, `BallNet` in `ballnet/model.py`) |
| Checkpoint format | `torch.load(path, weights_only=True)` returns a dict; use `state["ema"]` (EMA weights) and `state["size"]` (`[768, 432]`, width, height) |
| Input tensor | `B × 9 × 432 × 768`, `float32`, values in `[0, 1]` (that is `uint8 / 255`, **no mean / std normalisation**) |
| Channel order | 3 consecutive frames, each **BGR** (OpenCV's native order), concatenated along channels in time order: `[t0 B,G,R, t1 B,G,R, t2 B,G,R]` |
| Resizing | Aspect-preserving resize into 768×432 with `cv2.INTER_LINEAR`, padded with 0 (centred black bars); 16:9 video has no bars. Training resized 1280×720 → 768×432 with `INTER_AREA` (`ballnet/data.py:42`) while the inference code uses `INTER_LINEAR` (`ballnet/infer.py:43`); benchmark scores were computed with the training-time image loading |
| Output tensor | `B × 3 × 432 × 768`, **logits**, one channel per input frame; `sigmoid` gives the ball probability heat map |
| Frames and stride | Windows of 3 frames, stride 1; each frame is covered by up to 3 windows, and those 3 probability maps are averaged before decoding (`iter_heatmaps`, `ballnet/infer.py:127`). Clips shorter than 3 frames repeat the last frame |
| Decoding | Connected components (8-neighbourhood) with probability ≥ 0.3; each component gives its probability-weighted centroid; at most the 3 strongest candidates are kept (`decode`, `ballnet/data.py:118`; `decode_source`, `ballnet/infer.py:57`) |
| Tracking | Hysteresis tracking: the strongest candidate is accepted directly if ≥ 0.5; otherwise a candidate ≥ 0.3 is searched near the extrapolated position of the previous track (`ballnet/tracking.py`, constants `HIGH=.5, LOW=.3, REACH=3`, gates scaled by frame rate and frame width). The constants were fixed on the training set and not tuned on the test set |
| Inference entry point | `ballnet.infer.infer_video(video, output_json, checkpoint=...)`; command line `python -m ballnet.infer`. Heat maps only: `load_checkpoint` + `iter_heatmaps` |
| Output JSON | Per frame `{"frame", "x", "y", "score", "source": "detected"|"tracked"|null, "candidates": [...]}`; the header carries `fps`, `size`, `checkpoint_sha256` and every parameter |
| Export | `ballnet/export.py` exports TorchScript / ONNX. **Note**: the TorchScript file currently in `ballnet/exported/` is the 512-resolution version (sha256 `d0f2a990…`), not the final model. The Core ML version of the final model is in section 4 |

### Coordinate convention (the only one used end to end)

- Output `(x, y)` are **source-video pixel indices**: the **centre** of the top-left pixel is `(0, 0)`, not `(0.5, 0.5)`. TrackNet dataset labels use the same convention.
- OpenCV first rotates the source video upright using its rotation metadata (`CAP_PROP_ORIENTATION_AUTO`); coordinates refer to the upright frame.
- Internal conversions all go through continuous coordinates: the centre of pixel index `i` is at `i + 0.5`; after scaling, subtract `0.5`.
  Heat-map index `j` → source index: `(j + 0.5 − padding) × source width / resized width − 0.5` (`Letterbox.to_source`, `ballnet/infer.py:46`).
- If the Teniq engine uses continuous coordinates with pixel centres at 0.5 internally, add 0.5 once at the boundary and nowhere else.

## 2. Video hit / bounce model (tspot, 800MF)

Status (2026-12-04 00:20): the five final models are unchanged (800MF × 4 seeds: 2022, 1, 2, 3; 400MF × 1). Under the pre-registration of 2026-12-03 21:12 (change inference only), **stride 25 with soft NMS window 2** beat the earlier stride 50 with soft NMS window 1 on the validation set (mAP@1 99.08 against 99.03), passed the gate, and the test set was scored once for it:
mAP @0 / @1 / @2 / @4 = 68.87 / 97.30 / 98.03 / 98.16 (on the same videos: AdaSpot big 71.53 / 97.05 / 97.82 / 97.99, the official 200MF model 63.41 / 96.02 / 97.51 / 97.81). Superseded results: five models at stride 50, 70.66 / 97.20 / 97.88 / 98.03; two models, 69.33 / 97.05 / 97.80 / 98.00.
At 1-frame tolerance it is significantly above the re-runs of all four opponents (every corrected lower bound above 0); at 0 frames AdaSpot is significantly higher. The wording limits are in `docs/claims.md`, sections 0 and 3.
The checkpoints and sha256 of the five members are listed under `system.members` in `release/benchmarks/tspot-e2espot-benchmark.json`. To integrate, run all five models with window stride 25, average their per-frame probabilities and apply soft NMS window 2 (`snms2`); the cost is about ten times that of one model at stride 50. Where exact-frame timing matters, stride 50 with `snms1` is the better setting (70.66 against 68.87 at 0 frames). The single 800MF model in the table below also works on its own, but its individual test score was never read and must not be quoted.
Second member: `runs/tspot-final-400/best.pt`, sha256 `f811f9c17ebd4e484738ce8b60c469de52b0162f88ca1e1488b6daf3b5ae5c35`, RegNet-Y 400MF, otherwise as in the table below.
The test scores of the individual models were not read or reported (the pre-registration scores only the chosen configuration).

| Item | Content |
|---|---|
| Weights | `runs/tspot-final-800/best.pt` (about 117 MB, including optimiser and RNG state; save a weights-only version before publishing) |
| sha256 | `ea9bc3539b90c2cd128b4ee09c7de3d1a8c8278149c0aec6a909d2e218750e75` |
| Architecture | torchvision RegNet-Y 800MF + Gate-Shift temporal modules inside the residual blocks + bidirectional GRU (hidden size 256) + linear head; `Spotter` in `tspot/model.py` |
| Checkpoint format | `torch.load(path, weights_only=False)` (trusted local checkpoint); use `checkpoint["ema"]["shadow"]`; classes are in `checkpoint["classes"]` and architecture settings in `checkpoint["model_config"]` |
| Input tensor | `B × T × 3 × 224 × W`, `float32`, **RGB**, `uint8 / 255` then normalised with the ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)` (`prepare_batch` in `tspot/data.py`) |
| Resolution | Video is first resized to **height 224** keeping the aspect ratio (width 398 for 16:9). Training crops random windows of width 224; evaluation uses the full width |
| Frames | Windows of `T = 100` frames; stride 50 in training and single-model evaluation, stride 25 (`--stride 25`) for the reported result; with 5 zero frames padded at each end of a clip (`window_starts`, `tspot/data.py:142`). The clip's original frame rate is used (25 / 30 fps in the dataset), no resampling |
| Output tensor | `{"logits": B × T × 7}`; class 0 is background, 1–6 are `far_court_bounce, far_court_swing, far_court_serve, near_court_bounce, near_court_swing, near_court_serve` |
| Post-processing | `softmax` over the logits; probabilities of overlapping windows are averaged per frame; every (frame, class) with foreground probability ≥ 0.01 becomes a candidate event (`score_events`, `tspot/metric.py:129`), followed by NMS. Rules are in `tspot/postprocess.py` (`nms1`, `snms2`, etc.) |
| Inference entry point | `python -m tspot.evaluate --checkpoint … --labels … --clips … --split … --output …`; per-frame probabilities are saved to `OUTPUT/scores/<video>.npz`. There is no wrapper for an arbitrary single video yet; when integrating, follow `evaluate` in `tspot/evaluate.py:18` |
| Output frame numbers | Frame index within the clip (from 0); the event frame is the frame where the ball touches the ground / the racket |

**Scope**: this model was trained only on professional broadcast footage (US Open, Wimbledon, 28 matches). Its performance from amateur phone camera positions has not been measured,
and the amateur hit benchmark does not publish its videos (see TODO 6.2), so for now it must **not** be promoted or integrated as a model that works on amateur video.

## 3. Coordinate offset defect in the Teniq engine (the "half-pixel offset" from TODO 3.5)

**Location** (Teniq-1 `main` at the time, commit `85e05ef`):

- `engine/tennis_engine/ball.py:42` `decode_candidates(..., pixel_centers: bool = True)`,
  line 51 `offset = .5 if pixel_centers else 0.`, lines 64–65 `(x + offset + centroid) * output_size / width`.
- The call that takes this default path: `engine/tennis_engine/analysis.py:447`
  `decode_candidates(heatmap, (width, height), k=CANDIDATE_COUNT)`, i.e. the main analysis pipeline.
- `decode_heatmap` in the same file (line 23) passes `pixel_centers=False` and does not have the problem.

**Cause**: the training target in `engine/tennis_engine/dataset.py:133` places label index `p` on the heat map by direct scaling (`p × 640/1280`),
and decoding adds half a heat-map pixel by default before scaling back. The round trip gives `p + S/2` with `S = source width / heat-map width`.
So it is not a fixed half pixel; it grows with resolution:

| Output resolution | Offset (both x and y, towards the bottom right) |
|---|---|
| 1280×720 | +1.0 px |
| 1920×1080 | +1.5 px |
| 3840×2160 | +3.0 px |

**Reproduction** (read-only, does not change the repository):

```bash
python bench/handoff/half_pixel_repro.py /path/to/Teniq-1/engine
```

Actual output on 2026-12-02: at 1280×720 the default path is off by `(+1.02, +0.95)` px on average and `decode_heatmap` by `(+0.02, −0.05)`;
at 1080p `(+1.54, +1.43)`; at 4K `(+3.07, +2.86)`.

**Impact**: measured on 1 December on the TrackNet test set (games 8–10, 4-pixel criterion, old TrackNet model):
subtracting 1 pixel from each engine candidate raised the F1 of the cleaned trajectory from 85.0% to 88.3%, and on games 9–10 from 82.4% to 86.2%.
Only "subtract 0" and "subtract 1" were tried. The raw candidate files were in `/tmp` and were lost on reboot, so these two numbers can only be recomputed by exporting the candidates again.
Downstream, in / out calls and ball speed are built on these coordinates; a systematic 3-pixel offset on 4K video is not negligible for close line calls.

**Suggested fix** (for Teniq-1 to decide): pass `pixel_centers=False` at `analysis.py:447`; or make `False` the default
and render the training target in continuous coordinates. After the change, use the script above to confirm the offset is back near 0, then rerun `tracknet-benchmark`.
The problem disappears with BallNet, whose training target and decoding use the same continuous coordinates (section 1).

## 4. On-device version (Core ML)

| Item | Content |
|---|---|
| File | `release/coreml/ballnet-hr768.mlpackage` (mlprogram, FP16, 2.6 MB), converted from the final weights by `cml/convert_bench.py` (coremltools 9.0, torch 2.7.1) |
| Input | `frames`: `1 × 9 × 432 × 768`, `float32`, `[0, 1]`, 3 BGR frames (same as section 1; **not** a Core ML image type, the caller does the resizing and channel concatenation) |
| Output | `logits`: `1 × 3 × 432 × 768`; `sigmoid`, per-frame averaging, decoding and tracking all happen outside the model (section 1) |
| Agreement with PyTorch | Over 13 real windows, the maximum absolute difference of the probability maps is 0.0024 (Neural Engine) / 0.0015 (GPU) |
| Whole-track agreement | On the same 748-frame video, Core ML (Neural Engine) against PyTorch (neither with flip averaging): "found / not found" agrees on every frame; of the 587 frames where both found the ball, 99.7% differ by less than 1 pixel, and 2 frames picked a different candidate (`release/coreml/track-parity.json`) |
| Single model call | Apple M4 (Mac Mini, macOS 26.5) Neural Engine: median **25.6 ms per call** (10th–90th percentile 25.2–26.1); GPU 43.3 ms; CPU only 222 ms. Called from Python, including input / output copies |
| End to end per frame | 748 frames of 1080p / 30 fps video, frame-by-frame sliding window (one call per frame): **51.3 ms per frame**, of which inference 39.4 and decode + resize + post-processing 11.9; i.e. 19.5 frames per second, 0.65× real time |
| Conclusion | With the frame-by-frame scheme used in the benchmark, the M4 **does not reach 30 fps real time**. Calling once every 3 frames would cut inference to about a third, but the accuracy of that scheme has not been measured, so it cannot simply be swapped in. Not measured on iPhone |
| Result file | `release/benchmarks/ballnet-coreml-performance.json` |

## 5. Result files

`release/benchmarks/*.json`, generated from the raw results by `bench/handoff/export_results.py`. Fields follow Teniq-1's
`models/benchmarks/*.json` (`schema_version`, `dataset`, `split`, `date`, `checkpoint.sha256`), and every metric carries
its numerator and denominator (`counts`), a 95% interval and the bootstrap unit.

| File | Content | Status |
|---|---|---|
| `ballnet-wasb-benchmark.json` | Ball tracking, WASB protocol, games 8–10 | Generated |
| `ballnet-vs-wasb-paired.json` | Clip-level paired comparison with WASB's official weights | Generated |
| `tspot-e2espot-benchmark.json` | Video event model, E2E-Spot tennis test set | Generated |
| `ballnet-coreml-performance.json` | Core ML single-call time and end-to-end time per frame | Generated |
| `amateur-ball-benchmark.json` | Amateur ball-tracking test set | Waiting for manual review |
