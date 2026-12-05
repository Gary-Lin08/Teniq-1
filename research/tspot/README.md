# tspot

An independent PyTorch RGB tennis event spotter: torchvision RegNet-Y 400MF or
800MF, residual-block Temporal Shift or Gate-Shift, and a bidirectional GRU.
The implementation follows the architectural ideas in Hong et al., *Spotting
Temporally Precise, Fine-Grained Events in Video*, ECCV 2022. Temporal Shift
follows Lin et al., ICCV 2019; Gate-Shift follows Sudhakaran et al., CVPR 2020.
Training, MP4 loading and inference are our implementation. The reference AP
metric and NMS protocol are ported with the original BSD-3-Clause attribution;
see `LICENSE.reference` and the notices in `metric.py` and the test oracle.

Results of the trained models are in `release/benchmarks/tspot-e2espot-benchmark.json`, and the
wording they support is fixed in `docs/claims.md` (sections 0 and 3): on our own copies of the test
videos the five-model ensemble run at stride 25 is, at one-frame tolerance, significantly above the re-run
AdaSpot, T-DEED and E2E-Spot checkpoints; AdaSpot is significantly higher at exact-frame tolerance. Weights are not distributed here. RGB+flow
ensembling is outside this scope.

## Layout and dependencies

Run commands from the workspace root, with PyTorch, torchvision, OpenCV and NumPy
installed. Tests use the standard library `unittest`. There is no timm, sklearn,
network access, automatic download, or installation step.

```text
third_party/spot/data/tennis/
  class.txt                  # six foreground names, one per line
  train.json
  val.json
  test.json
data/spot_clips/
  <match>/
    <match>_<start>_<end>.mp4  # exact annotated local frame indices
weights/
  regnet_y_400mf.pth          # optional, already supplied torchvision state_dict
  regnet_y_800mf.pth
tspot/
  runs/                      # created by commands below
```

The match folder is the video ID with its last two underscore-separated fields
removed. Flat `CLIPS/<video>.mp4` is also accepted for synthetic fixtures. Source
metadata width/height may describe the original broadcast; actual decoded frames
supply dimensions. Production MP4s are expected to be 398x224. Clip files must be
complete before training/evaluation: missing files, undecodable frames and frame
counts differing from `num_frames` stop the run. Splits are never silently reduced
to available clips. On first access, the reader sequentially decodes the selected
clip to verify its actual frame count; a per-worker memory cache and optional
on-disk cache keyed by resolved path, size and nanosecond mtime avoid repeats.
CLI runs store that cache in their output directory. A window uses one frame seek
and sequential reads; no FPS resampling or frame-index conversion occurs.

## GPU training

Use the GPU server's Python interpreter (shown as `python` below). The laptop
interpreter for tests is `/opt/miniconda3/bin/python3`. These commands assume
local torchvision ImageNet state dictionaries already exist; omit `--weights`
for random initialization. A timm checkpoint is not interchangeable.

```bash
python -m tspot.train \
  --backbone regnet_y_400mf --temporal gate \
  --weights weights/regnet_y_400mf.pth \
  --labels third_party/spot/data/tennis --clips data/spot_clips \
  --output tspot/runs/400mf --device cuda --dtype bf16 \
  --length 100 --stride 50 --epochs 100 --warmup-epochs 5 \
  --samples-per-epoch 10000 --batch-size 4 --workers 4 \
  --lr 0.0003 --foreground-weight 5 --val-every 5 --mixup

python -m tspot.train \
  --backbone regnet_y_800mf --temporal gate \
  --weights weights/regnet_y_800mf.pth \
  --labels third_party/spot/data/tennis --clips data/spot_clips \
  --output tspot/runs/800mf --device cuda --dtype bf16 \
  --length 100 --stride 50 --epochs 100 --warmup-epochs 5 \
  --samples-per-epoch 10000 --batch-size 4 --workers 4 \
  --lr 0.0003 --foreground-weight 5 --val-every 5 --mixup
```

Batch size may need adjustment for GPU memory. All entry points limit Torch CPU
threads to two, including workers. `--dtype fp32` disables autocast. FP16 is never
used. The 2D backbone uses channels-last; 3D gate weights retain their native
layout. The GRU and classifiers run in FP32 for portable BF16 operation. The
laptop must not run these real-data training commands.

Training samples videos in proportion to frame count, then uses the reference
start formula `-5 + randint(0, max(0, n-1+10-length))`. It crops a temporally
consistent random 224-wide strip, applies consistent colour jitter and optionally
flips (`--flip`). Flips are disabled by default; court identity labels are kept.
Padding is zero after normalization, matching the reference frame reader.
`--dilation N` dilates training labels in annotation order. Evaluation labels
remain exact. `--mixup` draws Beta(0.2,0.2) weights and retains both integer target
sequences; the loss mixes their foreground-weighted CE terms. Without mixup, CE
uses the usual weighted-mean normalization; with mixup it uses the reference's
soft-target weighted sum divided by frame count.

`--temporal shift` selects fixed one-step shifts; `none` is an ablation. Gate-Shift
uses tanh gates on one quarter of channels, two opposing shifts, local residuals
and within-group channel shuffling. Each residual branch mixes before its first
1x1 convolution. `--auxiliary` adds Smooth-L1 regression of the signed distance
`nearest_event_frame - current_frame`, clipped to +/-window length and divided
by window length. It is disabled by default; its loss weight is
`--offset-weight 0.1`. Padding and videos without events are excluded from that
auxiliary loss. The auxiliary prediction does not alter event timestamps.

AdamW uses linear warmup, cosine decay, gradient clipping and EMA (default
0.999, including BN statistics). A non-finite loss, gradient norm, parameter or
buffer restores `last.pt`, including optimizer, scheduler, EMA and all RNG states.
The entire failed epoch is retried, at most `--max-rollbacks 2` times. A repeated
failure stops with the good state preserved; it does not silently skip data.

Every epoch writes `epoch-NNNN.pt` and atomically updates `last.pt`. Snapshots are
full resumable states and can consume substantial disk space. `train.jsonl`
records epoch losses, learning rates, validation metrics and rollback failures.
Every N epochs (and the final epoch), EMA weights are evaluated on validation.
`best.pt` is selected solely by mean **pre-NMS validation mAP at tolerances 1,2,4**,
as in reference training. Ties keep the earlier checkpoint. Test inference runs
once after training using that checkpoint's EMA, writing `test-best/`.

To resume, repeat the same training command and add:

```text
--resume tspot/runs/400mf/last.pt
```

Keep `best.pt` beside the checkpoint (or already in the output directory). Recipe
changes, including total epochs, are rejected so the restored cosine schedule
remains consistent. Local ImageNet weights are not reloaded on resume. Only load
trusted checkpoints: resumable snapshots contain Python and NumPy RNG state and
use `torch.load(..., weights_only=False)`.

## Evaluation

```bash
python -m tspot.evaluate \
  --checkpoint tspot/runs/400mf/best.pt --split test \
  --labels third_party/spot/data/tennis --clips data/spot_clips \
  --output tspot/runs/400mf/test-eval --device cuda --dtype bf16 \
  --length 100 --stride 50 --batch-size 1 --workers 4 --nms-window 1

python -m tspot.evaluate \
  --checkpoint tspot/runs/800mf/best.pt --split test \
  --output tspot/runs/800mf/test-eval --device cuda --dtype bf16 \
  --length 100 --stride 50 --batch-size 1 --workers 4 --nms-window 1
```

Evaluation retains the full decoded 398x224 image. The default window stride is
half the window length; the reported five-model result uses `--stride 25`.
`--flip-average` averages the probabilities of the original and the horizontally
mirrored view (it did not help on validation and is not used). Starts follow reference five-frame boundary padding;
extra final windows ensure coverage for arbitrary valid strides and short clips.
Overlapping **probabilities** are averaged per real frame. Outputs:

- `scores/<video>.npz`: float32 `[num_frames,7]` probabilities and integer support
  counts. Column 0 is background; columns 1..6 follow `class.txt` order.
- `events.raw.json.gz`: each foreground class/frame with probability >=0.01.
- `events.nms.json.gz`: class-wise local maximum suppression, radius 1 by default.
- `metrics.json`: raw/NMS mAP fractions at tolerances 0,1,2,4 (multiply by 100 for
  percent), plus the validation selection metric.

AP ranks probabilities stably, matches the nearest as-yet-unmatched ground-truth
frame within inclusive tolerance, and integrates reverse-max interpolated
precision over the number of ground-truth events. mAP averages classes present
in the truth. Every annotated video must be present in predictions. NMS keeps
equal-score ties; even a suppressed peak suppresses lower nearby scores. This is
local-max suppression rather than iterative greedy NMS. Raw and NMS scores are
both reported; do not tune thresholds, stride or NMS on the test split.

## CPU checks

```bash
/opt/miniconda3/bin/python3 -m unittest tspot.tests.test_tspot -v
/opt/miniconda3/bin/python3 -m tspot.train --help
/opt/miniconda3/bin/python3 -m tspot.evaluate --help
```

Tests generate tiny lossy MP4 fixtures with OpenCV, verify every frame and seek,
both padding ends, sampling, dilation, mixup, coverage, inference artifacts,
400MF forward/backward on `[2,16,3,64,96]` for both mixers, 800MF BF16 forward,
no cross-video temporal shifts, EMA and complete checkpoint rollback. Randomized
AP and NMS tests compare against minimal reference functions copied **only into
the test oracle**, preserving their BSD licence; third-party scripts are not
executed or imported. All synthetic temporary files are created under `tspot/`.
