# Training the tennis engine

## TrackNet

The model initializes from a seeded random state and trains with AdamW. CUDA training uses autocast and gradient scaling. CPU and MPS use float32. A full run validates on all eligible windows from game 8 each epoch and chooses `best.pt` by minimum validation loss. Training writes JSON lines to stdout and to `training.jsonl` in the run directory.

## Local smoke test

Run from the repository root with the engine dependencies already available.

```sh
PYTHONPATH=engine python3 -m tennis_engine train-tracknet \
  --data /tmp/tracknet/dataset/Dataset --out engine/runs/smoke \
  --device cpu --epochs 1 --batch 1 --max-steps 2 --base-channels 8
```

Change `--device cpu` to `--device mps` on an MPS-capable PyTorch installation. Bounded runs use at most eight validation batches, and a partial epoch still validates before saving. The checkpoint records the reduced width and bounded training status.

## Rented CUDA GPU

Use a CUDA-capable Linux instance with Python 3.11+, a compatible CUDA build of PyTorch and TorchVision, and local storage for the JPEGs. Use a bounded run to measure throughput on the GPU you select. The validation log reports `train_windows_per_second`. Keep the dataset and checkpoints in private storage subject to the source terms.

From the repository root on the local machine, substitute the SSH destination and use a remote account with enough persistent disk space.

```sh
GPU_HOST=user@gpu-host
ssh "$GPU_HOST" 'mkdir -p ~/tennis-ai/engine ~/tennis-ai/data ~/tennis-ai/runs'
rsync -az engine/pyproject.toml engine/tennis_engine engine/scripts \
  "$GPU_HOST:~/tennis-ai/engine/"
rsync -a --progress /tmp/tracknet/dataset/Dataset \
  "$GPU_HOST:~/tennis-ai/data/"
```

The dataset should resolve to `~/tennis-ai/data/Dataset/game1/Clip1/Label.csv`. On the GPU host, activate the Python environment and check CUDA before launching the run. Use a persistent terminal session such as `tmux`.

```sh
cd ~/tennis-ai
python3 -c 'import torch, torchvision, cv2, numpy, scipy, pydantic; assert torch.cuda.is_available()'

bash engine/scripts/train_gpu.sh data/Dataset runs/warmup --max-steps 100

bash engine/scripts/train_gpu.sh data/Dataset runs/tracknet
```

The script defaults to CUDA, 20 epochs, batch size 4 and four workers. Pass CLI options after the two paths to change those settings. A custom split can be supplied as `--split-config path.json`. Its format is illustrated below with the default split.

```json
{
  "train": [1, 2, 3, 4, 5, 6, 7],
  "validation": [8],
  "test": [9, 10]
}
```

## Resume and retrieve

`last.pt` is saved after validation and every 250 training steps by default. `best.pt` is written after a complete epoch improves full validation loss. Both checkpoints contain the model, optimizer, CUDA scaler state where applicable, epoch and minibatch cursors, and split provenance. Resume with the same seed, batch size, model width, learning rate and split. `--epochs` and `--max-steps` are cumulative limits. Seeded epoch permutations and fixed settings reproduce the order of training examples. Exact numerical reproducibility depends on the PyTorch build and hardware.

```sh
bash engine/scripts/train_gpu.sh data/Dataset runs/tracknet \
  --resume runs/tracknet/last.pt
```

Copy the checkpoint and log files back over SSH. Retrieve `last.pt` and `best.pt` together if training will continue locally.

```sh
mkdir -p engine/runs/tracknet
rsync -a "$GPU_HOST:~/tennis-ai/runs/tracknet/best.pt" \
  "$GPU_HOST:~/tennis-ai/runs/tracknet/last.pt" \
  "$GPU_HOST:~/tennis-ai/runs/tracknet/training.jsonl" engine/runs/tracknet/

PYTHONPATH=engine python3 -m tennis_engine benchmark-tracknet \
  --data /tmp/tracknet/dataset/Dataset --weights engine/runs/tracknet/best.pt \
  --split test -o engine/outputs/test
```


## Court keypoints and events

Run from the repository root on the CUDA host after placing the dataset at `data/Dataset`. The audit is CPU work and can also run before transfer. Set `AUDIT_DIR` to a private directory outside the checkout. Review the generated `contact-sheet.png` images and the decisions and coverage in `audit-summary.json` and per-clip `audit.json` files. Keep the same game split throughout.

```sh
export PYTHONPATH=engine
AUDIT_DIR="$HOME/tennis-e1-audit"
python3 -m tennis_engine court-audit --data data/Dataset --out "$AUDIT_DIR"

bash engine/scripts/train_court_gpu.sh data/Dataset "$AUDIT_DIR" runs/court
bash engine/scripts/train_events_gpu.sh data/Dataset runs/events --labels "$AUDIT_DIR"

python3 -m tennis_engine benchmark-court --data data/Dataset --labels "$AUDIT_DIR" \
  --weights runs/court/best.pt --out runs/bench-court --device cuda
python3 -m tennis_engine benchmark-events --data data/Dataset --labels "$AUDIT_DIR" \
  --weights runs/events/best.pt --out runs/bench-events --device cuda
```

Court augmentation applies projective pan, tilt, zoom and rotation, followed by random crops and photometric noise. Labels follow the exact image transform. Off-image channels receive an empty heatmap. Event training mixes clean and corrupted annotation trajectories. When court audit labels are supplied, calibration features are randomly withheld during training to exercise missing court data.

After training a native TrackNet checkpoint on the same split, initialize a fresh event optimizer from the ground-truth model and fine-tune with TrackNet predictions. Benchmark the original and fine-tuned event checkpoints on the same input protocol. For a paired production heuristic comparison, add `--player-weights /private/path/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` using the separately obtained official TorchVision checkpoint. For a bounded player pass, `--player-clips-per-game` selects the shortest accepted clips per held-out game. The trajectory-only comparison still scores the full test split.

```sh
bash engine/scripts/train_events_gpu.sh data/Dataset runs/events-tracknet \
  --labels "$AUDIT_DIR" --trajectories-from runs/tracknet/best.pt \
  --initialize-from runs/events/best.pt --epochs 12 --learning-rate .0003

python3 -m tennis_engine benchmark-events --data data/Dataset --labels "$AUDIT_DIR" \
  --weights runs/events/best.pt --trajectories-from runs/tracknet/best.pt \
  --out runs/bench-events-before-finetune --device cuda
python3 -m tennis_engine benchmark-events --data data/Dataset --labels "$AUDIT_DIR" \
  --weights runs/events-tracknet/best.pt --trajectories-from runs/tracknet/best.pt \
  --out runs/bench-events-tracknet --device cuda
```

The new trainers write `training.jsonl`, `last.pt` and, after complete validation, `best.pt`. Resume with the same settings and data, including the same TrackNet checkpoint for predicted-trajectory runs. Supply `--resume runs/court/last.pt` or the corresponding event checkpoint. Event fine-tuning uses `--initialize-from` only on the first invocation. Each invocation with `--trajectories-from` decodes that checkpoint's trajectories for its split. The programs check the declared game split and label fingerprints before held-out evaluation.

For a bounded local check, run the same CLI entry points with `--device cpu --batch 2 --base-channels 4 --epochs 1 --max-steps 8` in a separate output directory. Use `--device mps` when PyTorch can access MPS. Benchmark a bounded checkpoint with `last.pt` when it stopped before the first complete validation epoch.
