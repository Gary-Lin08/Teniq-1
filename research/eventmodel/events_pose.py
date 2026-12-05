"""Hit/bounce spotting from the ball track plus player pose (no pixels).

A small temporal CNN on a 30 Hz grid.  Inputs: ball position, velocity, acceleration and
turn; for the near and the far player: ball position relative to the body, distance to the
closest wrist, height above the feet and wrist speed, all in units of the player's box height.

Training data
  - TrackNet tennis dataset, games 1-8 (broadcast; ball labels with hit/bounce status, no pose),
  - the DEV split of the public amateur benchmark (4 clips, ball track + COCO-17 pose).
Protocol
  - leave-one-clip-out over the dev clips picks the decoding thresholds,
  - the benchmark's frozen TEST split is scored once with the final model.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from event_score import BENCH, load_truth, prf, score_clip  # noqa: E402
from collections import Counter  # noqa: E402

GRID = 30.
BALL, PLAYER = 12, 7
FEATURES = BALL + 2 * PLAYER + 1
WRISTS, ANKLES = (9, 10), (15, 16)
DEV = ("tennis_demo3", "felix", "clay_am_40s", "hard_pro_40s")
TEST = ("clay_pro_40s", "clay_am2_40s", "grass_pro_40s", "grass_am_40s")
PHONE = ("felix", "hard_pro_40s", "grass_am_40s")


class Sequence:
    def __init__(self, name, fps, size, ball, real, players, events):
        self.name, self.fps, self.size = name, float(fps), size
        self.ball, self.real, self.players, self.events = ball, real, players, events  # native frames
        self.frames = len(ball)


def load_fixture(clip):
    doc = json.loads((BENCH / "data" / "fixtures" / f"{clip}_event.json").read_text())
    n = len(doc["kalman_centers"])
    ball = np.full((n, 2), np.nan)
    for i, centre in enumerate(doc["kalman_centers"]):
        if centre is not None:
            ball[i] = centre
    real = np.asarray([bool(v) for v in doc["kalman_is_real"]], dtype=float)
    players = np.full((n, 2, 4 + 4 + 2), np.nan)  # box, wrists (2x2), feet point
    for i, row in enumerate(doc["players_per_frame"]):
        for side, player in enumerate((row or [])[:2]):
            if not player or not player.get("box"):
                continue
            box = np.asarray(player["box"], dtype=float)
            kps, conf = np.asarray(player["kps_xy"], dtype=float), np.asarray(player["kps_conf"], dtype=float)
            wrists = np.where(conf[list(WRISTS), None] > .2, kps[list(WRISTS)], np.nan).ravel()
            feet = np.asarray([(box[0] + box[2]) / 2, box[3]])
            players[i, side] = np.r_[box, wrists, feet]
    _, truth = load_truth(BENCH / "data" / "gt" / f"{clip}.events_gt.json")
    events = [(frame, 1 if label == "H" else 2) for frame, label, _ in truth]
    return Sequence(clip, doc["fps"], (doc["width"], doc["height"]), ball, real, players, events)


def load_tracknet(data, games):
    sequences = []
    for game in games:
        for folder in sorted((data / f"game{game}").glob("Clip*")):
            rows = list(csv.DictReader(open(folder / "Label.csv", newline="")))
            ball = np.full((len(rows), 2), np.nan)
            events = []
            for i, row in enumerate(rows):
                if row["x-coordinate"] and int(row["visibility"]) in (1, 2, 3):
                    ball[i] = float(row["x-coordinate"]), float(row["y-coordinate"])
                if row["status"] in ("1", "2"):
                    events.append((i, int(row["status"])))
            sequences.append(Sequence(f"game{game}/{folder.name}", 30., (1280, 720), ball,
                                      np.isfinite(ball[:, 0]).astype(float),
                                      np.full((len(rows), 2, 10), np.nan), events))
    return sequences


def resample(values, source_time, grid_time):
    """Linear interpolation per column; a grid sample is valid only between two valid neighbours."""
    flat = values.reshape(len(values), -1)
    out = np.full((len(grid_time), flat.shape[1]), np.nan)
    right = np.clip(np.searchsorted(source_time, grid_time, side="left"), 0, len(source_time) - 1)
    left = np.clip(right - 1, 0, len(source_time) - 1)
    exact = np.isclose(source_time[right], grid_time)
    left = np.where(exact, right, left)
    span = np.maximum(source_time[right] - source_time[left], 1e-9)
    weight = np.where(exact, 0., (grid_time - source_time[left]) / span)[:, None]
    out[:] = flat[left] * (1 - weight) + flat[right] * weight
    return out.reshape((len(grid_time),) + values.shape[1:])


def features(seq, *, time_scale=1., flip=False, drop_players=False, noise=0., rng=None):
    width, height = seq.size
    source_time = np.arange(seq.frames) / seq.fps
    step = time_scale / GRID
    grid_time = np.arange(0, source_time[-1] + 1e-9, step)
    ball = resample(seq.ball, source_time, grid_time)
    real = resample(seq.real[:, None], source_time, grid_time)[:, 0]
    players = resample(seq.players, source_time, grid_time)
    if noise and rng is not None:
        ball = ball + rng.normal(0, noise * width, ball.shape)
    if flip:
        ball[:, 0] = width - ball[:, 0]
        players[:, :, [0, 2]] = width - players[:, :, [2, 0]]
        players[:, :, [4, 6, 8]] = width - players[:, :, [4, 6, 8]]
    out = np.zeros((len(grid_time), FEATURES), dtype=np.float32)
    out[:, -1] = 1
    valid = np.isfinite(ball).all(axis=1)
    pos = np.nan_to_num(ball / width)
    out[:, 0], out[:, 1] = pos[:, 0], np.nan_to_num(ball[:, 1] / height)
    out[:, 2], out[:, 3] = valid, np.nan_to_num(real) * valid
    velocity = np.zeros_like(pos)
    pair = valid[1:] & valid[:-1]
    velocity[1:] = (pos[1:] - pos[:-1]) * pair[:, None] * GRID  # image widths per (scaled) second
    before, after = velocity[:-1], velocity[1:]
    both = np.r_[False, pair[:-1] & pair[1:], False] if len(pos) > 2 else np.zeros(len(pos), bool)
    out[:, 4:6] = velocity
    if len(pos) > 2:
        out[1:-1, 6:8] = (after[1:] - before[1:]) * both[1:-1, None]
        norms = np.linalg.norm(before[1:], axis=1) * np.linalg.norm(after[1:], axis=1)
        cosine = np.divide((before[1:] * after[1:]).sum(axis=1), norms, out=np.ones_like(norms), where=norms > 1e-9)
        out[1:-1, 8] = (1 - np.clip(cosine, -1, 1)) / 2 * both[1:-1]
        out[1:-1, 9] = np.log1p(np.linalg.norm(before[1:], axis=1)) * both[1:-1]
        out[1:-1, 10] = np.log1p(np.linalg.norm(after[1:], axis=1)) * both[1:-1]
        out[1:-1, 11] = ((before[1:, 1] > 0) & (after[1:, 1] < 0)) * both[1:-1]
    if not drop_players:
        for side in range(2):
            p = players[:, side]
            box_height = p[:, 3] - p[:, 1]
            ok = np.isfinite(box_height) & (box_height > 4) & valid
            if not ok.any():
                continue
            h = np.where(ok, box_height, 1.)
            centre = np.c_[(p[:, 0] + p[:, 2]) / 2, (p[:, 1] + p[:, 3]) / 2]
            wrists = p[:, 4:8].reshape(-1, 2, 2)
            distance = np.linalg.norm(wrists - ball[:, None], axis=2) / h[:, None]
            closest = np.where(np.isfinite(distance).any(axis=1), np.nanmin(np.where(np.isfinite(distance), distance, np.inf), axis=1), 5.)
            wrist_speed = np.zeros(len(p))
            moved = np.linalg.norm(np.diff(wrists, axis=0), axis=2) * GRID / h[1:, None]
            wrist_speed[1:] = np.nan_to_num(np.nanmax(np.where(np.isfinite(moved), moved, -np.inf), axis=1), neginf=0.)
            base = BALL + side * PLAYER
            block = np.c_[np.ones(len(p)), (ball[:, 0] - centre[:, 0]) / h, (ball[:, 1] - centre[:, 1]) / h,
                          np.clip(closest, 0, 5), (ball[:, 1] - p[:, 9]) / h, np.clip(wrist_speed, 0, 20) / 5,
                          box_height / height]
            out[:, base:base + PLAYER] = np.where(ok[:, None], np.clip(np.nan_to_num(block), -8, 8), 0.)
    target = np.zeros(len(grid_time), dtype=np.int64)
    for frame, kind in seq.events:
        index = int(round(frame / seq.fps / step))
        for offset in (-1, 0, 1):
            if 0 <= index + offset < len(target) and (offset == 0 or target[index + offset] == 0):
                target[index + offset] = kind
    return out, target, grid_time


class Net(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.inp = nn.Conv1d(FEATURES, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(width, width, 3, dilation=d, padding=d), nn.GELU(),
                                                  nn.Dropout(.15), nn.Conv1d(width, width, 1))
                                    for d in (1, 2, 4, 8, 1, 2))
        self.head = nn.Conv1d(width, 3, 1)

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = x + block(torch.relu(x))
        return self.head(torch.relu(x))


_BANK = {}


def variants(seq, pose):
    """Cached augmented views of one sequence: time scale x mirror (x players dropped)."""
    key = (seq.name, pose)
    if key not in _BANK:
        views = []
        for time_scale in (.8, .9, 1., 1.12, 1.25):
            for flip in (False, True):
                for drop in ((False, True) if pose else (False,)):
                    x, y, _ = features(seq, time_scale=time_scale, flip=flip, drop_players=drop)
                    views.append((x, y, drop))
        _BANK[key] = views
    return _BANK[key]


def train(train_broadcast, train_pose, *, seed, steps=1500, window=96, batch=32):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Net().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1., 6., 6.], device=device))
    model.train()
    for _ in range(steps):
        xs, ys = [], []
        for item in range(batch):
            from_pose = bool(train_pose) and item % 2 == 0
            pool = train_pose if from_pose else train_broadcast
            views = variants(pool[rng.integers(len(pool))], from_pose)
            if from_pose:  # players kept three times out of four
                keep = rng.random() < .75
                views = [v for v in views if v[2] != keep]
            x, y, _ = views[rng.integers(len(views))]
            if len(x) < window:
                pad = window - len(x)
                x = np.pad(x, ((0, pad), (0, 0)))
                y = np.pad(y, (0, pad))
            start = rng.integers(len(x) - window + 1)
            x = x[start:start + window].copy()
            x[:, :2] += rng.normal(0, .002, (window, 2)).astype(np.float32) * x[:, 2:3]
            xs.append(x.T)
            ys.append(y[start:start + window])
        logits = model(torch.from_numpy(np.stack(xs)).to(device))
        loss = loss_fn(logits, torch.from_numpy(np.stack(ys)).to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.cpu().eval()


@torch.inference_mode()
def probabilities(models, seq):
    """Mean class probabilities on native frames (flip-averaged ensemble)."""
    total = None
    for flip in (False, True):
        x, _, grid_time = features(seq, flip=flip)
        tensor = torch.from_numpy(x.T.copy()).unsqueeze(0)
        for model in models:
            scores = model(tensor).softmax(dim=1)[0].T.numpy()
            total = scores if total is None else total + scores
    total /= 2 * len(models)
    native = np.arange(seq.frames) / seq.fps
    return np.column_stack([np.interp(native, grid_time, total[:, c]) for c in range(3)])


def decode(prob, fps, hit_threshold, bounce_threshold, separation_s):
    separation = max(1, round(separation_s * fps))
    radius = max(1, round(.05 * fps))
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    candidates = []
    for channel, label, threshold in ((1, "H", hit_threshold), (2, "B", bounce_threshold)):
        score = np.convolve(prob[:, channel], kernel, mode="same")
        for i in range(len(score)):
            lo, hi = max(0, i - radius), min(len(score), i + radius + 1)
            if score[i] >= threshold and score[i] == score[lo:hi].max():
                candidates.append((float(score[i]), i, label))
    kept, blocked = [], np.zeros(len(prob), dtype=bool)
    for score, i, label in sorted(candidates, reverse=True):
        if not blocked[i]:
            kept.append((i, label, score))
            blocked[max(0, i - separation + 1):i + separation] = True
    return sorted(kept)


def score(preds_by_clip, clips):
    total, phone = Counter(), Counter()
    per_clip = {}
    for clip in clips:
        fps, truth = load_truth(BENCH / "data" / "gt" / f"{clip}.events_gt.json")
        c = score_clip([(f, l) for f, l, _ in preds_by_clip[clip]], truth, fps)
        per_clip[clip] = c
        total += c
        if clip in PHONE:
            phone += c
    return total, phone, per_clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "Dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "amateur-events" / "events-pose")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--final-test", action="store_true", help="Score the frozen test split (once per system version).")
    args = parser.parse_args()
    torch.set_num_threads(8)

    broadcast = load_tracknet(args.data, range(1, 9))
    dev = {clip: load_fixture(clip) for clip in DEV}
    print(f"broadcast clips {len(broadcast)}, events {sum(len(s.events) for s in broadcast)}; "
          f"dev clips {len(dev)}, events {sum(len(s.events) for s in dev.values())}")

    held_out = {}
    for clip in DEV:  # leave one dev clip out
        models = [train(broadcast, [s for name, s in dev.items() if name != clip], seed=seed, steps=args.steps)
                  for seed in range(args.seeds)]
        held_out[clip] = probabilities(models, dev[clip])
        print(f"  fold {clip} done", flush=True)

    best = None
    for hit_threshold in (.2, .3, .4, .5, .6, .7):
        for bounce_threshold in (.2, .3, .4, .5, .6, .7):
            for separation in (.12, .2, .3):
                preds = {clip: decode(held_out[clip], dev[clip].fps, hit_threshold, bounce_threshold, separation) for clip in DEV}
                total, _, _ = score(preds, DEV)
                value = prf(total, "B")[2] + prf(total, "H")[2]
                if best is None or value > best[0]:
                    best = (value, hit_threshold, bounce_threshold, separation)
    _, hit_threshold, bounce_threshold, separation = best
    preds = {clip: decode(held_out[clip], dev[clip].fps, hit_threshold, bounce_threshold, separation) for clip in DEV}
    total, phone, per_clip = score(preds, DEV)
    report = {"decoding": {"hit_threshold": hit_threshold, "bounce_threshold": bounce_threshold, "separation_s": separation},
              "dev_leave_one_clip_out": {"bounce_prf": prf(total, "B"), "hit_prf": prf(total, "H"),
                                         "phone_bounce_prf": prf(phone, "B"), "phone_hit_prf": prf(phone, "H"),
                                         "per_clip": {k: {"bounce_f1": prf(c, "B")[2], "hit_f1": prf(c, "H")[2]} for k, c in per_clip.items()}}}
    print(f"decoding: hit>={hit_threshold} bounce>={bounce_threshold} separation {separation}s")
    print(f"DEV leave-one-clip-out  bounce F1 {prf(total, 'B')[2]:.3f}  hit F1 {prf(total, 'H')[2]:.3f}"
          f"   (phone clips: {prf(phone, 'B')[2]:.3f} / {prf(phone, 'H')[2]:.3f})")
    for clip, c in per_clip.items():
        print(f"   {clip:16} bounce {prf(c, 'B')[2]:.3f}  hit {prf(c, 'H')[2]:.3f}  conf {c['confusion']} spur {c['spurious']}")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.final_test:
        models = [train(broadcast, list(dev.values()), seed=seed, steps=args.steps) for seed in range(args.seeds)]
        torch.save({"format": "events-pose-v1", "models": [m.state_dict() for m in models], "decoding": report["decoding"]},
                   args.out / "events-pose.pt")
        test = {clip: load_fixture(clip) for clip in TEST}
        preds = {clip: decode(probabilities(models, test[clip]), test[clip].fps, hit_threshold, bounce_threshold, separation) for clip in TEST}
        (args.out / "preds").mkdir(exist_ok=True)
        for clip, events in preds.items():
            (args.out / "preds" / f"{clip}.pred.json").write_text(json.dumps({
                "fps": test[clip].fps, "events": [{"frame": f, "label": "HIT" if l == "H" else "BOUNCE", "confidence": s} for f, l, s in events]}))
        total, phone, per_clip = score(preds, TEST)
        report["test"] = {"bounce_prf": prf(total, "B"), "hit_prf": prf(total, "H"),
                          "per_clip": {k: {"bounce_f1": prf(c, "B")[2], "hit_f1": prf(c, "H")[2]} for k, c in per_clip.items()}}
        print(f"TEST (frozen split)     bounce P/R/F1 {'/'.join(f'{v:.3f}' for v in prf(total, 'B'))}   hit P/R/F1 {'/'.join(f'{v:.3f}' for v in prf(total, 'H'))}")
        for clip, c in per_clip.items():
            print(f"   {clip:16} bounce {prf(c, 'B')[2]:.3f}  hit {prf(c, 'H')[2]:.3f}  conf {c['confusion']} spur {c['spurious']}")
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
