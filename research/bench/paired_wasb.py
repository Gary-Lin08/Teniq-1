"""Paired comparison of our ball tracker with the WASB authors' released model on the same clips.

Both systems are scored by the same function (bench/ball_wasb.count, WASB tennis protocol, 4 px)
on every labelled frame of games 8-10.  The difference is bootstrapped over clips with the SAME
resampled clips for both systems, so clip difficulty cancels and the interval of the difference is
much narrower than the interval of either score.

Inputs: our exported candidates (peaks.json) and the per-frame tracker output written by
bench/wasb_official.sh (one JSON line per clip: image path -> x, y, visi, score).
"""

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))
from ball_wasb import count, labels, metrics, pooled  # noqa: E402
from ballnet.tracking import track  # noqa: E402

KEYS = ("f1", "accuracy", "precision", "recall")


def wasb_tracks(path: Path) -> dict[str, dict[int, tuple[float, float]]]:
    clips = {}
    for line in path.read_text().splitlines():
        for image, row in json.loads(line).items():
            parts = Path(image).parts
            key = f"{parts[-3]}/{parts[-2]}"
            if key in clips and int(Path(image).stem) in clips[key]:
                raise ValueError(f"{image} appears twice in {path}")
            clips.setdefault(key, {})[int(Path(image).stem)] = (row["x"], row["y"]) if row["visi"] else None
    return clips


def as_list(found: dict, frames: list[int]):
    return [SimpleNamespace(xy=found[f]) if found.get(f) is not None else None for f in frames]


def correct(truth, predictions, frames, threshold=4.):
    """Per-frame right/wrong (TP or TN counts as right), for the frame-level sign test."""
    out = {}
    for frame, (visible, point) in truth.items():
        index = frame - frames[0]
        pred = predictions[index] if 0 <= index < len(predictions) else None
        if visible:
            out[frame] = pred is not None and ((pred.xy[0] - point[0]) ** 2 + (pred.xy[1] - point[1]) ** 2) ** .5 < threshold
        else:
            out[frame] = pred is None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--wasb", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--games", type=int, nargs="+", default=[8, 9, 10])
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    document = json.loads(args.peaks.read_text())
    ours_clips = {k: c for k, c in document["clips"].items() if c["game"] in args.games}
    theirs = wasb_tracks(args.wasb)
    missing = sorted(set(ours_clips) - set(theirs))
    if missing:
        raise SystemExit(f"WASB output has no rows for {missing}")
    keys = sorted(ours_clips)
    a, b, wins, right_a, right_b = [], [], [0, 0, 0], 0, 0
    only_a = only_b = 0
    rows = []
    for key in keys:
        clip = ours_clips[key]
        truth = labels(args.data, key)
        mine = track(clip["peaks"])
        other = as_list(theirs[key], clip["frames"])
        ca, cb = count(truth, mine, clip["frames"], 4.), count(truth, other, clip["frames"], 4.)
        a.append(ca)
        b.append(cb)
        fa, fb = metrics(ca)["f1"], metrics(cb)["f1"]
        wins[0 if fa > fb else 1 if fa < fb else 2] += 1
        ra, rb = correct(truth, mine, clip["frames"]), correct(truth, other, clip["frames"])
        only_a += sum(ra[f] and not rb[f] for f in ra)
        only_b += sum(rb[f] and not ra[f] for f in ra)
        rows.append({"clip": key, "frames": len(truth), "ours_f1": fa, "wasb_f1": fb, "ours": ca, "wasb": cb})

    pa, pb = pooled(a), pooled(b)
    rng = random.Random(args.seed)
    diffs = {k: [] for k in KEYS}
    for _ in range(args.replicates):
        picks = [rng.randrange(len(keys)) for _ in keys]
        ra, rb = pooled([a[i] for i in picks]), pooled([b[i] for i in picks])
        for k in KEYS:
            diffs[k].append(ra[k] - rb[k])
    report = {"protocol": "WASB tennis, visible flags {1,2}, TP if distance < 4 px, every labelled frame, same scorer for both",
              "games": args.games, "clips": len(keys), "frames": sum(r["frames"] for r in rows),
              "bootstrap": {"unit": "clip", "paired": True, "replicates": args.replicates, "seed": args.seed},
              "ours": pa, "wasb_official": pb, "difference": {},
              "clips_ours_better_worse_tied": wins,
              "frames_only_ours_right": only_a, "frames_only_wasb_right": only_b, "per_clip": rows}
    for k in KEYS:
        values = sorted(diffs[k])
        report["difference"][k] = {
            "point": pa[k] - pb[k], "ci95": [values[int(.025 * len(values))], values[int(.975 * len(values)) - 1]],
            "share_of_replicates_above_zero": sum(v > 0 for v in values) / len(values)}
    # exact two-sided sign test on discordant frames (frames within a clip are correlated, so this
    # is reported as supporting evidence only; the clip-level interval is the headline)
    n, k = only_a + only_b, min(only_a, only_b)
    from math import comb
    report["frame_sign_test_p"] = min(1., 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.

    print(f"{len(keys)} clips, {report['frames']} labelled frames, games {args.games}")
    for name, row in (("ours", pa), ("WASB official", pb)):
        print(f"  {name:14} P {row['precision']*100:5.2f}  R {row['recall']*100:5.2f}  F1 {row['f1']*100:5.2f}  Acc {row['accuracy']*100:5.2f}  "
              f"tp/fp1/fp2/fn/tn {row['tp']}/{row['fp1']}/{row['fp2']}/{row['fn']}/{row['tn']}")
    for k in KEYS:
        d = report["difference"][k]
        print(f"  d {k:9} {d['point']*100:+.2f}  95% CI [{d['ci95'][0]*100:+.2f}, {d['ci95'][1]*100:+.2f}]  P(d>0) {d['share_of_replicates_above_zero']:.3f}")
    print(f"  clips ours better / worse / tied: {wins}")
    print(f"  frames only ours right {only_a}, only WASB right {only_b}, sign test p = {report['frame_sign_test_p']:.4g}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
