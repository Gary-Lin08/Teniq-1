"""Score cached TrackNet detections under the WASB tennis protocol.

Protocol (nttcom/WASB-SBDT, configs/dataset/tennis.yaml, utils/evaluator.py):
  train games 1-7, test games 8-10, visible = visibility flag in {1, 2},
  TP when the predicted centre is strictly closer than 4 px (1280x720) to the label,
  FP1 = wrong place on a visible frame, FP2 = prediction on a non-visible frame,
  FN = no prediction on a visible frame.  Every labelled frame is scored, including
  the frames at clip starts for which a 3-frame model has no output (counted FN/TN).

Game 8 was our validation game (checkpoint selection and cleaning hyperparameters),
so the games 8-10 number is slightly optimistic for us; games 9-10 is reported too.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from tennis_engine.peak_dataset import PeakDataset  # noqa: E402

VISIBLE = {1, 2}
PUBLISHED = {  # F1 / accuracy / AP at 4 px, WASB paper table 2 (tennis), percent
    "TrackNetV2": (89.4, 81.4, 80.6),
    "ResTrackNetV2": (90.3, 82.8, 81.7),
    "MonoTrack": (92.1, 85.9, 87.3),
    "WASB (step 3)": (94.0, 89.0, 91.0),
    "WASB (step 1)": (95.6, 91.8, 94.2),
}


def labels(data: Path, key: str) -> dict[int, tuple[bool, tuple[float, float] | None]]:
    rows = {}
    with open(data / key / "Label.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(Path(row["file name"]).stem)
            visible = int(row["visibility"]) in VISIBLE
            point = (float(row["x-coordinate"]), float(row["y-coordinate"])) if row["x-coordinate"] else None
            rows[frame] = (visible and point is not None, point)
    return rows


def count(truth, track, frames, threshold):
    c = dict(tp=0, fp1=0, fp2=0, fn=0, tn=0)
    for frame, (visible, point) in truth.items():
        index = frame - frames[0]
        pred = track[index] if 0 <= index < len(track) else None
        if visible:
            if pred is None:
                c["fn"] += 1
            elif ((pred.xy[0] - point[0]) ** 2 + (pred.xy[1] - point[1]) ** 2) ** .5 < threshold:
                c["tp"] += 1
            else:
                c["fp1"] += 1
        else:
            c["fp2" if pred is not None else "tn"] += 1
    return c


def metrics(c):
    fp = c["fp1"] + c["fp2"]
    precision = c["tp"] / (c["tp"] + fp) if c["tp"] + fp else 0.
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    total = sum(c.values())
    return dict(precision=precision, recall=recall, f1=f1,
                accuracy=(c["tp"] + c["tn"]) / total if total else 0., **c)


def pooled(per_clip):
    total = dict(tp=0, fp1=0, fp2=0, fn=0, tn=0)
    for c in per_clip:
        for k in total:
            total[k] += c[k]
    return metrics(total)


def interval(per_clip, key, replicates=2000, seed=20261201):
    rng = random.Random(seed)
    values = sorted(pooled([rng.choice(per_clip) for _ in per_clip])[key] for _ in range(replicates))
    return values[int(.025 * replicates)], values[int(.975 * replicates) - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", type=Path, default=Path("/tmp/gpu-results/final/tracknet-peaks.json"))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "Dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "ball-wasb.json")
    args = parser.parse_args()

    peaks = PeakDataset.load(args.peaks)
    report = {"protocol": "WASB tennis: visible flags {1,2}, TP if distance < threshold px at 1280x720",
              "tracknet_sha256": peaks.tracknet_sha256, "published_percent_f1_acc_ap_4px": PUBLISHED, "results": {}}
    for name, games in (("games 8-10 (WASB test)", (8, 9, 10)), ("games 9-10 (our held-out)", (9, 10))):
        clips = {key: clip for key, clip in peaks.clips.items() if clip.game in games}
        truths = {key: labels(args.data, key.replace("/", "/")) for key in clips}
        block = {"clips": len(clips), "frames": sum(len(t) for t in truths.values())}
        for condition, decode in (("raw top-1 (>=0.5)", lambda clip: clip.raw()), ("cleaned trajectory", lambda clip: clip.clean())):
            tracks = {key: decode(clip) for key, clip in clips.items()}
            for threshold in (4., 5.):
                per_clip = [count(truths[key], tracks[key], clips[key].frames, threshold) for key in clips]
                row = pooled(per_clip)
                row["f1_ci95"] = interval(per_clip, "f1")
                block[f"{condition} @{threshold:g}px"] = row
        report["results"][name] = block

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for name, block in report["results"].items():
        print(f"\n{name}: {block['clips']} clips, {block['frames']} labelled frames")
        print(f"{'condition':32} {'P':>6} {'R':>6} {'F1':>6} {'F1 95% CI':>15} {'Acc':>6}  tp/fp1/fp2/fn/tn")
        for key, row in block.items():
            if isinstance(row, dict):
                print(f"{key:32} {row['precision']*100:6.1f} {row['recall']*100:6.1f} {row['f1']*100:6.1f} "
                      f"  [{row['f1_ci95'][0]*100:5.1f},{row['f1_ci95'][1]*100:5.1f}] {row['accuracy']*100:6.1f}  "
                      f"{row['tp']}/{row['fp1']}/{row['fp2']}/{row['fn']}/{row['tn']}")
    print("\nPublished at 4 px on games 8-10 (F1 / Acc / AP):")
    for method, values in PUBLISHED.items():
        print(f"  {method:16} {values[0]:5.1f} / {values[1]:5.1f} / {values[2]:5.1f}")


if __name__ == "__main__":
    main()
