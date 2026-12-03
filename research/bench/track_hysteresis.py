"""Hysteresis tracking on exported ball candidates, scored under the WASB tennis protocol.

Strong detections (score >= HIGH) are anchors.  A weak candidate (LOW <= score < HIGH) is
accepted only where the anchors around it predict the ball: within GATE of the position
interpolated (or extrapolated at constant velocity) from anchors at most REACH frames away.
All constants below were fixed before the first run on the test games and are not tuned on them.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from ball_wasb import PUBLISHED, count, interval, labels, pooled  # noqa: E402

sys.path.insert(0, str(ROOT))
from ballnet.tracking import HIGH, LOW, REACH, GATE_BASE, GATE_PER_SPEED, expected, track  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "Dataset")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    document = json.loads(args.peaks.read_text())
    report = {}
    for name, games in (("games 8-10 (WASB test)", (8, 9, 10)), ("games 9-10", (9, 10)), ("games 1-7 (train)", tuple(range(1, 8)))):
        clips = {k: c for k, c in document["clips"].items() if c["game"] in games}
        truths = {k: labels(args.data, k) for k in clips}
        print(f"\n{name}: {len(clips)} clips")
        for label, decode in (("top-1 >= 0.5", lambda rows: [SimpleNamespace(xy=(r[0][0], r[0][1])) if r and r[0][2] >= HIGH else None for r in rows]),
                              ("hysteresis tracking", track)):
            per_clip = [count(truths[k], decode(c["peaks"]), c["frames"], 4.) for k, c in clips.items()]
            row = pooled(per_clip)
            row["f1_ci95"] = interval(per_clip, "f1")
            report[f"{name} / {label}"] = row
            print(f"  {label:22} P {row['precision']*100:5.1f}  R {row['recall']*100:5.1f}  F1 {row['f1']*100:5.1f} "
                  f"[{row['f1_ci95'][0]*100:.1f}, {row['f1_ci95'][1]*100:.1f}]  Acc {row['accuracy']*100:5.1f}  "
                  f"tp/fp1/fp2/fn/tn {row['tp']}/{row['fp1']}/{row['fp2']}/{row['fn']}/{row['tn']}")
    print("\nPublished at 4 px on games 8-10 (F1 / Acc / AP):")
    for method, values in PUBLISHED.items():
        print(f"  {method:16} {values[0]:5.1f} / {values[1]:5.1f} / {values[2]:5.1f}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
