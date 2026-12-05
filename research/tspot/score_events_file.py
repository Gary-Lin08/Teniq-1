"""Score a saved high-recall event file (list of {video, events:[{frame,label,score}], fps}) under
every post-processing rule of tspot.postprocess, with the same mAP code used for our own model.

  python -m tspot.score_events_file --events FILE.json.gz --labels LABELS/val.json [--out FILE]
"""
import argparse
import gzip
import json
from pathlib import Path

from .metric import compute_mAPs
from .postprocess import RULES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--rules", nargs="+", default=list(RULES), choices=list(RULES))
    parser.add_argument("--out")
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text())
    opener = gzip.open if args.events.endswith(".gz") else open
    with opener(args.events, "rt") as handle:
        by_video = {p["video"]: p for p in json.load(handle)}
    missing = [item["video"] for item in labels if item["video"] not in by_video]
    if missing:
        raise SystemExit(f"no predictions for {len(missing)} clips, e.g. {missing[:3]}")
    predictions = [by_video[item["video"]] for item in labels]
    report = {"events": args.events, "labels": args.labels, "videos": len(labels), "units": "fraction", "rules": {}}
    for rule in args.rules:
        maps, tolerances = compute_mAPs(labels, RULES[rule](predictions))
        report["rules"][rule] = dict(zip([f"mAP@{t}" for t in tolerances], [float(m) for m in maps]))
        print(f"{rule:6} " + "  ".join(f"@{t} {m * 100:6.2f}" for t, m in zip(tolerances, maps)))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
