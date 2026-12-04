"""Paired comparison of our spotter with a reference model's saved events on the same clips.

Both systems are post-processed by the same rule and scored by the same mAP code; the difference is
bootstrapped over clips with the SAME resampled clips for both, so clip difficulty cancels.

  python -m tspot.paired --runs OURS_EVAL_DIR [...] --reference REF.recall.json.gz \
      --labels LABELS/test.json --classes LABELS/class.txt --rule snms2 --reference-rule snms2 --out FILE
"""
import argparse
import gzip
import json
import random
from multiprocessing import Pool
from pathlib import Path

from .metric import compute_mAPs, score_events
from .postprocess import RULES, load_scores

_STATE = {}


def _replicate(seed):
    labels, ours, reference = _STATE["labels"], _STATE["ours"], _STATE["reference"]
    rng = random.Random(seed)
    picks = [rng.randrange(len(labels)) for _ in labels]
    truth, a, b = [], [], []
    for k, i in enumerate(picks):
        name = f"{labels[i]['video']}#{k}"       # a clip drawn twice must stay two separate clips
        truth.append({**labels[i], "video": name})
        a.append({**ours[i], "video": name})
        b.append({**reference[i], "video": name})
    ma, _ = compute_mAPs(truth, a)
    mb, _ = compute_mAPs(truth, b)
    return [float(x) for x in ma], [float(x) for x in mb]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--reference", required=True, help="events of the reference model (json or json.gz, list of {video, events, fps})")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--rule", required=True, choices=list(RULES))
    parser.add_argument("--reference-rule", required=True, choices=list(RULES))
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--extra-level", type=float, help="also report the interval at this confidence level, e.g. 0.9833")
    parser.add_argument("--out")
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text())
    classes = [line.strip() for line in Path(args.classes).read_text().splitlines() if line.strip()]
    scored, _ = load_scores(args.runs, labels)
    ours = RULES[args.rule]([score_events(item["video"], scores, classes, item["fps"]) for item, scores in scored])
    opener = gzip.open if args.reference.endswith(".gz") else open
    with opener(args.reference, "rt") as handle:
        by_video = {p["video"]: p for p in json.load(handle)}
    missing = [item["video"] for item in labels if item["video"] not in by_video]
    if missing:
        raise SystemExit(f"reference has no predictions for {len(missing)} clips, e.g. {missing[:3]}")
    reference = RULES[args.reference_rule]([by_video[item["video"]] for item in labels])
    ours = {p["video"]: p for p in ours}
    reference = {p["video"]: p for p in reference}
    ours, reference = [ours[item["video"]] for item in labels], [reference[item["video"]] for item in labels]
    pa, tolerances = compute_mAPs(labels, ours)
    pb, _ = compute_mAPs(labels, reference)
    _STATE.update(labels=labels, ours=ours, reference=reference)
    rng = random.Random(args.seed)
    seeds = [rng.randrange(2 ** 31) for _ in range(args.replicates)]
    with Pool(args.workers) as pool:
        draws = pool.map(_replicate, seeds, chunksize=4)
    report = {"labels": args.labels, "clips": len(labels), "runs": args.runs, "reference": args.reference,
              "rule": args.rule, "reference_rule": args.reference_rule, "units": "fraction",
              "bootstrap": {"unit": "clip", "paired": True, "replicates": args.replicates, "seed": args.seed}, "tolerances": {}}

    def interval(values, level=.95):
        values = sorted(values)
        low, high = (1 - level) / 2, (1 + level) / 2
        return [values[int(low * len(values))], values[max(0, int(round(high * len(values))) - 1)]]

    for j, t in enumerate(tolerances):
        a, b = [d[0][j] for d in draws], [d[1][j] for d in draws]
        diff = [x - y for x, y in zip(a, b)]
        report["tolerances"][f"mAP@{t}"] = {
            "ours": float(pa[j]), "ours_ci95": interval(a), "reference": float(pb[j]), "reference_ci95": interval(b),
            "difference": float(pa[j] - pb[j]), "difference_ci95": interval(diff),
            "share_of_replicates_above_zero": sum(v > 0 for v in diff) / len(diff)}
        row = report["tolerances"][f"mAP@{t}"]
        if args.extra_level:
            row["difference_ci_extra"] = {"level": args.extra_level, "interval": interval(diff, args.extra_level)}
        print(f"@{t}  ours {row['ours'] * 100:6.2f}  ref {row['reference'] * 100:6.2f}  d {row['difference'] * 100:+.2f} "
              f"[{row['difference_ci95'][0] * 100:+.2f}, {row['difference_ci95'][1] * 100:+.2f}]  P(d>0) {row['share_of_replicates_above_zero']:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
