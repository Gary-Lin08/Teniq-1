"""Unified WASB report from exported peaks and CSVs; no images are read.

Run: python -m bench.ball_report --peaks RUN/peaks.json --out REPORT.json
See ballplus.metrics for the MIT reference evaluator citation and AP definition.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ballnet.tracking import HIGH, LOW, track  # noqa: E402
from ballplus.metrics import KEYS, intervals, pooled, score_clip  # noqa: E402


def labels(data: Path, key: str) -> dict:
    """CSV visibility {1,2}; include every labelled frame in source order."""
    truth = {}
    with (data / key / "Label.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            point = (float(row["x-coordinate"]), float(row["y-coordinate"])) if row["x-coordinate"] else None
            frame = int(Path(row["file name"]).stem)
            truth[frame] = (int(row["visibility"]) in {1, 2} and point is not None, point)
    return truth


def predictions(clip: dict, tracked: bool) -> dict:
    """Recover original selected candidate score; never interpolate confidence."""
    frames, rows = clip["frames"], clip["peaks"]
    if len(frames) != len(rows) or len(set(frames)) != len(frames):
        raise ValueError("frames must be unique and match candidate rows")
    if frames and frames != list(range(frames[0], frames[0] + len(frames))):
        raise ValueError("hysteresis protocol requires consecutive frames")
    selected = track(rows) if tracked else [None] * len(rows)
    result = {}
    for i, (frame, row) in enumerate(zip(frames, rows)):
        if tracked:
            pred = selected[i]
            if pred is None:
                continue
            # _select uses the first candidate in the event of distance ties.
            candidate = row[0] if row and row[0][2] >= HIGH else next(
                c for c in row if c[2] >= LOW and (c[0], c[1]) == pred.xy)
        else:
            if not row or row[0][2] < HIGH:
                continue
            candidate = row[0]
        result[frame] = tuple(candidate[:3])
    return result


def build_report(document: dict, data: Path, replicates=2000, seed=20261201) -> dict:
    """Score full CSV-defined test splits and clip-bootstrap all six metrics."""
    if document.get("label_size") != [1280, 720]:
        raise ValueError("expected source label_size [1280, 720]")
    selected = {k: c for k, c in document["clips"].items() if c["game"] in (8, 9, 10)}
    expected = {f"game{g}/{p.parent.name}" for g in (8, 9, 10)
                for p in (data / f"game{g}").glob("Clip*/Label.csv")}
    if set(selected) != expected or not expected:
        raise ValueError(f"test clip coverage mismatch: missing={expected-set(selected)}, extra={set(selected)-expected}")
    truths = {k: labels(data, k) for k in selected}
    report = {"protocol": "WASB tennis, visibility {1,2}, strict distance <4 source pixels",
              "reference": "third_party/wasb/repo/src/utils/evaluator.py (MIT); ballplus/WASB-LICENSE.md",
              "ap": "rank emitted predictions by own score; sum precision at TP / (TP+FN), excluding FP1 from denominator; NumPy default argsort ties",
              "rmse": "sqrt(mean squared distance) over TP+FP1, source pixels",
              "undefined": "nonfinite metric/interval values serialized as null; empty RMSE=-inf, AP denominator zero with detections=undefined",
              "bootstrap": {"unit": "clip", "replicates": replicates, "seed": seed,
                            "bounds": "sorted[floor(.025*B)], sorted[floor(.975*B)-1]", "pooled": True},
              "results": {}}
    stats = {mode: {k: score_clip(truths[k], predictions(c, mode == "hysteresis tracking"))
                    for k, c in selected.items()}
             for mode in ("top-1 >= 0.5", "hysteresis tracking")}
    for name, games in (("games 8-10", (8, 9, 10)), ("games 9-10", (9, 10))):
        keys = [k for k, c in selected.items() if c["game"] in games]
        block = {"clips": len(keys), "frames": sum(len(truths[k]) for k in keys), "conditions": {}}
        for mode, by_clip in stats.items():
            clips = [by_clip[k] for k in keys]
            block["conditions"][mode] = {**pooled(clips), "ci95": intervals(clips, replicates, seed)}
        report["results"][name] = block
    return report


def markdown(report: dict) -> str:
    """Compact tables: fractions as percentages, RMSE in source pixels."""
    lines = ["| Split / condition | Precision % [95% CI] | Recall % [95% CI] | F1 % [95% CI] | Accuracy % [95% CI] | RMSE px [95% CI] | AP % [95% CI] |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for split, block in report["results"].items():
        for mode, row in block["conditions"].items():
            cells = []
            for key in KEYS:
                scale = 1 if key == "rmse" else 100
                values = [row[key], *row["ci95"][key]]
                formatted = [f"{v*scale:.2f}" if v is not None and math.isfinite(v) else "undefined" for v in values]
                cells.append(f"{formatted[0]} [{formatted[1]}, {formatted[2]}]")
            lines.append(f"| {split} / {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def json_safe(value):
    """Write strict JSON, using null for undefined metrics."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Dataset")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    payload = args.peaks.read_bytes()
    report = build_report(json.loads(payload), args.data, args.replicates, args.seed)
    report.update(peaks=str(args.peaks), peaks_sha256=hashlib.sha256(payload).hexdigest())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(markdown(report))


if __name__ == "__main__":
    main()
