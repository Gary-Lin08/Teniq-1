"""Score the frozen ball predictions against the reviewed labels (docs/amateur-ball-protocol.md).

Run once, after every frame has an answer.  Same counting rules as the WASB tennis protocol, with
the 4-pixel threshold scaled to the frame: 4 * max(width, height) / 1280 source pixels.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("tp", "fp1", "fp2", "fn", "tn")


def count_frame(truth, pred, threshold):
    """truth: ('visible', xy) | ('absent', None); pred: xy | None."""
    kind, xy = truth
    if kind == "visible":
        if pred is None:
            return "fn"
        return "tp" if ((pred[0] - xy[0]) ** 2 + (pred[1] - xy[1]) ** 2) ** .5 < threshold else "fp1"
    return "tn" if pred is None else "fp2"


def metrics(c):
    predicted, visible, total = c["tp"] + c["fp1"] + c["fp2"], c["tp"] + c["fn"], sum(c[k] for k in KEYS)
    f1_den = 2 * c["tp"] + c["fp1"] + c["fp2"] + c["fn"]
    return {"precision": {"numerator": c["tp"], "denominator": predicted, "value": c["tp"] / predicted if predicted else None},
            "recall": {"numerator": c["tp"], "denominator": visible, "value": c["tp"] / visible if visible else None},
            "f1": {"numerator": 2 * c["tp"], "denominator": f1_den, "value": 2 * c["tp"] / f1_den if f1_den else None},
            "accuracy": {"numerator": c["tp"] + c["tn"], "denominator": total, "value": (c["tp"] + c["tn"]) / total if total else None}}


def pooled(per_video):
    return {k: sum(c[k] for c in per_video) for k in KEYS}


def report(per_video, replicates, seed):
    """per_video: {video: counts}.  Bootstrap resamples whole videos."""
    videos = sorted(per_video)
    out = {"counts": pooled(per_video.values())}
    out["metrics"] = metrics(out["counts"])
    rng = random.Random(seed)
    draws = {k: [] for k in ("f1", "accuracy")}
    for _ in range(replicates):
        m = metrics(pooled([per_video[rng.choice(videos)] for _ in videos]))
        for k in draws:
            if m[k]["value"] is not None:
                draws[k].append(m[k]["value"])
    for k, values in draws.items():
        values.sort()
        out["metrics"][k]["ci95"] = [values[int(.025 * len(values))], values[int(.975 * len(values)) - 1]] if values else None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path, help="amateur-ball-labels.json exported by review.html")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ballreview/set/manifest.json")
    parser.add_argument("--out", type=Path, default=ROOT / "release/benchmarks/amateur-ball-benchmark.json")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--allow-partial", action="store_true", help="for testing the script only; never for a reported score")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    export = json.loads(args.labels.read_text())
    if export["seed"] != manifest["seed"]:
        raise SystemExit("labels belong to a different frame set")
    labels = export["labels"]
    missing = [it["id"] for it in manifest["items"] if it["id"] not in labels]
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} frames have no answer yet; the protocol scores the complete set once")
    zero = dict.fromkeys(KEYS, 0)
    groups = {name: {} for name in ("all", "prelabel", "blind")}
    answers, unsure = dict.fromkeys(("agree", "moved", "absent", "unsure"), 0), 0
    for it in manifest["items"]:
        label = labels.get(it["id"])
        if label is None:
            continue
        answers[label["answer"]] += 1
        if label["answer"] == "unsure":
            unsure += 1
            continue
        truth = ("visible", label["xy"]) if label["xy"] is not None else ("absent", None)
        outcome = count_frame(truth, it["pred"], 4. * max(it["size"]) / 1280)
        for name in ("all", it["mode"]):
            groups[name].setdefault(it["video"], dict(zero))[outcome] += 1
    result = {
        "schema_version": "teniq.ball-benchmark.v1", "dataset": "Teniq amateur ball review set v1", "split": "test",
        "date": export["exported"][:10], "protocol_document": "docs/amateur-ball-protocol.md",
        "protocol_sha256": hashlib.sha256((ROOT / "docs/amateur-ball-protocol.md").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "checkpoint": {"sha256": sorted({v["checkpoint_sha256"] for v in manifest["videos"].values()})},
        "video_count": len(manifest["videos"]), "frames_sampled": len(manifest["items"]), "frames_answered": len(labels),
        "frames_excluded_unsure": unsure, "answers": answers, "complete": not missing,
        "threshold": "4 * max(width, height) / 1280 source pixels",
        "bootstrap": {"unit": "video", "paired": False, "replicates": args.replicates, "seed": args.seed},
        "results": {name: dict(report(per_video, args.replicates, args.seed), per_video=per_video) for name, per_video in groups.items() if per_video},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name, block in result["results"].items():
        m = block["metrics"]
        show = lambda k: "n/a" if m[k]["value"] is None else f"{m[k]['value'] * 100:.1f}"
        print(f"{name:9} frames {sum(block['counts'].values()):5}  F1 {show('f1')} {m['f1'].get('ci95')}  P {show('precision')}  R {show('recall')}  Acc {show('accuracy')}")
    print(f"unsure (excluded) {unsure}; answers {answers}")


if __name__ == "__main__":
    main()
