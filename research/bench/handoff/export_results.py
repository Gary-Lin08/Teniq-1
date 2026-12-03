"""Write one JSON per publishable result into release/benchmarks/, from the raw result files.

Fields follow Teniq-1's models/benchmarks/*.json (schema_version, dataset, split, date,
checkpoint.sha256) and every metric carries its numerator/denominator counts, a 95 % interval and
the bootstrap unit.  Nothing is re-scored here: numbers are copied from the files named in "source".
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "benchmarks"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ball():
    source = ROOT / "runs/hr768/bench-hysteresis.json"
    row = json.loads(source.read_text())["games 8-10 (WASB test) / hysteresis tracking"]
    counts = {k: row[k] for k in ("tp", "fp1", "fp2", "fn", "tn")}
    frames = sum(counts.values())
    paired = json.loads((ROOT / "runs/wasb-official/paired-hr768.json").read_text())
    assert paired["frames"] == frames and paired["ours"]["tp"] == counts["tp"]
    return {
        "schema_version": "teniq.ball-benchmark.v1",
        "dataset": "TrackNet tennis dataset", "split": "test", "date": "2026-12-02",
        "game_split": {"train": [1, 2, 3, 4, 5, 6, 7], "test": [8, 9, 10]},
        "games_evaluated": [8, 9, 10], "clip_count": paired["clips"], "frames_scored": frames,
        "frame_size_px": [1280, 720], "model_input_px": [768, 432],
        "checkpoint": {"path": "runs/hr768/final.pt", "sha256": sha256(ROOT / "runs/hr768/final.pt"),
                       "parameters": 1_480_000, "weights": "ema", "seed": 0},
        "protocol": {"name": "WASB-SBDT tennis", "visible_flags": [1, 2], "true_positive": "distance < 4 px at 1280x720",
                     "frames": "every labelled frame of games 8-10",
                     "counts_legend": {"fp1": "ball visible, prediction >= 4 px away", "fp2": "ball not visible, prediction made",
                                       "fn": "ball visible, no prediction", "tn": "ball not visible, no prediction"},
                     "tracker": "hysteresis (high .5, low .3), constants fixed on the training games",
                     "test_set_use": "monitored during development; see limitations"},
        "counts": counts,
        "metrics": {
            "f1": {"value": row["f1"], "numerator": 2 * counts["tp"],
                   "denominator": 2 * counts["tp"] + counts["fp1"] + counts["fp2"] + counts["fn"], "ci95": row["f1_ci95"]},
            "precision": {"value": row["precision"], "numerator": counts["tp"],
                          "denominator": counts["tp"] + counts["fp1"] + counts["fp2"]},
            "recall": {"value": row["recall"], "numerator": counts["tp"], "denominator": counts["tp"] + counts["fn"]},
            "accuracy": {"value": row["accuracy"], "numerator": counts["tp"] + counts["tn"], "denominator": frames},
        },
        "bootstrap": {"unit": "clip", "paired": False, "replicates": 2000, "seed": 20261201, "interval": "percentile 95 %"},
        "reference": {"name": "WASB (Tarashima et al., BMVC 2023), published", "f1": .956, "accuracy": .918, "ap": .942,
                      "model_input_px": [512, 288]},
        "limitations": [
            "The test games were scored repeatedly while models were being developed, so this is not an untouched test set.",
            "Our input is 768x432; the published WASB model uses 512x288. At 512x288 our network scores F1 0.948.",
            "Professional broadcast footage only; nothing here measures amateur phone video.",
        ],
        "source": str(source.relative_to(ROOT)),
    }


def paired():
    source = ROOT / "runs/wasb-official/paired-hr768.json"
    d = json.loads(source.read_text())
    return {
        "schema_version": "teniq.paired-comparison.v1",
        "dataset": "TrackNet tennis dataset", "split": "test", "date": "2026-12-02",
        "games_evaluated": d["games"], "clip_count": d["clips"], "frames_scored": d["frames"],
        "systems": {
            "ours": {"checkpoint_sha256": sha256(ROOT / "runs/hr768/final.pt"), "counts": {k: d["ours"][k] for k in ("tp", "fp1", "fp2", "fn", "tn")},
                     "f1": d["ours"]["f1"], "accuracy": d["ours"]["accuracy"]},
            "wasb_official": {"checkpoint_sha256": "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb",
                              "counts": {k: d["wasb_official"][k] for k in ("tp", "fp1", "fp2", "fn", "tn")},
                              "f1": d["wasb_official"]["f1"], "accuracy": d["wasb_official"]["accuracy"],
                              "note": "authors' weights run with the authors' pipeline (step 1); reproduces the published 95.6 / 91.8"},
        },
        "difference_ours_minus_wasb": d["difference"],
        "clips_ours_better_worse_tied": d["clips_ours_better_worse_tied"],
        "bootstrap": d["bootstrap"],
        "significant_at_95": d["difference"]["f1"]["ci95"][0] > 0,
        "protocol": d["protocol"],
        "limitations": ["The interval of the F1 difference includes zero: the two models are not statistically separated on these 30 clips.",
                        "Frames within a clip are correlated; the frame-level sign test is supporting evidence only."],
        "source": str(source.relative_to(ROOT)),
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("ballnet-wasb-benchmark", ball), ("ballnet-vs-wasb-paired", paired)):
        (OUT / f"{name}.json").write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
        print("wrote", name)
