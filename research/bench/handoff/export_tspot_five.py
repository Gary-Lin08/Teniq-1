"""Rewrite release/benchmarks/tspot-e2espot-benchmark.json for the five-model spotter.

The five-model system was adopted under the rule registered on 2026-12-03 02:56 (before the three
new seeds were trained): average the per-frame probabilities of five models, choose the
post-processing rule on validation, and score the test split once only if validation mAP@1 exceeds
the two-model system's.  This script copies numbers from the raw result files; it computes nothing
except the "significant" flags (interval excludes zero).  The two-model result that the file held
before is kept under "superseded_two_model_system".

usage: python bench/handoff/export_tspot_five.py --raw runs/tspot-final-ens5 --json release/benchmarks/tspot-e2espot-benchmark.json
"""
import argparse
import copy
import json
from pathlib import Path

MEMBERS = [
    ("tspot-final-800", "RegNet-Y 800MF + Gate-Shift + BiGRU", 2022),
    ("tspot-final-400", "RegNet-Y 400MF + Gate-Shift + BiGRU", 2022),
    ("tspot-final-800-s1", "RegNet-Y 800MF + Gate-Shift + BiGRU", 1),
    ("tspot-final-800-s2", "RegNet-Y 800MF + Gate-Shift + BiGRU", 2),
    ("tspot-final-800-s3", "RegNet-Y 800MF + Gate-Shift + BiGRU", 3),
]
REFERENCES = {"rerun_tdeed_big": "tdeed-big", "rerun_tdeed_small": "tdeed-small", "rerun_adaspot_big": "adaspot-big"}


def paired(raw, name):
    report = json.loads((raw / name).read_text())
    assert report["clips"] == 1622 and len(report["runs"]) == 5, name
    out = {}
    for tolerance, row in report["tolerances"].items():
        low, high = row["difference_ci95"]
        out[tolerance] = dict(row, significant_at_95=bool(low > 0 or high < 0))
    return out, report["bootstrap"]


def sentence(rows):
    parts = []
    for tolerance in ("mAP@0", "mAP@1", "mAP@2", "mAP@4"):
        row = rows[tolerance]
        low, high = (100 * v for v in row["difference_ci95"])
        verdict = "ours higher" if low > 0 else "reference higher" if high < 0 else "tied (interval includes zero)"
        parts.append(f"{tolerance}: {100 * row['difference']:+.2f}, interval [{low:+.2f}, {high:+.2f}], {verdict}")
    return "; ".join(parts) + "."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    raw, target = Path(args.raw), Path(args.json)
    doc = json.loads(target.read_text())
    if "superseded_two_model_system" in doc:
        raise SystemExit("already converted; refusing to overwrite the superseded block")

    sums = dict(reversed(line.split()) for line in (raw / "checkpoints.sha256").read_text().splitlines())
    validation = json.loads((raw / "val-5models.json").read_text())
    test = json.loads((raw / "test-5models-snms1.json").read_text())
    assert test["videos"] == 1622 and validation["videos"] == 455
    best_rule = max(validation["rules"], key=lambda r: (validation["rules"][r]["mAP@1"], validation["rules"][r]["mAP@2"]))
    assert best_rule == "snms1", best_rule

    superseded = {
        "note": "Result reported from 2026-12-02 until the five-model system replaced it on 2026-12-03 under the registered rule.",
        "date": doc["date"], "system": doc["system"], "selection": doc["selection"], "primary": doc["primary"],
        "secondary_original_protocol": doc["secondary_original_protocol"], "bootstrap": doc["bootstrap"],
        "source": doc["source"], "paired_against_reruns": {},
    }
    for key in REFERENCES:
        block = doc[key]
        superseded["paired_against_reruns"][key] = {
            k: block[k] for k in ("paired_vs_ours", "paired_vs_ours_both_hard_nms1", "bootstrap", "conclusion") if k in block}
    superseded = copy.deepcopy(superseded)          # the blocks above are edited in place below

    primary, bootstrap = paired(raw, "test-paired-e2espot-10k.json")
    secondary, _ = paired(raw, "test-paired-e2espot-nms1-10k.json")
    doc["date"] = "2026-12-03"
    doc["system"]["members"] = [
        {"backbone": backbone, "seed": seed, "checkpoint": f"runs/{name}/best.pt", "sha256": sums[f"{name}/best.pt"]}
        for name, backbone, seed in MEMBERS]
    doc["system"]["test_scores"] = {k: v for k, v in test["rules"]["snms1"].items()}
    doc["selection"] = {
        "rule": "pre-registered 2026-12-03 02:56, before the three new seeds were trained: average the per-frame "
                "probabilities of five models (800MF with seeds 2022, 1, 2, 3 and 400MF with seed 2022); choose the "
                "post-processing rule on validation among {raw, nms1, nms2, snms1, snms2, snms3} by mAP@1, ties by mAP@2; "
                "score the test split once, and only if validation mAP@1 exceeds the two-model system's 0.98838795",
        "validation_every_rule": validation["rules"],
        "selected_rule": best_rule,
        "validation_mAP@1_of_selected": validation["rules"][best_rule]["mAP@1"],
        "validation_mAP@1_of_superseded_two_model_system": superseded["selection"]["validation_mAP@1_of_selected"],
        "validation_clips": validation["videos"],
        "test_scored": "the test split was scored twice in total, both times for one pre-registered configuration: "
                       "the two-model system on 2026-12-02 and the five-model system on 2026-12-03",
    }
    doc["primary"]["results"] = primary
    doc["secondary_original_protocol"]["results"] = secondary
    doc["bootstrap"] = bootstrap
    for key, name in REFERENCES.items():
        block = doc[key]
        block["paired_vs_ours"], block["bootstrap"] = paired(raw, f"test-paired-{name}-10k.json")
        block["paired_vs_ours_both_hard_nms1"], _ = paired(raw, f"test-paired-{name}-nms1-10k.json")
        block["conclusion"] = sentence(block["paired_vs_ours"])
    doc["rerun_tdeed_big"]["conclusion"] += (
        " mAP@0 is far higher for us, but exact-frame scores of a model trained on other copies of the videos are "
        "confounded by residual frame misalignment, so no claim is made from it.")
    doc["rerun_adaspot_big"]["conclusion"] += (
        " The lower bound at mAP@1 is not above zero, so the system is on par with AdaSpot, not ahead of it; "
        "AdaSpot remains higher at exact-frame tolerance despite being trained on other copies of the videos.")
    doc["limitations"] = [
        "Not comparable with published numbers: the authors' model scores 97.0 mAP@1 on the authors' copies of the videos and 96.0 on ours.",
        "Our models were trained on our copies; every reference was trained on the authors' copies, so the comparison favours us by an unknown amount.",
        "Ours is an ensemble of five models (four 800MF, one 400MF); each reference is a single model.",
        "Not state of the art: at mAP@1 the paired interval against AdaSpot (big) includes zero, and AdaSpot is significantly higher at exact-frame tolerance. "
        "At mAP@1 the system is significantly above T-DEED (big and small) and the official E2E-Spot model; at two- and four-frame tolerance it is tied with T-DEED.",
        "The test split has now been scored for two configurations (two-model, then five-model); both were fixed in writing before scoring, and no further variant will be scored on it.",
        "Professional broadcast footage only. On 13 amateur videos the 800MF member produces no detection above 0.5 (amevents/predictions/registry.json).",
    ]
    doc["source"] = ["runs/tspot-final-ens5/test-5models-snms1.json", "runs/tspot-final-ens5/val-5models.json",
                     "runs/tspot-final-ens5/checkpoints.sha256"] + sorted(
        f"runs/tspot-final-ens5/{p.name}" for p in raw.glob("test-paired-*-10k.json"))
    doc["superseded_two_model_system"] = superseded
    target.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print("written", target)
    for label, rows in (("e2espot", primary), ("tdeed-big", doc["rerun_tdeed_big"]["paired_vs_ours"]),
                        ("tdeed-small", doc["rerun_tdeed_small"]["paired_vs_ours"]),
                        ("adaspot-big", doc["rerun_adaspot_big"]["paired_vs_ours"])):
        print(label, sentence(rows))


if __name__ == "__main__":
    main()
