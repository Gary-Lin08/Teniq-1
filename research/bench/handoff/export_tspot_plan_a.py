"""Rewrite release/benchmarks/tspot-e2espot-benchmark.json for the stride-25 five-model spotter.

"Plan A" was registered on 2026-12-03 21:12, before any of its experiments: keep the five models,
change inference only (window stride 25 and/or mirror averaging), choose the variant and its
post-processing rule on validation, and score the test split once -- for the selected variant only
-- if the variant passes a validation gate.  Stride 25 with soft NMS window 2 was selected and
passed.  This was the third scoring of the test split, so every paired interval is reported at 95%
and at 98.33% (Bonferroni for three scorings); the significance bar for the claim was fixed at
98.33% before the test split was scored.

This script copies numbers from the raw result files; it computes nothing except the
"significant" flags (interval excludes zero).  The stride-50 five-model result that the file held
before is kept under "superseded_five_model_stride50".

usage: python bench/handoff/export_tspot_plan_a.py --raw runs/tspot-plan-a --json release/benchmarks/tspot-e2espot-benchmark.json
"""
import argparse
import copy
import json
from pathlib import Path

REFERENCES = {"rerun_tdeed_big": "tdeed-big", "rerun_tdeed_small": "tdeed-small", "rerun_adaspot_big": "adaspot-big"}
VARIANTS = {
    "V0": "stride 50, no mirror (the five-model system as reported on 2026-12-03)",
    "V1": "stride 25, no mirror",
    "V2": "stride 50, mean of the original and the horizontally mirrored view",
    "V3": "stride 25, mean of the original and the horizontally mirrored view",
}
ORDER = ["raw", "nms1", "nms2", "snms1", "snms2", "snms3"]
LEVEL = 0.9833


def best_rule(rules):
    return sorted(rules, key=lambda r: (-rules[r]["mAP@1"], -rules[r]["mAP@2"], ORDER.index(r)))[0]


def paired(raw, name):
    report = json.loads((raw / name).read_text())
    assert report["clips"] == 1622 and len(report["runs"]) == 5, name
    assert all(run.endswith("eval-test-s25") for run in report["runs"]), name
    assert report["bootstrap"] == {"unit": "clip", "paired": True, "replicates": 10000, "seed": 20261203}, name
    out = {}
    for tolerance, row in report["tolerances"].items():
        low, high = row["difference_ci95"]
        extra = row["difference_ci_extra"]
        assert abs(extra["level"] - LEVEL) < 1e-9, name
        wide_low, wide_high = extra["interval"]
        row = {k: v for k, v in row.items() if k != "difference_ci_extra"}
        out[tolerance] = dict(row, difference_ci9833=[wide_low, wide_high],
                              significant_at_95=bool(low > 0 or high < 0),
                              significant_at_9833=bool(wide_low > 0 or wide_high < 0))
    return out, report["bootstrap"]


def sentence(rows):
    parts = []
    for tolerance in ("mAP@0", "mAP@1", "mAP@2", "mAP@4"):
        row = rows[tolerance]
        low, high = (100 * v for v in row["difference_ci9833"])
        low95, high95 = (100 * v for v in row["difference_ci95"])
        if low > 0:
            verdict = "ours higher"
        elif high < 0:
            verdict = "reference higher"
        elif low95 > 0 or high95 < 0:
            verdict = "significant at 95% only (the corrected interval includes zero)"
        else:
            verdict = "tied (interval includes zero)"
        parts.append(f"{tolerance}: {100 * row['difference']:+.2f}, 95% [{low95:+.2f}, {high95:+.2f}], "
                     f"98.33% [{low:+.2f}, {high:+.2f}], {verdict}")
    return "; ".join(parts) + "."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    raw, target = Path(args.raw), Path(args.json)
    doc = json.loads(target.read_text())
    if "superseded_five_model_stride50" in doc:
        raise SystemExit("already converted; refusing to overwrite the superseded block")

    sums = dict(reversed(line.split()) for line in (raw / "checkpoints.sha256").read_text().splitlines())
    for member in doc["system"]["members"]:                 # same five checkpoints as before
        assert sums[member["checkpoint"].removeprefix("runs/")] == member["sha256"], member["checkpoint"]

    validation = {name: json.loads((raw / f"val-{name}.json").read_text()) for name in VARIANTS}
    assert all(v["videos"] == 455 for v in validation.values())
    chosen = {name: best_rule(v["rules"]) for name, v in validation.items()}
    assert chosen["V0"] == doc["selection"]["selected_rule"] == "snms1"
    assert abs(validation["V0"]["rules"]["snms1"]["mAP@1"] - doc["selection"]["validation_mAP@1_of_selected"]) < 1e-12
    gate = {}
    for name in ("V1", "V2", "V3"):
        assert (raw / f"val-{name}.rule").read_text().strip() == chosen[name]
        report = json.loads((raw / f"val-paired-{name}-vs-V0.json").read_text())
        assert report["clips"] == 455 and report["bootstrap"]["replicates"] == 10000
        gate[name] = report["tolerances"]
    # highest validation mAP@1; ties go to the variant that changes less (V1, then V2, then V3)
    selected = sorted(("V1", "V2", "V3"), key=lambda n: -validation[n]["rules"][chosen[n]]["mAP@1"])[0]
    assert selected == "V1" and chosen[selected] == "snms2"
    baseline = validation["V0"]["rules"]["snms1"]["mAP@1"]
    selected_score = validation[selected]["rules"]["snms2"]["mAP@1"]
    share = gate[selected]["mAP@1"]["share_of_replicates_above_zero"]
    assert selected_score > baseline and share >= 0.80

    test = json.loads((raw / "test-s25-snms2.json").read_text())
    assert test["videos"] == 1622 and list(test["rules"]) == ["snms2"]

    superseded = {
        "note": "Result reported on 2026-12-03 until the stride-25 system replaced it on 2026-12-04 under the registered rule. "
                "Same five checkpoints; windows of 100 frames with stride 50, soft NMS window 1.",
        "date": doc["date"], "system": doc["system"], "selection": doc["selection"], "primary": doc["primary"],
        "secondary_original_protocol": doc["secondary_original_protocol"], "bootstrap": doc["bootstrap"],
        "limitations": doc["limitations"], "source": doc["source"], "paired_against_reruns": {},
    }
    for key in REFERENCES:
        block = doc[key]
        superseded["paired_against_reruns"][key] = {
            k: block[k] for k in ("paired_vs_ours", "paired_vs_ours_both_hard_nms1", "bootstrap", "conclusion") if k in block}
    superseded = copy.deepcopy(superseded)          # the blocks above are edited in place below

    primary, bootstrap = paired(raw, "test-paired-e2espot-10k.json")
    secondary, _ = paired(raw, "test-paired-e2espot-nms1-10k.json")
    doc["date"] = "2026-12-04"
    doc["system"]["post_processing"] = "soft NMS, window 2 (quadratic decay), score threshold 0.01"
    doc["system"]["input"] = "RGB, 224 px high clips, windows of 100 frames, stride 25"
    doc["system"]["test_scores"] = dict(test["rules"]["snms2"])
    doc["system"]["inference_cost"] = ("five models, each run on windows that overlap by three quarters: about ten times "
                                       "the computation of one model at stride 50")
    doc["selection"] = {
        "rule": "pre-registered 2026-12-03 21:12, before any of these experiments: keep the five checkpoints and change "
                "inference only. Four variants, all five-model probability averages. For each variant choose the "
                "post-processing rule on validation among {raw, nms1, nms2, snms1, snms2, snms3} by mAP@1, ties by mAP@2, then "
                "the simpler rule; choose the variant with the highest validation mAP@1, ties to the smaller change. Score "
                "the test split once, for the selected variant only, and only if (a) its validation mAP@1 exceeds V0's and "
                "(b) at least 80% of the replicates of a clip-level paired bootstrap on validation put it above V0.",
        "variants": VARIANTS,
        "validation_every_variant_every_rule": {name: v["rules"] for name, v in validation.items()},
        "validation_rule_per_variant": chosen,
        "validation_paired_vs_V0": gate,
        "selected_variant": selected,
        "selected_rule": chosen[selected],
        "validation_mAP@1_of_selected": selected_score,
        "validation_mAP@1_of_V0": baseline,
        "validation_share_of_replicates_above_V0": share,
        "gate_passed": True,
        "validation_clips": 455,
        "test_scored": "the test split was scored three times in total, each time for one configuration fixed in writing "
                       "beforehand: the two-model system (2026-12-02), the five-model system at stride 50 (2026-12-03) and "
                       "the five-model system at stride 25 (2026-12-04). Test probabilities were generated for the selected "
                       "variant only.",
    }
    doc["multiplicity"] = {
        "scorings_of_test_split": 3,
        "corrected_level": LEVEL,
        "correction": "Bonferroni: 1 - 0.05 / 3",
        "bar_for_the_claim": "set in the registration of 2026-12-03 21:12 and confirmed at 22:20, before validation "
                             "finished and before the test split was scored: the 98.33% paired interval at mAP@1 must "
                             "have its lower bound above zero against both AdaSpot (big) and T-DEED (big). The registration "
                             "did not name a protocol; the primary one is used, and the secondary one is reported beside it.",
    }
    doc["primary"]["ours_rule"] = "snms2"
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
    adaspot = doc["rerun_adaspot_big"]
    hard = adaspot["paired_vs_ours_both_hard_nms1"]["mAP@1"]
    assert adaspot["paired_vs_ours"]["mAP@1"]["significant_at_9833"] and doc["rerun_tdeed_big"]["paired_vs_ours"]["mAP@1"]["significant_at_9833"]
    assert adaspot["paired_vs_ours"]["mAP@0"]["difference_ci9833"][1] < 0
    assert hard["significant_at_95"] and not hard["significant_at_9833"]
    adaspot["conclusion"] += (
        " At one-, two- and four-frame tolerance the system is above AdaSpot with the corrected interval excluding zero; "
        "at exact-frame tolerance AdaSpot is significantly higher. Under the secondary protocol (hard NMS on both sides) "
        f"the mAP@1 difference is {100 * hard['difference']:+.2f}, significant at 95% "
        f"[{100 * hard['difference_ci95'][0]:+.2f}, {100 * hard['difference_ci95'][1]:+.2f}] but not at 98.33% "
        f"[{100 * hard['difference_ci9833'][0]:+.2f}, {100 * hard['difference_ci9833'][1]:+.2f}].")
    doc["claim"] = {
        "allowed": "On our copies of the E2E-Spot tennis test videos, at one-frame tolerance (mAP@1) the system is significantly "
                   "above re-runs of AdaSpot (big), T-DEED (big and small) and the official E2E-Spot model, with the "
                   "Bonferroni-corrected paired interval excluding zero in every case. It is the best of the compared models "
                   "at one-frame tolerance.",
        "not_allowed": "State of the art without the tolerance; any claim at exact-frame tolerance (AdaSpot is significantly "
                       "higher); comparison with published numbers; omitting that ours is a five-model ensemble at stride 25.",
    }
    doc["limitations"] = [
        "Not comparable with published numbers: the authors' model scores 97.0 mAP@1 on the authors' copies of the videos and 96.0 on ours.",
        "Our models were trained on our copies; every reference was trained on the authors' copies, so the comparison favours us by an unknown amount.",
        "Ours is an ensemble of five models (four 800MF, one 400MF) run at stride 25, about ten times the computation of one model at stride 50; each reference is a single model.",
        "At exact-frame tolerance (mAP@0) AdaSpot (big) is significantly higher, by 2.66 points; moving from stride 50 to stride 25 with soft NMS window 2 lowered our own mAP@0 from 70.66 to 68.87.",
        "Under the secondary protocol (hard NMS on both sides) the mAP@1 difference against AdaSpot is significant at 95% but its 98.33% interval includes zero.",
        "Against T-DEED (big) the system is tied at four-frame tolerance, and the corrected interval at two-frame tolerance only just excludes zero.",
        "The test split has been scored for three configurations (two-model, five-model at stride 50, five-model at stride 25); each was fixed in writing before scoring, intervals are reported with a Bonferroni correction for three scorings, and no further inference variant will be scored on it.",
        "Professional broadcast footage only. On 13 amateur videos the 800MF member produces no detection above 0.5 (amevents/predictions/registry.json).",
    ]
    doc["source"] = ["runs/tspot-plan-a/test-s25-snms2.json", "runs/tspot-plan-a/checkpoints.sha256"] + sorted(
        f"runs/tspot-plan-a/{p.name}" for p in list(raw.glob("val-V?.json")) + list(raw.glob("val-paired-*.json"))
        + list(raw.glob("test-paired-*-10k.json")))
    doc["superseded_five_model_stride50"] = superseded
    target.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print("written", target)
    for label, rows in (("e2espot", primary), ("tdeed-big", doc["rerun_tdeed_big"]["paired_vs_ours"]),
                        ("tdeed-small", doc["rerun_tdeed_small"]["paired_vs_ours"]),
                        ("adaspot-big", doc["rerun_adaspot_big"]["paired_vs_ours"])):
        print(label, sentence(rows))


if __name__ == "__main__":
    main()
