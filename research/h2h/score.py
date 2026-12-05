"""Frozen-video head-to-head protocol scorer. See h2h/README.md for denominators."""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
try:
    from .common import SCHEMA, SPECIAL, check_pair, dump, load, match, tags
except ImportError:
    from common import SCHEMA, SPECIAL, check_pair, dump, load, match, tags


def wilson(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    z = 1.959963984540054
    p, d = k / n, 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0., center-half), min(1., center+half)]


def proportion(k: int, n: int) -> dict:
    return {"correct": k, "n": n, "value": k/n if n else None, "ci95": wilson(k, n)}


def boot(vectors: list, statistic, draws: int, seed: int) -> list[float] | None:
    """Cluster bootstrap, resampling entire rally contribution vectors."""
    if len(vectors) < 2:
        return None
    rng = np.random.default_rng(seed)
    array = np.asarray(vectors, dtype=float)
    values = []
    # Bounded batches avoid allocating draws * rallies * metrics arrays.
    for start in range(0, draws, 100):
        idx = rng.integers(0, len(array), size=(min(100, draws-start), len(array)))
        totals = array[idx].sum(axis=1)
        values.extend(statistic(totals).tolist())
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def f1stat(x):
    d = 2*x[:, 0] + x[:, 1] + x[:, 2]
    return np.divide(2*x[:, 0], d, out=np.zeros_like(d), where=d != 0)


def detect(pred: list[dict], truth: list[dict], pairs, select, draws, seed) -> dict:
    """Assign matches once. Unmatched FP strata use predicted metadata."""
    paired_p, paired_t = dict(pairs), {ti: pi for pi, ti in pairs}
    result = {}
    for label in SCHEMA["labels"]:
        groups = defaultdict(lambda: [0, 0, 0])
        counts = [0, 0, 0]
        missing_rally = False
        def add(e, column):
            nonlocal missing_rally
            counts[column] += 1
            rally = e.get("rally_id")
            if rally in (None, ""):
                missing_rally = True
            groups[str(rally)][column] += 1
        for ti, t in enumerate(truth):
            if not select(t):
                continue
            p = pred[paired_t[ti]] if ti in paired_t else None
            if t["label"] == label:
                add(t, 0 if p and p["label"] == label else 2)
            if p and p["label"] == label and t["label"] != label:
                add(t, 1)
        for pi, p in enumerate(pred):
            if pi not in paired_p and p["label"] == label and select(p):
                # Locate the enclosing/nearest truth rally; prediction rally labels
                # cannot control uncertainty when truth provides rally identities.
                e = dict(p)
                if truth:
                    nearest = min(truth, key=lambda t: abs(t["frame"] - p["frame"]))
                    e["rally_id"] = nearest.get("rally_id")
                add(e, 1)
        tp, fp, fn = counts
        result[label] = {"tp": tp, "fp": fp, "fn": fn,
                         "precision": proportion(tp, tp+fp), "recall": proportion(tp, tp+fn),
                         "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                         "f1_ci95": None if missing_rally else boot(list(groups.values()), f1stat, draws, seed),
                         "rallies": len(groups), "missing_rally_ids": missing_rally}
    return result


def call_indices(truth, band, select):
    bands = {"0-10 cm"} if band == "10" else {"0-10 cm", "10-30 cm"}
    return [i for i, t in enumerate(truth) if t["label"] == "B" and t.get("call") in ("in", "out")
            and t.get("distance_band") in bands and select(t)]


def calls(pred, truth, pairs, indices, draws, seed):
    aligned = {ti: pred[pi] for pi, ti in pairs if pred[pi]["label"] == truth[ti]["label"] == "B"}
    correct, false_out, false_in, missing = 0, 0, 0, 0
    rows = defaultdict(lambda: [0, 0])
    for ti in indices:
        t, p = truth[ti], aligned.get(ti, {})
        c = p.get("call")
        correct += c == t["call"]
        fo, fi = c == "out" and t["call"] == "in", c == "in" and t["call"] == "out"
        false_out += fo
        false_in += fi
        missing += c not in ("in", "out")
        rows[str(t.get("rally_id"))][0] += fo
        rows[str(t.get("rally_id"))][1] += fi
    ci_ok = all(truth[i].get("rally_id") not in (None, "") for i in indices)
    return {"accuracy": proportion(correct, len(indices)), "false_out": int(false_out), "false_in": int(false_in),
            "false_out_rate": proportion(int(false_out), len(indices)),
            "false_in_rate": proportion(int(false_in), len(indices)),
            "false_out_ci95": boot(list(rows.values()), lambda x: x[:, 0], draws, seed) if ci_ok else None,
            "false_in_ci95": boot(list(rows.values()), lambda x: x[:, 1], draws, seed) if ci_ok else None,
            "missing_or_abstained": int(missing)}


def paired(pred_a, pred_b, truth, pa, pb, indices):
    aa = {ti: pred_a[pi] for pi, ti in pa if pred_a[pi]["label"] == "B"}
    bb = {ti: pred_b[pi] for pi, ti in pb if pred_b[pi]["label"] == "B"}
    a_only = b_only = both = neither = 0
    for ti in indices:
        ca = aa.get(ti, {}).get("call") == truth[ti]["call"]
        cb = bb.get(ti, {}).get("call") == truth[ti]["call"]
        a_only += ca and not cb
        b_only += cb and not ca
        both += ca and cb
        neither += not ca and not cb
    discord = a_only + b_only
    p = float(binomtest(int(a_only), int(discord), .5).pvalue) if discord else 1.
    return {"n": len(indices), "a_only_correct": int(a_only), "b_only_correct": int(b_only),
            "both_correct": int(both), "neither_correct": int(neither), "mcnemar_exact_p": p,
            "claim_allowed": len(indices) >= 100,
            "interpretation": "Per-ball McNemar; correlated balls within rallies may invalidate independence."}


def speed(pred, truth, pairs, draws, seed):
    grouped = defaultdict(lambda: [0., 0.])
    missing_rally, errors, eligible = False, [], 0
    for t in truth:
        eligible += t["label"] == "H" and t.get("speed_kmh") is not None and not tags(t) & SPECIAL
    for pi, ti in pairs:
        p, t = pred[pi], truth[ti]
        if t["label"] == p["label"] == "H" and not tags(t) & SPECIAL and t.get("speed_kmh") is not None and p.get("speed_kmh") is not None:
            err = abs(t["speed_kmh"] - p["speed_kmh"])
            errors.append(err)
            rally = t.get("rally_id")
            missing_rally |= rally in (None, "")
            grouped[str(rally)][0] += err
            grouped[str(rally)][1] += 1
    return {"n": len(errors), "eligible": eligible, "missing": eligible-len(errors),
            "mae_kmh": float(np.mean(errors)) if errors else None,
            "ci95": None if missing_rally else boot(list(grouped.values()), lambda x: x[:, 0]/x[:, 1], draws, seed)}


def evaluate(truth_doc: dict, a_doc: dict, b_doc: dict, draws: int = 2000, seed: int = 1729) -> dict:
    if not 100 <= draws <= 10000:
        raise ValueError("bootstrap draws must be between 100 and 10000")
    check_pair(truth_doc, a_doc)
    check_pair(truth_doc, b_doc)
    truth, a, b = truth_doc["events"], a_doc["events"], b_doc["events"]
    pa, pb = match(a, truth, truth_doc["fps"]), match(b, truth, truth_doc["fps"])
    selectors = {"main": lambda e: not tags(e) & SPECIAL, "all": lambda e: True}
    selectors.update({f"tag:{tag}": lambda e, tag=tag: tag in tags(e) for tag in sorted(SPECIAL)})
    selectors.update({f"stroke:{s}": lambda e, s=s: e.get("stroke") == s for s in SCHEMA["strokes"]})
    selectors["stroke:unknown"] = lambda e: not e.get("stroke")
    out = {"protocol": "joint greedy; round(0.15*fps) frame tolerance; exclusion after matching",
           "fps": truth_doc["fps"], "bootstrap_draws": draws, "seed": seed,
           "call_policy": "All judged truth bounces in each band; missing/abstained predictions are incorrect. Unknown truth excluded.",
           "truth_coverage": {
               "events": len(truth),
               "bounces": sum(t["label"] == "B" for t in truth),
               "unjudgeable_bounces": sum(t["label"] == "B" and t.get("call") == "cannot tell" for t in truth),
               "unreviewed_bounces": sum(t["label"] == "B" and t.get("call") not in SCHEMA["calls"] for t in truth),
               "judged_bounces_missing_distance": sum(t["label"] == "B" and t.get("call") in ("in", "out") and not t.get("distance_band") for t in truth),
           },
           "warnings": [], "systems": {}, "paired": {}}
    if any(t["label"] == "B" and t.get("call") in ("in", "out") and t.get("call_source") != "line_camera" for t in truth):
        out["warnings"].append("Some judged truth calls lack call_source=line_camera; provenance must be verified.")
    if any(t.get("rally_id") in (None, "") for t in truth):
        out["warnings"].append("Missing rally IDs: affected F1/speed/count intervals are unavailable; no invented rallies.")
    for name, pred, pairs in (("A", a, pa), ("B", b, pb)):
        out["systems"][name] = {"detection": {k: detect(pred, truth, pairs, select, draws, seed) for k, select in selectors.items()},
                                "calls": {k: {band: calls(pred, truth, pairs, call_indices(truth, band, select), draws, seed)
                                              for band in ("10", "30")} for k, select in selectors.items() if not k.startswith("stroke:")},
                                "speed": speed(pred, truth, pairs, draws, seed)}
    for band in ("10", "30"):
        out["paired"][band] = paired(a, b, truth, pa, pb, call_indices(truth, band, selectors["main"]))
    return out


def fmt(value, ci=None):
    if value is None:
        return "NA"
    return f"{value:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else " [CI unavailable]")


def markdown(result: dict) -> str:
    lines = ["# Head-to-head results", "", "Synthetic inputs produce synthetic results; this scorer makes no commercial-performance claim.",
             "", "95% intervals: Wilson for proportions; rally bootstrap for F1, error counts and speed MAE.",
             "Stroke rows include tagged events (serve included); main excludes serve/toss/dead/offscreen. All matching occurs before stratification.",
             "Unmatched prediction stroke/tags determine its FP stratum. Matched-event strata use truth metadata.",
             "", "|System|Stratum|Event|TP / FP / FN|Precision [95% CI]|Recall [95% CI]|F1 [95% CI]|",
             "|---|---|---|---|---|---|---|"]
    for name, s in result["systems"].items():
        for group, rows in s["detection"].items():
            for label, row in rows.items():
                lines.append(f"|{name}|{group}|{label}|{row['tp']} / {row['fp']} / {row['fn']}|" +
                             f"{fmt(row['precision']['value'], row['precision']['ci95'])}|{fmt(row['recall']['value'], row['recall']['ci95'])}|{fmt(row['f1'], row['f1_ci95'])}|")
    lines += ["", "|System|Stratum|Distance ≤ cm|Judged n|Accuracy [95% CI]|False out [95% CI]|False in [95% CI]|Missing calls|",
              "|---|---|---|---|---|---|---|---|"]
    for name, s in result["systems"].items():
        for group, bands in s["calls"].items():
            for band, row in bands.items():
                acc = row["accuracy"]
                lines.append(f"|{name}|{group}|{band}|{acc['n']}|{fmt(acc['value'], acc['ci95'])}|{fmt(row['false_out'], row['false_out_ci95'])}|{fmt(row['false_in'], row['false_in_ci95'])}|{row['missing_or_abstained']}|")
    for name, s in result["systems"].items():
        sp = s["speed"]
        lines += ["", f"{name} speed MAE (km/h): {fmt(sp['mae_kmh'], sp['ci95'])}; matched n={sp['n']}, eligible={sp['eligible']}, missing={sp['missing']}."]
    for band, p in result["paired"].items():
        lines += ["", f"≤{band} cm: paired n={p['n']}, A-only correct={p['a_only_correct']}, B-only correct={p['b_only_correct']}; exact McNemar p={p['mcnemar_exact_p']:.6g}."]
        if not p["claim_allowed"]:
            lines.append("Insufficient near-line sample (n < 100); superiority statement suppressed.")
        elif p["mcnemar_exact_p"] < .05 and p["a_only_correct"] != p["b_only_correct"]:
            lines.append(f"{'A' if p['a_only_correct'] > p['b_only_correct'] else 'B'} wins on per-ball call correctness in this band (unadjusted p < 0.05; exploratory, ball independence assumed).")
        else:
            lines.append("No statistically supported call advantage in this band.")
    coverage = result["truth_coverage"]
    lines += ["", f"Truth call coverage: {coverage['bounces']} bounces; {coverage['unjudgeable_bounces']} cannot tell; {coverage['unreviewed_bounces']} unreviewed; {coverage['judged_bounces_missing_distance']} judged but missing distance."]
    lines += ["", "McNemar is per ball, assumes independent balls, and is unadjusted across the two nested distance bands. Detection stratum F1 is event detection conditional on truth stroke, not stroke classification accuracy."]
    lines.extend("\nWarning: " + w for w in result["warnings"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth")
    parser.add_argument("system_a")
    parser.add_argument("system_b")
    parser.add_argument("--output", default="h2h/results", help="prefix for .md and .json")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        result = evaluate(load(args.truth), load(args.system_a), load(args.system_b), args.bootstrap, args.seed)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    dump(args.output + ".json", result)
    report = markdown(result)
    Path(args.output + ".md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
