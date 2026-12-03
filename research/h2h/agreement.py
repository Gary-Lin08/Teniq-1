"""Blind two-annotator agreement and explicit third-person adjudication.

Run once to write a disagreement queue, then supply decisions bound to the
reported input hashes. Every disagreement requires a decision before merging.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
try:
    from .common import check_pair, dump, load, match, validate
    from .score import proportion
except ImportError:
    from common import check_pair, dump, load, match, validate
    from score import proportion

COMPARE_FIELDS = ("frame", "label", "player", "stroke", "rally_id", "call", "distance_band", "line", "speed_kmh", "call_source")


def fingerprint(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def differences(a, b):
    try:
        from .common import tags
    except ImportError:
        from common import tags
    result = [field for field in COMPARE_FIELDS if a.get(field) != b.get(field)]
    if tags(a) != tags(b):
        result.append("tags")
    # Different supporting camera observations require adjudication too.
    if a.get("line_observations") != b.get("line_observations"):
        result.append("line_observations")
    return result


def agreement(a: dict, b: dict) -> tuple[dict, list[dict]]:
    check_pair(a, b)
    pairs = match(a["events"], b["events"], a["fps"])
    ap, bp = {i for i, _ in pairs}, {j for _, j in pairs}
    queue, accepted = [], []
    for i, j in pairs:
        left, right = a["events"][i], b["events"][j]
        fields = differences(left, right)
        if fields:
            queue.append({"id": f"pair:{i}:{j}", "a_index": i, "b_index": j,
                          "fields": fields, "a": left, "b": right})
        else:
            accepted.append(copy.deepcopy(left))
    for side, doc, used in (("a", a, ap), ("b", b, bp)):
        for i, event in enumerate(doc["events"]):
            if i not in used:
                queue.append({"id": f"{side}:{i}", f"{side}_index": i,
                              "fields": ["unmatched"], side: event})
    detection = {}
    for label in ("H", "B"):
        tp = sum(a["events"][i]["label"] == b["events"][j]["label"] == label for i, j in pairs)
        na = sum(e["label"] == label for e in a["events"])
        nb = sum(e["label"] == label for e in b["events"])
        detection[label] = {"tp": tp, "a_events": na, "b_events": nb,
                            "precision_a_vs_b": proportion(tp, na), "recall_a_vs_b": proportion(tp, nb),
                            "f1": 2*tp/(na+nb) if na+nb else 0.}
    judged = [(a["events"][i], b["events"][j]) for i, j in pairs
              if a["events"][i]["label"] == b["events"][j]["label"] == "B"
              and a["events"][i].get("call") in ("in", "out") and b["events"][j].get("call") in ("in", "out")]
    report = {"input_hashes": {"a": fingerprint(a), "b": fingerprint(b)},
              "event_agreement": detection, "call_agreement": proportion(sum(x["call"] == y["call"] for x, y in judged), len(judged)),
              "call_denominator": "Matched bounces judged in/out by both; all other call disagreements remain in queue.",
              "matching": "Joint greedy over both classes, round(.15*fps) frames, no tag exclusion for agreement.",
              "disagreements": queue, "accepted_count": len(accepted)}
    return report, accepted


def merge(a: dict, b: dict, decisions: dict) -> dict:
    report, accepted = agreement(a, b)
    if decisions.get("input_hashes") != report["input_hashes"]:
        raise ValueError("decisions input_hashes must match the agreement report")
    provided = decisions.get("decisions", [])
    if not isinstance(provided, list):
        raise ValueError("decisions must be a list")
    choices = {d["id"]: d for d in provided}
    if len(choices) != len(provided):
        raise ValueError("duplicate decision ids")
    needed = {item["id"] for item in report["disagreements"]}
    if set(choices) != needed:
        raise ValueError(f"decision ids differ; missing={sorted(needed-set(choices))}, unknown={sorted(set(choices)-needed)}")
    for item in report["disagreements"]:
        decision = choices[item["id"]]
        choose = decision.get("choose")
        if choose == "delete":
            continue
        if choose == "event":
            event = decision.get("event")
        elif choose in ("a", "b") and choose in item:
            event = item[choose]
        else:
            raise ValueError(f"{item['id']}: choose a, b, event, or delete; selected side must exist")
        accepted.append(copy.deepcopy(event))
    out = copy.deepcopy(a)
    out["events"] = sorted(accepted, key=lambda e: (e["frame"], e["label"]))
    for i, event in enumerate(out["events"]):
        if "id" in event:
            event["source_event_id"] = event["id"]
        event["id"] = f"adjudicated-{i}"
    out["annotator"] = decisions.get("adjudicator", "")
    if not out["annotator"]:
        raise ValueError("adjudicator name/id is required")
    out["adjudication"] = {"input_hashes": report["input_hashes"], "decisions": provided,
                           "annotators": [a.get("annotator", ""), b.get("annotator", "")]}
    return validate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a")
    parser.add_argument("annotator_b")
    parser.add_argument("--report", default="h2h/agreement.json")
    parser.add_argument("--decisions")
    parser.add_argument("--merged", default="h2h/adjudicated.json")
    args = parser.parse_args()
    try:
        a, b = load(args.annotator_a), load(args.annotator_b)
        report, _ = agreement(a, b)
        dump(args.report, report)
        if args.decisions:
            dump(args.merged, merge(a, b, json.loads(Path(args.decisions).read_text())))
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
