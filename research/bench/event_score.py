"""Joint bounce/hit scorer with the public amateur benchmark's matching rules.

Re-implemented from the benchmark's documented semantics (eval/README.md, event_eval.py):
one greedy one-to-one matcher over both classes, nearest frame first, same-class pairing
wins a distance tie, tolerance round(0.15 * fps) frames; tag exclusion after matching
(an excluded label is neither TP nor FN, a prediction matched to it is ignored).
`--selfcheck` reproduces the benchmark's published rows from its frozen predictions.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party" / "amateur-bench" / "repo"
RALLY_ONLY = ("serve", "toss", "far", "dead", "offscreen", "replay")
PHONE = ("felix", "hard_pro_40s", "grass_am_40s")  # the paper's phone / court-level clips
LABEL = {"B": "B", "BOUNCE": "B", "H": "H", "HIT": "H", "S": "H", "SHOT": "H"}


def load_pred(path):
    doc = json.loads(Path(path).read_text())
    if "events" in doc:
        return [(int(e["frame"]), LABEL[str(e["label"]).strip().upper()]) for e in doc["events"]]
    return ([(int(e["frame"]), "B") for e in doc.get("bounces", [])]
            + [(int(e["frame"]), "H") for e in doc.get("shots", [])])


def load_truth(path):
    doc = json.loads(Path(path).read_text())
    events = []
    for e in doc["events"]:
        tag = e.get("tag")
        tags = {tag.strip().lower()} if isinstance(tag, str) and tag else {str(t).strip().lower() for t in tag or []}
        tags |= {str(t).strip().lower() for t in e.get("tags") or []}
        events.append((int(e["frame"]), LABEL[str(e["label"]).strip().upper()], tags))
    return doc.get("fps"), events


def score_clip(pred, truth, fps, exclude=RALLY_ONLY):
    tolerance = round(.15 * float(fps))
    pairs = sorted((abs(pf - tf), pl != tl, pf, tf, pi, ti)
                   for pi, (pf, pl) in enumerate(pred) for ti, (tf, tl, _) in enumerate(truth)
                   if abs(pf - tf) <= tolerance)
    used_pred, used_truth, c = set(), set(), Counter()
    excluded = {ti for ti, (_, _, tags) in enumerate(truth) if tags & set(exclude)}
    for _, _, _, _, pi, ti in pairs:
        if pi in used_pred or ti in used_truth:
            continue
        used_pred.add(pi)
        used_truth.add(ti)
        if ti in excluded:
            c["ignored"] += 1
            continue
        pl, tl = pred[pi][1], truth[ti][1]
        if pl == tl:
            c[f"{tl}_tp"] += 1
        else:  # confusion: a false positive for the predicted class, a miss for the true one
            c[f"{pl}_fp"] += 1
            c[f"{tl}_fn"] += 1
            c["confusion"] += 1
    for pi, (_, pl) in enumerate(pred):
        if pi not in used_pred:
            c[f"{pl}_fp"] += 1
            c["spurious"] += 1
    for ti, (_, tl, _) in enumerate(truth):
        if ti not in used_truth and ti not in excluded:
            c[f"{tl}_fn"] += 1
    return c


def prf(c, label):
    tp, fp, fn = c[f"{label}_tp"], c[f"{label}_fp"], c[f"{label}_fn"]
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    return p, r, 2 * p * r / (p + r) if p + r else 0.


def score_manifest(manifest_path, exclude=RALLY_ONLY):
    manifest_path = Path(manifest_path)
    rows = {}
    for entry in json.loads(manifest_path.read_text())["clips"]:
        gt_fps, truth = load_truth((manifest_path.parent / entry["gt"]).resolve())
        fps = entry.get("fps") or gt_fps
        rows[entry["clip"]] = (entry["split"], score_clip(load_pred((manifest_path.parent / entry["pred"]).resolve()),
                                                          truth, fps, exclude))
    return rows


def summary(rows):
    groups = {"dev": [], "test": [], "phone/court-level": [], "all": []}
    for clip, (split, c) in rows.items():
        groups[split].append(c)
        groups["all"].append(c)
        if clip in PHONE:
            groups["phone/court-level"].append(c)
    result = {}
    for name, counters in groups.items():
        total = sum(counters, Counter())
        result[name] = {"bounce": prf(total, "B"), "hit": prf(total, "H"),
                        "confusion": total["confusion"], "spurious": total["spurious"]}
    return result


def show(title, rows):
    print(f"\n== {title}")
    print(f"{'clip':18} {'split':5} | bounce P    R    F1 |  hit P    R    F1 | conf spur ign")
    for clip, (split, c) in rows.items():
        b, h = prf(c, "B"), prf(c, "H")
        print(f"{clip:18} {split:5} |   {b[0]:.3f} {b[1]:.3f} {b[2]:.3f} | {h[0]:.3f} {h[1]:.3f} {h[2]:.3f} |"
              f" {c['confusion']:4} {c['spurious']:4} {c['ignored']:3}")
    for name, s in summary(rows).items():
        b, h = s["bounce"], s["hit"]
        print(f"{'POOLED ' + name:24} |   {b[0]:.3f} {b[1]:.3f} {b[2]:.3f} | {h[0]:.3f} {h[1]:.3f} {h[2]:.3f} |"
              f" {s['confusion']:4} {s['spurious']:4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifests", nargs="*", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = {}
    if args.selfcheck:
        expected = json.loads((BENCH / "eval" / "expected" / "test_rally_only.json").read_text())["pooled"]
        got = summary(score_manifest(BENCH / "eval" / "manifest.json"))["test"]
        ok = (abs(got["bounce"][2] - expected["bounce"]["F1"]) < 1e-9
              and abs(got["hit"][2] - expected["hit"]["F1"]) < 1e-9)
        print(f"selfcheck vs benchmark's expected test report: bounce F1 {got['bounce'][2]:.3f} "
              f"(expected {expected['bounce']['F1']:.3f}), hit F1 {got['hit'][2]:.3f} "
              f"(expected {expected['hit']['F1']:.3f}) -> {'OK' if ok else 'MISMATCH'}")
    for manifest in args.manifests:
        rows = score_manifest(manifest)
        show(str(manifest.parent.name), rows)
        report[manifest.parent.name] = summary(rows)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
