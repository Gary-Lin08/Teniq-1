"""Fuse exported source-coordinate peaks, without labels or test selection.

A priori defaults: radius=4 source px (evaluation localization scale), score=
sum supporting scores / total runs (zero for absent support). Greedy complete-
link clusters contain at most one candidate per run. Positions are weighted by
own score; all clusters survive, sorted by score. area_px=0 marks unavailable
fused blob area: input grids can differ and peaks contain no common blob mask.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


def fuse_rows(rows: list[list], radius: float = 4.) -> list:
    """Deterministic score-ordered complete-link clustering across runs only."""
    if not rows or not math.isfinite(radius) or radius <= 0:
        raise ValueError("need runs and a finite positive radius")
    candidates = []
    for run, row in enumerate(rows):
        for rank, c in enumerate(row):
            if len(c) != 4 or not all(math.isfinite(v) for v in c) or not 0 < c[2] <= 1:
                raise ValueError("expected finite [x,y,score,area] candidates, 0<score<=1")
            candidates.append((run, rank, c))
    candidates.sort(key=lambda item: (-item[2][2], item[0], item[1]))
    clusters = []
    for run, rank, c in candidates:
        possible = [cluster for cluster in clusters
                    if all(run != other and math.dist(c[:2], point[:2]) <= radius for other, point in cluster)]
        if possible:
            cluster = min(possible, key=lambda group: sum(math.dist(c[:2], p[:2]) for _, p in group)/len(group))
            cluster.append((run, c))
        else:
            clusters.append([(run, c)])
    fused = []
    for cluster in clusters:
        weight = sum(c[2] for _, c in cluster)
        fused.append([sum(c[axis]*c[2] for _, c in cluster)/weight for axis in (0, 1)] +
                     [weight/len(rows), 0])
    return sorted(fused, key=lambda c: -c[2])


def fuse(documents: list[dict], radius: float = 4.) -> dict:
    """Require identical clip/frame coverage; preserve first-run metadata."""
    if not documents:
        raise ValueError("need at least one run")
    first = documents[0]
    for doc in documents:
        if doc["label_size"] != [1280, 720] or set(doc["clips"]) != set(first["clips"]):
            raise ValueError("runs must share source size and clip keys")
        for key, clip in first["clips"].items():
            other = doc["clips"][key]
            if other["frames"] != clip["frames"] or other["game"] != clip["game"]:
                raise ValueError(f"frame/game mismatch: {key}")
            if len(other["peaks"]) != len(other["frames"]):
                raise ValueError(f"candidate row count mismatch: {key}")
    result = copy.deepcopy(first)
    result["tracknet_sha256"] = ""
    result["ensemble"] = {"method": "peaks complete-link, at most one candidate/run",
                          "radius_source_px": radius, "score": "sum / total runs; missing=0",
                          "position": "score weighted", "area_px": "0: unavailable",
                          "runs": len(documents), "selection": "a priori; no label use"}
    for key, clip in result["clips"].items():
        clip["peaks"] = [fuse_rows([doc["clips"][key]["peaks"][i] for doc in documents], radius)
                         for i in range(len(clip["frames"]))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", type=Path, nargs="+", required=True)
    parser.add_argument("--radius", type=float, default=4.)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payloads = [p.read_bytes() for p in args.peaks]
    result = fuse([json.loads(p) for p in payloads], args.radius)
    result["ensemble"]["inputs"] = [{"path": str(p), "sha256": hashlib.sha256(b).hexdigest()}
                                   for p, b in zip(args.peaks, payloads)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(json.dumps(result["ensemble"], indent=2))


if __name__ == "__main__":
    main()
