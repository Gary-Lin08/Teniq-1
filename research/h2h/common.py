"""Sidecar validation and independently implemented benchmark matching semantics.

Matches bench/event_score.py: joint classes, frame tolerance round(.15*fps),
nearest distance, same-class tie, then prediction/truth frames and indices.
No third-party implementation is executed or copied.
"""
from __future__ import annotations
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path

SCHEMA = {
    "version": 1, "labels": ["H", "B"],
    "strokes": ["FH", "BH", "volley", "smash", "serve"],
    "players": ["near", "far"], "tags": ["serve", "toss", "dead", "offscreen"],
    "calls": ["in", "out", "cannot tell"],
    "distance_bands": ["0-10 cm", "10-30 cm", ">30 cm"],
    "lines": ["baseline", "sideline", "service line"],
    "event_fields": ["id", "frame", "label", "tag", "tags", "player", "stroke", "rally_id",
                     "call", "distance_band", "line", "call_source", "line_observations", "speed_kmh"],
}
ALIASES = {"H": "H", "HIT": "H", "S": "H", "SHOT": "H", "B": "B", "BOUNCE": "B"}
SPECIAL = {"serve", "toss", "dead", "offscreen"}


def tags(event: dict) -> set[str]:
    out = set()
    for field in ("tag", "tags"):
        value = event.get(field) or []
        out.update([value] if isinstance(value, str) else value)
    return {str(t).strip().lower() for t in out}


def validate(doc: dict) -> dict:
    """Validate without dropping extended fields; frames always use the main fps."""
    if not isinstance(doc, dict) or not isinstance(doc.get("events"), list):
        raise ValueError("sidecar requires an events array")
    if type(doc.get("frame_offset", 0)) is not int:
        raise ValueError("frame_offset must be an integer")
    fps = doc.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    ids = set()
    for i, e in enumerate(doc["events"]):
        if not isinstance(e, dict):
            raise ValueError(f"event {i}: expected object")
        if type(e.get("frame")) is not int or e["frame"] < 0:
            raise ValueError(f"event {i}: frame must be a nonnegative integer")
        label = ALIASES.get(str(e.get("label", "")).strip().upper())
        if not label:
            raise ValueError(f"event {i}: unknown label")
        e["label"] = label
        for key, values in (("stroke", SCHEMA["strokes"]), ("player", SCHEMA["players"]),
                            ("call", SCHEMA["calls"]), ("distance_band", SCHEMA["distance_bands"]),
                            ("line", SCHEMA["lines"])):
            if e.get(key) not in (None, "") and e[key] not in values:
                raise ValueError(f"event {i}: invalid {key} {e[key]!r}")
        for field in ("tag", "tags"):
            value = e.get(field)
            if value is not None and not isinstance(value, str) and not (
                    isinstance(value, list) and all(isinstance(t, str) for t in value)):
                raise ValueError(f"event {i}: {field} must be a string or list of strings")
        if e.get("rally_id") is not None and (isinstance(e["rally_id"], bool) or not isinstance(e["rally_id"], (str, int))):
            raise ValueError(f"event {i}: rally_id must be a string or integer")
        if e.get("speed_kmh") is not None:
            v = e["speed_kmh"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"event {i}: invalid speed_kmh")
        if e.get("id") is not None:
            if not isinstance(e["id"], str) or e["id"] in ids:
                raise ValueError("event ids must be unique strings")
            ids.add(e["id"])
    return doc


def load(path: str | Path) -> dict:
    return validate(json.loads(Path(path).read_text()))


def dump(path: str | Path, value: dict) -> None:
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_pair(a: dict, b: dict) -> None:
    if not math.isclose(a["fps"], b["fps"], rel_tol=1e-9):
        raise ValueError("fps differs: convert events to the same main-video frame basis first")
    if a.get("video") and b.get("video") and a["video"] != b["video"]:
        raise ValueError("video differs: score one shared main video at a time")
    if a.get("frame_offset", 0) != b.get("frame_offset", 0):
        raise ValueError("frame_offset differs")


def match(pred: list[dict], truth: list[dict], fps: float) -> list[tuple[int, int]]:
    """Return greedy pairs across BOTH classes before exclusions or stratification."""
    tol = round(.15 * fps)
    ordered = sorted((e["frame"], i) for i, e in enumerate(truth))
    frames = [f for f, _ in ordered]
    candidates = []
    for pi, p in enumerate(pred):
        lo, hi = bisect_left(frames, p["frame"] - tol), bisect_right(frames, p["frame"] + tol)
        for tf, ti in ordered[lo:hi]:
            candidates.append((abs(p["frame"] - tf), p["label"] != truth[ti]["label"],
                               p["frame"], tf, pi, ti))
    used_p, used_t, result = set(), set(), []
    for _, _, _, _, pi, ti in sorted(candidates):
        if pi not in used_p and ti not in used_t:
            used_p.add(pi)
            used_t.add(ti)
            result.append((pi, ti))
    return result
