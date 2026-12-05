"""Run the engine's trajectory event model on the public amateur bounce/hit benchmark.

Benchmark: github.com/David-dsv/tennis-bounce-hit-benchmark (data CC BY 4.0, code MIT).
Input is the released replay fixture (per-frame ball centres from that paper's tracker),
so this isolates the event model: same ball track as the paper's RallyArb row.
Predictions are written per clip plus a manifest for the benchmark's own scorer.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from tennis_engine.ball import BallPoint  # noqa: E402
from tennis_engine.events import load_event_model, predict_events  # noqa: E402

BENCH = ROOT / "third_party" / "amateur-bench" / "repo"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "events.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "amateur-events" / "engine-events-pt")
    parser.add_argument("--predicted-as-missing", action="store_true",
                        help="Treat Kalman-predicted (not detected) centres as missing observations.")
    args = parser.parse_args()

    device = torch.device("cpu")
    model, _ = load_event_model(args.weights, device)
    manifest = json.loads((BENCH / "eval" / "manifest.json").read_text())
    (args.out / "preds").mkdir(parents=True, exist_ok=True)
    for entry in manifest["clips"]:
        clip = entry["clip"]
        fixture = json.loads((BENCH / "data" / "fixtures" / f"{clip}_event.json").read_text())
        points = []
        for centre, real in zip(fixture["kalman_centers"], fixture["kalman_is_real"], strict=True):
            if centre is None or (args.predicted_as_missing and not real):
                points.append(None)
            else:
                points.append(BallPoint((float(centre[0]), float(centre[1])), 1. if real else .5,
                                        interpolated=not real))
        events = predict_events(model, points, (fixture["width"], fixture["height"]), device, fps=fixture["fps"])
        labels = {"hit": "HIT", "bounce": "BOUNCE"}
        (args.out / "preds" / f"{clip}.pred.json").write_text(json.dumps({
            "fps": fixture["fps"],
            "events": [{"frame": e.frame, "label": labels[e.kind], "confidence": e.confidence} for e in events]}))
        entry["pred"] = f"preds/{clip}.pred.json"
        entry["gt"] = str((BENCH / "data" / "gt" / f"{clip}.events_gt.json").resolve())
        print(f"{clip:16} frames {len(points):5} hits {sum(e.kind == 'hit' for e in events):3} "
              f"bounces {sum(e.kind == 'bounce' for e in events):3}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"manifest: {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
