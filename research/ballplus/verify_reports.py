"""Verify saved report against track_hysteresis's count/pooled/interval path.

Only test-game CSVs are opened. No images, training labels, or third-party code
are executed. Run after producing wasb512.report.json and hr768.report.json.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from bench import track_hysteresis as reference
from bench.ball_report import predictions
from ballplus.metrics import pooled, score_clip


def main():
    for name in ("wasb512", "hr768"):
        doc = json.loads(Path(f"runs/{name}/peaks.json").read_text())
        report = json.loads(Path(f"ballplus/{name}.report.json").read_text())
        for split, games in (("games 8-10", (8, 9, 10)), ("games 9-10", (9, 10))):
            clips = {k: c for k, c in doc["clips"].items() if c["game"] in games}
            truth = {k: reference.labels(Path("data/Dataset"), k) for k in clips}
            for mode, decoder in (("top-1 >= 0.5", lambda rows: [
                    SimpleNamespace(xy=(r[0][0], r[0][1])) if r and r[0][2] >= reference.HIGH else None
                    for r in rows]), ("hysteresis tracking", reference.track)):
                per_clip = [reference.count(truth[k], decoder(c["peaks"]), c["frames"], 4.)
                            for k, c in clips.items()]
                expected = reference.pooled(per_clip)
                actual = report["results"][split]["conditions"][mode]
                fresh = pooled([score_clip(truth[k], predictions(c, mode == "hysteresis tracking"))
                                for k, c in clips.items()])
                for key in ("precision", "recall", "f1", "accuracy", "tp", "fp1", "fp2", "fn", "tn"):
                    assert expected[key] == actual[key] == fresh[key], (name, split, mode, key)
                for key in ("ap", "rmse"):
                    assert actual[key] == fresh[key], (name, split, mode, key)
                assert list(reference.interval(per_clip, "f1")) == actual["ci95"]["f1"]
                print(f"PASS {name} / {split} / {mode}: metrics, counts and F1 CI exactly equal reference")


if __name__ == "__main__":
    main()
