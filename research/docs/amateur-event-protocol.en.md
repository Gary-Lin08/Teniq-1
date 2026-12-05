# Amateur hit / bounce evaluation: protocol (English translation)

> **This is a translation.** The registered protocol is [`amateur-event-protocol.md`](amateur-event-protocol.md), written in Chinese on 2026-12-02 before any label or prediction existed, sha256 `fca27f837ddd1e1d2cea98414941da00fa8d400499f177422f034576da15d38f` (recorded in `amevents/predictions/registry.json`). It is kept byte for byte. If the two texts disagree, the Chinese original governs.

Reason: the public amateur hit benchmark (tennis-bounce-hit-benchmark) does not publish its videos, so models that look at video cannot be scored on it.
Instead, a separate ground truth is labelled on the video owner's own 13 amateur videos. This file was fixed before predictions were generated and labelling started; later changes are new versions.

**Not directly comparable with the paper's table**: the videos and the labellers differ. This evaluation only answers "how accurate is each of these video models on these 13 videos".

## Data

- All 13 videos under `data/amateur/` (the same as the amateur ball-tracking test set), as a whole the test set, not used for training or tuning.
- Model input: each video resized to a height of 224 pixels keeping the aspect ratio, with frame count and frame rate unchanged (`amevents/prepare.py`), the same preparation as for the E2E-Spot data.
  Two of them are portrait videos and become very narrow after resizing; the models were trained only on landscape broadcast footage, so portrait results are listed separately.

## Systems under test

| System | Description | Has it seen these videos |
|---|---|---|
| Our video event model (primary result) | The one chosen on the E2E-Spot validation set (800MF, 400MF or the average of both; selection rule in the TODO pre-registration of 2 December 20:10) | No, zero-shot |
| Our other candidates | Candidates not chosen, reported as secondary results | No |
| Official E2E-Spot model (RegNet-Y 200MF + GSM + GRU) | The authors' public tennis weights, run with the authors' code | No, zero-shot |

The trajectory + pose model v1 is not part of this evaluation: it needs pose keypoints for these 13 videos, which do not exist yet; adding it later requires a separate registration.

## From per-frame probabilities to events (identical for every system, fixed in advance)

1. Take the probabilities of the 6 foreground classes for each frame (overlapping windows averaged).
2. Hard NMS within each class, window ±1 frame (the original paper's rule).
3. Keep events with probability ≥ 0.5 (the same threshold as the zero-shot E2E-Spot row in the public amateur benchmark).
4. Class mapping: `*_bounce` → bounce (B); `*_swing`, `*_serve` → hit (H).
5. No threshold is tuned, and systems do not each pick their own rule.

Prediction files are generated before labelling starts, and their sha256 values are recorded in `amevents/predictions/registry.json`.

## Ground truth

- Tool: `h2h/label.html`. The labeller marks hits (the frame where the ball first touches the strings) and bounces (the frame where the ball first touches the ground) frame by frame; a serve counts as a hit and gets a `serve` tag.
- No system output is visible while labelling. Single labeller, no agreement figure; this is a known limitation.
- One label file is exported per video to `amevents/truth/<video name>.events_gt.json`.

## Scoring (once only)

- Matching follows the public amateur benchmark: one-to-one matching of events of the same class, tolerance `round(0.15 × fps)` frames (`bench/event_score.py`).
- Scoring happens only after all 13 videos are labelled. Precision, recall and F1 are reported separately for bounces and hits (with numerators and denominators), counting every event (no "within rallies only" filter).
- Interval: bootstrap resampling videos (13 units, 10,000 replicates, seed 20261202). Differences between systems use the same resamples, as a paired comparison.
- The 11 landscape and 2 portrait videos are each reported again separately.
- Results are written to `release/benchmarks/amateur-event-benchmark.json`.

## What will not be done

- No change to models, thresholds or rules based on these results; no repeated scoring; no choosing videos.
