# Amateur ball-tracking test set: evaluation protocol (English translation)

> **This is a translation.** The registered protocol is [`amateur-ball-protocol.md`](amateur-ball-protocol.md), written in Chinese on 2026-12-02 before any frame was labelled, sha256 `a9dcd3d92ada031304b44896bdebd9affbceb20904dddfe49edc45a2f732bbb6`. `ballreview/score.py` records that file's hash in the result, so it is kept byte for byte. If the two texts disagree, the Chinese original governs.

This test set is the primary uncontaminated evidence: the monitor scores on the TrackNet / WASB test set were looked at repeatedly during development, and this one was not.
This file was fixed before the first frame was labelled; its sha256 is written into the result at scoring time. Any later change is a new version and goes into a new file.

## System under test (frozen)

- Model: BallNet hr768, `runs/hr768/final.pt`, sha256 `b33850277e563bb2645c173a809e7a534353875f35aef620160bf5b21e572906`.
- Inference: `ballnet.infer` with horizontal-flip averaging (`--flip`), 3-frame windows and hysteresis tracking, all constants at their defaults.
- Prediction files: `out/amateur-ball/<video>.json`, generated on 2 December at 03:30, before this protocol. The sha256 of each file is recorded in
  `videos.*.prediction_sha256` of `ballreview/set/manifest.json`. Scoring uses the coordinates in these files; there is no re-inference.
- The model was trained only on TrackNet professional broadcast data; the tracking constants were fixed on the TrackNet training games. None of these 13 videos took part in any training or tuning.

One thing to state plainly: on 2 December I looked at these 13 videos with the trajectories overlaid (TODO 1.8), but did not change the model or the constants because of it.

## Data

- All 13 amateur videos under `data/amateur/`, covering 8 different resolution / frame-rate combinations (1280×720 to 2732×1440, including two portrait videos). At least 6 different camera positions are required; I checked only the formats, and the video owner confirms during review that the camera positions really differ.
- **Split by video**: these 13 videos as a whole are the test set and may never be used for training or tuning. Any future amateur fine-tuning must use new videos.
- Sampling (`ballreview/build.py`, random seed 20261202): 154 consecutive frames from each video, of which 124 are "pre-labelled" and 30 "blind", 2002 frames in total.
  - Pre-labelled frames: the review shows the model's result, and the person only clicks "correct / move it / no ball".
  - Blind frames: the model's result is hidden, and the person clicks the ball position or "no ball" directly. They measure how much seeing the model's result influences the person.

## Labelling rules

- Ball visible (including motion blur and partial occlusion where the position can still be determined): mark the ball centre. Ball fully invisible or out of frame: mark "no ball".
- Unclear, cannot decide: mark "unclear". These frames are **not scored**, but their number is written into the result.
- Labeller: the video owner, a single labeller; there is no second labeller and so no agreement figure. This is a known limitation.

## Scoring (once only)

- Script: `python ballreview/score.py amateur-ball-labels.json`. Scoring is allowed only once all 2002 frames have an answer; the script refuses incomplete labels.
- Decisions follow the WASB tennis protocol: ball visible and prediction within the threshold is TP; visible but too far is FP1; invisible but predicted is FP2; visible but not predicted is FN; invisible and not predicted is TN.
- Threshold: WASB's 4 pixels were set on 1280-wide frames, so here it scales with the long side: `4 × max(width, height) / 1280` source pixels.
- Metrics: F1 (primary), precision, recall and accuracy, all with numerators and denominators.
- Interval: bootstrap resampling **videos** (13 units, 10,000 replicates, seed 20261202), 95% percentile interval. With only 13 videos the interval will be fairly wide.
- Three sets are reported together: all frames, pre-labelled frames only, blind frames only. The primary result is all frames; if the F1 on blind frames is below the pre-labelled F1 by more than the interval, only the lower figure may be quoted publicly.
- There is no comparable external system: WASB's official model has not been run on these videos. This item answers only "how accurate is our model on amateur video", not "better than whom".
  Any future comparison must be registered first and then run (for example WASB's official weights on the same 2002 frames, compared in a paired test).

## What will not be done

- No change to the model, thresholds or tracking constants based on the scores on this test set.
- No repeated scoring and no choosing subsets. If label errors are found after scoring, each correction is recorded individually and the results before and after correction are both kept.
