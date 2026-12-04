# Claims register (updated 2026-12-03)

Before release, every README line and every public statement is checked against this table. Rules:

- A sentence may be written only if its number appears in the "Evidence" file. Numbers, protocol and comparison target must match that file.
- Where "Significant" says "No" or "Not tested", only the "Allowed wording" may be used. Words such as "beats, leads, best, most accurate, SOTA, outperforms" must not appear.
- When a result changes, update this table first, then the README. Rows marked "Pending" **may not carry any number** until the result exists.

## 0. When "SOTA" may be used, and the re-run status of the strongest existing models (added 2026-12-02, highest priority)

**Rule**: "SOTA / best / beats the strongest existing model" may be written only when all three hold: (1) the other model has been re-run with its official weights on **our copy of the test data**;
(2) both use the same scoring function and the same rule for choosing post-processing; (3) the 95% interval of a clip-level paired bootstrap has a **lower bound > 0**.
Otherwise write "on par with the strongest existing model", or state "could not be re-run". Numbers the other model reports on other datasets (for example badminton) are not used for comparison.

### E2E-Spot tennis leaderboard

| Model | Paper (mAP@1 / @2) | Official code | Public tennis weights | Can it be re-run on our videos | Status |
|---|---|---|---|---|---|
| E2E-Spot 200MF (Hong et al., ECCV 2022) | 96.1 / 97.7 | BSD-3 | Yes | Yes | **Re-run**: 1-frame tolerance 96.02 (soft NMS) / 94.64 (hard NMS). The gap of about 1 point to the paper comes from our videos being a fresh copy fetched from YouTube (the 4 US Open matches differ most), not from frame alignment |
| T-DEED Revisited 800MF (Xarles et al.) | **97.45** / 97.97 | `arturxe2/T-DEED`, GPL-3.0, commit `d953b4d` | Yes: `Tennis_big/checkpoint_best.pt`, sha256 `ad5cd815…6391` | Yes | **Re-run** (2026-12-03): on our test videos the authors' own scorer gives 96.87 / 97.89, −0.58 / −0.08 from the paper. The cause is the same video-copy difference as for E2E-Spot; the paper also averages two seeds and only one is released. The small model (200MF, sha256 `685b87c6…1b12`) was re-run too: 96.11 / 97.79 against the paper's 97.03 / 97.92, a gap of −0.92 / −0.13; our (five-model) paired difference against it at @1 is +1.09, interval [+0.87, +1.32] |
| AdaSpot (Xarles et al., CVPR 2026) | 97.36 / 97.79 (0-frame 74.02) | `arturxe2/AdaSpot`, MIT, commit `6a46bbc` | Yes: Hugging Face `arturxe/AdaSpot` (MIT) `Tennis_big-1/checkpoint_best.pt`, sha256 `8fc9958a…34d4` | Yes: the 9 test matches were fetched again as 796×448 clips (same video stream as the 224p clips, identical frame counts) | **Re-run** (2026-12-03, Mac Mini, 32-bit float, 660k frames in total): on our test videos 71.53 / 97.05 / 97.82 at 0 / 1 / 2 frames, −2.49 / −0.31 / +0.03 from the paper. Causes: a different video copy, the paper averages three seeds, and a different inference precision |

**Since 2026-12-03 our system is a five-model ensemble** (800MF × 4 seeds + 400MF × 1, per-frame probability average, soft NMS window 1; adopted under the pre-registration of 2026-12-03 02:56, and the test set was scored once for it). The earlier two-model result (97.05) is superseded and kept in the result file under `superseded_two_model_system`.

**Paired comparison with T-DEED (same test videos, 1622 clips, clip-level paired bootstrap, 10,000 replicates; T-DEED uses its own best rule on the test set)**:

| Tolerance | Ours (five models) | T-DEED big | Paired difference | 95% interval | Conclusion |
|---|---|---|---|---|---|
| 1 frame | 97.20 | 96.87 | +0.33 | [+0.15, +0.52] | **Ours significantly higher** |
| 2 frames | 97.88 | 97.89 | −0.01 | [−0.13, +0.13] | On par |
| 4 frames | 98.03 | 98.16 | −0.12 | [−0.24, +0.02] | On par (the upper bound is just above 0) |
| 0 frames | 70.66 | 56.89 | +13.77 | [+12.86, +14.77] | No conclusion drawn: the opponent was trained on another copy of the videos, and exact-frame scores are affected by the residual frame misalignment between copies |

With the original papers' hard NMS (window 1) for both, the 1-frame score is 96.51 against 95.26, a difference of +1.25, interval [+0.99, +1.53]. The T-DEED paper itself uses soft NMS, so the table above is the one that counts.

**Paired comparison with AdaSpot (same test matches; AdaSpot uses the 796×448 clips and its own best rule on the test set; 10,000 replicates)**:

| Tolerance | Ours (five models) | AdaSpot big | Paired difference | 95% interval | Conclusion |
|---|---|---|---|---|---|
| 1 frame | 97.20 | 97.05 | +0.15 | [−0.01, +0.34] | **On par** (lower bound not above 0; ours is higher in 96.4% of replicates) |
| 2 frames | 97.88 | 97.82 | +0.05 | [−0.07, +0.19] | On par |
| 4 frames | 98.03 | 97.99 | +0.04 | [−0.07, +0.17] | On par |
| 0 frames | 70.66 | 71.53 | −0.87 | [−1.49, −0.19] | **AdaSpot higher** (it was trained on another copy and is still more precise, so this is a real advantage) |

With hard NMS (window 1) for both: 1 frame 96.51 against 96.33, difference +0.18, interval [−0.05, +0.42], on par; at 0 frames AdaSpot is 2.44 higher (significant); at 4 frames ours is 0.13 higher, interval [+0.02, +0.26].

**Conclusion: at 1-frame tolerance the five-model ensemble is significantly above T-DEED (big and small) and the official E2E-Spot model, and on par with AdaSpot (point estimate 0.15 higher, lower bound −0.01); at exact-frame tolerance (0 frames) it is significantly below AdaSpot. Under the rule of this section SOTA may not be claimed.** Allowed: "On the same videos, on par with AdaSpot at 1-frame tolerance, and significantly above T-DEED and the official E2E-Spot model." As registered, no further variant is tried on this test set.

### Ball tracking (WASB tennis test set)

| Model | Public tennis weights | Status |
|---|---|---|
| WASB (BMVC 2023) | Yes (official repository, MIT code) | **Re-run**: F1 95.59, matching the paper's 95.6; paired result in section 1 |
| TrackNetV2, MonoTrack, ResTrackNetV2, DeepBall, BallSeg (tennis weights provided in the WASB repository) | Yes | Not re-run. In the WASB paper's own table they are all below WASB, so WASB remains the strongest opponent |
| TrackNetV3 | The official repository provides badminton weights only | **No usable tennis weights**; not compared, and its badminton numbers are not quoted |
| TrackNetV4 | Repository `TrackNetV4/TrackNetV4` (MIT) lists tennis results, but every "weights download" link is empty (`#`) | **No downloadable tennis weights found**. Its tennis F1 of 97.3–97.5 uses a different split (17,193 test frames; the WASB test set has 5,675), so it cannot be compared with WASB-protocol numbers |
| TrackNetV5 (arXiv 2512.02789) | The paper page links no code or weights; experiments are on the TrackNetV2 badminton dataset (F1 98.59) | **No tennis weights**; not compared, not quoted |

Conclusion: WASB is the strongest public model that can be compared in a paired test. The lower bound of the paired interval is −0.09, not above 0, so only "on par with the strongest existing model" may be written.

## 1. Ball tracking (TrackNet dataset, WASB protocol)

| Item | Content |
|---|---|
| Intended claim | "Ball tracking beats the best published result" |
| Evidence | `release/benchmarks/ballnet-wasb-benchmark.json`, `release/benchmarks/ballnet-vs-wasb-paired.json` |
| Our result | F1 96.2% (10188 / 10587), 95% interval [95.4, 96.9]; 30 clips, 5675 frames; clip-level bootstrap |
| Compared with | WASB (BMVC 2023), paper F1 95.6%; recomputed with the authors' public weights and code: 95.59%, matching the paper |
| Significant | **No**. Paired difference on the same clips +0.64 points, 95% interval [−0.09, +1.41], which includes 0; of 30 clips we are higher on 16, lower on 11, tied on 3 |
| Allowed wording | "On the TrackNet test set the F1 point estimate is 96.2%, above WASB's 95.6%; the paired difference against WASB's official weights is +0.64 points, 95% interval [−0.09, +1.41], not statistically significant." Or: "On par with, or slightly above, the best published result." |
| Forbidden wording | "Beats / leads / sets a new record over WASB"; "ball tracking SOTA"; quoting 96.2 against 95.6 without the interval; presenting the games 9–10 subset result (+1.35) as the main result |
| Must also state | Our input is 768×432 and WASB's is 512×288, both about 1.5 million parameters; at 512×288 we score 94.8%, below WASB. The test games were looked at several times during development. Tested only on professional broadcast footage |
| Pre-registered three-seed ensemble (result 2026-12-03) | Heat-map average of three hr768 models that differ only in the random seed: F1 95.93 (interval in the result file), paired difference against WASB +0.34, 95% interval [−0.54, +1.21], **not significant, and below the single model's 96.2**; precision significantly higher (+1.25, [+0.69, +1.83]), recall lower. The third seed ended training with a clearly lower monitor score (88.5% against 95.5%). Reported as registered; no other variant is tried on this test set. The reported system remains the single hr768 model, and the conclusion remains "on par with the strongest existing model" |

## 2. Ball-tracking model size

| Item | Content |
|---|---|
| Intended claim | "A lightweight model with 1.48 million parameters" |
| Evidence | `docs/handoff-teniq.md` section 1; `ballnet/model.py` |
| Compared with | WASB, about 1.5 million parameters (same order) |
| Significant | Not applicable (statement of fact) |
| Allowed wording | "1.48 million parameters, the same order as WASB." |
| Forbidden wording | "Smaller / lighter than WASB"; "more efficient" (our input resolution is higher, so per-frame compute is larger) |

## 3. Video event model for hits and bounces (E2E-Spot tennis leaderboard)

| Item | Content |
|---|---|
| Intended claim | "Beats published models on the public hit / bounce leaderboard" |
| Evidence | `release/benchmarks/tspot-e2espot-benchmark.json` (test set: 9 matches, 1622 clips, 660k frames; scored once for the five-model system on 2026-12-03 as pre-registered; raw results in `results-raw/runs/tspot-final-ens5/`; generated by `bench/handoff/export_tspot_five.py`) |
| Our result | Per-frame probability average of five models (800MF × 4 seeds + 400MF), soft NMS window 1 (chosen on the validation set, where its mAP@1 of 99.03 exceeds the two-model system's 98.84): mAP @0 / @1 / @2 / @4 = **70.66 / 97.20 / 97.88 / 98.03**. The superseded two-model result was 69.33 / 97.05 / 97.80 / 98.00 |
| Compared with | The official E2E-Spot 200MF model on **the same videos**, with its own best rule (soft NMS window 2): 63.41 / 96.02 / 97.51 / 97.81 |
| Significant | Against the official E2E-Spot model: **Yes** (clip-level paired bootstrap, 10,000 replicates): @1 difference +1.18, interval [+0.99, +1.38]; @0 +7.25, [+6.53, +7.99]; @2 +0.37, [+0.25, +0.49]. With the original paper's hard NMS for both: 96.51 against 94.64, difference +1.86, interval [+1.60, +2.15] |
| Allowed wording | "On the same videos our model reaches mAP@1 97.20 and the official E2E-Spot model 96.02; paired difference +1.18 (95% interval [+0.99, +1.38])." |
| Forbidden wording | "SOTA / top of the leaderboard" (the paired lower bound against AdaSpot is not above 0, and at 0 frames we are below it, see section 0); direct comparison with paper numbers ("beats T-DEED's 97.45" is wrong: 97.20 < 97.45, and the video copies differ); omitting that ours is an ensemble of five models while each opponent is a single model |
| Must also state | (1) Our videos are a fresh copy fetched from YouTube; the same official model scores 96.0 on it and 97.0 on the authors' copy, so paper numbers are not directly comparable. (2) Our models were trained on our copy and every opponent on the authors' copy, which gives us a home advantage. (3) Ours is an ensemble of five models (four 800MF, one 400MF); each opponent is a single model. (4) The test set has been scored for two pre-registered configurations, once each (two models, then five). (5) Valid only on professional broadcast footage; zero-shot it is not usable on amateur video (5b) |
| Against AdaSpot | Re-run (section 0): 1-frame tolerance 97.20 against 97.05, paired difference +0.15, interval [−0.01, +0.34], **on par**; at 0 frames AdaSpot is 0.87 higher (significant). Forbidden: "beats AdaSpot" or "most frame-accurate" |
| Against T-DEED | Re-run (section 0): 1-frame tolerance 97.20 against 96.87, paired difference +0.33, interval [+0.15, +0.52], **significantly higher**; on par at 2 and 4 frames. Allowed: "On the same videos, significantly above T-DEED at 1-frame tolerance (mAP@1 97.20 against 96.87, paired difference +0.33, interval [+0.15, +0.52]); on par at 2 and 4 frames." Forbidden: "beats T-DEED across the board" |

## 4. Ball tracking on amateur video (Pending)

| Item | Content |
|---|---|
| Intended claim | "Also accurate on amateur phone video" |
| Evidence | `release/benchmarks/amateur-ball-benchmark.json` (**not yet generated**; waiting for the manual review of 2002 frames); protocol `docs/amateur-ball-protocol.md` |
| Compared with | None (no other system has been run on these videos) |
| Significant | Not applicable; the interval comes from a bootstrap over 13 videos and will be fairly wide |
| Allowed wording (once scored) | "On 2002 manually reviewed frames from 13 amateur videos, F1 is X (interval [a, b])." If the blind-labelled frames score clearly lower, quote the lower figure |
| Forbidden wording | Any number, or "performs well on amateur video", before scoring; "more accurate than X" (there is nothing to compare with); presenting the 96.2% on TrackNet as an amateur-video result |

## 5. Hits and bounces on amateur video (trajectory + pose model v1)

| Item | Content |
|---|---|
| Intended claim | "Hit / bounce detection beats the paper baseline" |
| Evidence | `out/amateur-events/events-pose/report.json`; the baseline row is in `report/published.json` (source `third_party/amateur-bench`) |
| Our result | Test set (4 videos, 71 bounces, 69 hits): bounce F1 0.704, hit F1 0.583 |
| Compared with | The RallyArb baseline with the same inputs (ball trajectory and pose): 0.621 / 0.459 |
| Significant | **Not tested, and the sample is very small** (4 videos); no paired test was done |
| Allowed wording | "On the test set of the public amateur benchmark, bounce / hit F1 is 0.704 / 0.583, a point estimate above the baseline with the same inputs (0.621 / 0.459); the test set has only 4 videos and the difference was not tested for significance." |
| Forbidden wording | "Beats the baseline" without qualification; calling it "close to" or "comparable with" video models (E2E-Spot fine-tuned leave-one-out scores 0.846 / 0.941 and zero-shot 0.776 / 0.905, both clearly higher than ours) |
| Must also state | The new video event model has **not** been tested on this benchmark, because the benchmark does not publish its videos |

### 5b. The video event model on amateur video (measured 2026-12-02)

| Item | Content |
|---|---|
| Intended claim | "The hit / bounce model works on amateur video" |
| Evidence | `amevents/predictions/registry.json` (protocol `docs/amateur-event-protocol.md`; rules registered before predictions) |
| Measured | 13 amateur videos, 5201 frames, zero-shot: our 800MF model **never** reaches a foreground probability of 0.5 on any frame (maximum 0.48, below 0.03 on most videos); the official E2E-Spot model reaches 0.5 on only 2 events in total. Under the registered rule, recall is close to 0 for both models, and this does not depend on manual labels |
| Significant | Not applicable |
| Allowed wording | "The video event model was trained and evaluated only on professional broadcast footage; zero-shot on amateur phone video it produces almost no detections and is not yet usable." |
| Forbidden wording | Anything implying it works on amateur video; putting the E2E-Spot leaderboard score next to "works on amateur video" |

## 6. Comparison with SwingVision

| Item | Content |
|---|---|
| Intended claim | "More accurate than SwingVision" |
| Evidence | **None**. The same-court comparison has not been filmed yet (protocol `docs/swingvision-head-to-head.md`) |
| Compared with | SwingVision self-reports "97% of calls within 10 cm of the line"; ITF certification is not proof of accuracy; it publishes no F1 / mAP |
| Significant | Not tested |
| Allowed wording | "Not yet compared with SwingVision on the same court; the comparison protocol and scoring script are public." |
| Forbidden wording | Anything implying better than, equal to or close to SwingVision; putting our broadcast-data scores next to its self-reported 97% |

## 7. On-device speed

| Item | Content |
|---|---|
| Intended claim | "Runs in real time on a phone" |
| Evidence | `release/benchmarks/ballnet-coreml-performance.json` |
| Our result | Apple M4 (Mac Mini) Neural Engine, Core ML FP16: **median single model call 25.6 ms** (3 frames per call); **end to end over a whole video 51.3 ms per frame** (decode + inference + post-processing, 1080p / 30 fps video, frame-by-frame sliding window), i.e. 19.5 frames per second, 0.65× real time |
| Compared with | None. SwingVision runs in real time on iPhone; we have not measured on iPhone |
| Significant | Not applicable |
| Allowed wording | "On the Neural Engine of an M4 Mac, one model inference takes about 26 ms; with the frame-by-frame scheme used in the benchmark, a whole 1080p video is processed at about 19.5 frames per second." |
| Forbidden wording | "Real time"; "runs / runs in real time on a phone"; quoting 26 ms without the end-to-end figure; "calling once every 3 frames is enough for real time" (the accuracy of that scheme has not been measured) |

## 8. Overall statements

| Intended claim | Verdict |
|---|---|
| "The best tennis model" / "beats existing products across the board" | **Forbidden**. No item shows a statistically significant lead, and the SwingVision comparison has not been done |
| "An open, reproducible benchmark; every number has an interval and a denominator" | Allowed, provided the files in `release/benchmarks/` and the scoring scripts are published with the repository |
| "Training data: the TrackNet dataset and the E2E-Spot tennis data (professional broadcasts)" | Must be stated. The licences of both are unconfirmed, so this repository does not distribute weights trained on them |
