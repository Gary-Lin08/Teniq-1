# Research: training and evaluation behind the next models

Code, evaluation protocols and results for a new ball tracker and a video hit/bounce spotter, kept
apart from the engine package so that nothing here affects `engine/` or its CI. **No model weights
and no data are in this folder.** The training data are the TrackNet tennis dataset and professional
broadcast footage; neither licence is confirmed, so weights trained on them are not distributed.

## Layout

| Folder | Content |
|---|---|
| `ballnet/`, `ballplus/` | Ball tracker (light HRNet, 1.48 M parameters): model, training, inference, tracking, heat-map ensembling |
| `tspot/`, `spotalign/` | Video hit/bounce spotter (RegNet-Y + Gate-Shift + BiGRU), post-processing rules, paired bootstrap, frame-offset calibration for re-fetched broadcast clips |
| `bench/` | Scoring under the WASB tennis protocol, paired comparison with the WASB authors' weights, re-run drivers for the T-DEED and AdaSpot authors' checkpoints (`bench/rerun/`), a read-only reproduction of the engine's ball-coordinate offset (`bench/handoff/half_pixel_repro.py`) |
| `cml/` | Core ML conversion and timing of the ball tracker |
| `ballreview/`, `amevents/`, `h2h/` | Amateur ball review tool and scorer, amateur event evaluation inputs and the frozen-prediction registry, head-to-head labelling and scoring tools |
| `eventmodel/` | Trajectory + pose event model |
| `remote/` | The job scripts that ran on the rented GPU, kept as a record of what was run |
| `docs/` | `claims.md` (what each result does and does not support), `handoff-teniq.md` (integration spec), evaluation protocols |
| `release/benchmarks/` | One JSON per result: counts, intervals, bootstrap unit, checkpoint hashes |
| `results-raw/` | The raw result files those JSONs were built from |

## Results in one paragraph

`docs/claims.md` is the authority; every statement elsewhere has to match it. As of 2026-12-03:
the ball tracker scores F1 96.2 % on the TrackNet test games against 95.6 % for the WASB authors'
weights on the same clips, a paired difference of +0.64 whose 95 % interval [-0.09, +1.41]
includes zero, so it is on par with, not ahead of, the strongest published model (a pre-registered three-seed ensemble did not change that: +0.34, [-0.54, +1.21]). The video spotter
(since 2026-12-03 a pre-registered five-model ensemble) scores mAP@1 97.20 on the E2E-Spot tennis test split **on our own copies of the videos**: significantly
above the re-run E2E-Spot checkpoint (96.02; +1.18, [+0.99, +1.38]) and the re-run T-DEED
checkpoint (96.87; +0.33, [+0.15, +0.52]), and on par with the re-run AdaSpot checkpoint (97.05; +0.15,
[-0.01, +0.34]); AdaSpot is significantly higher at exact-frame tolerance, so no state-of-the-art claim is made. These numbers are not comparable with numbers printed
in papers, because the same published model loses about a point on our copies. On amateur phone
video both video spotters produce essentially no detections without fine-tuning. Some results are
still pending and carry no numbers yet.

## Third-party code

T-DEED (GPL-3.0), AdaSpot, WASB-SBDT and E2E-Spot were run unmodified for evaluation and are
referenced by commit; none of their code is included. `tspot/metric.py` ports the E2E-Spot
reference metric under BSD-3 (`tspot/LICENSE.reference`); `ballplus/WASB-LICENSE.md` covers the
WASB-derived scoring convention.

## Tests

Run from this folder (Python 3.11+, PyTorch, OpenCV, NumPy):

```sh
python -m unittest discover -s tspot/tests -t .
PYTHONPATH=. python -m unittest discover -s ballnet/tests
python -m unittest ballplus.test_ballplus
PYTHONPATH=. python -m unittest discover -s h2h/tests
PYTHONPATH=. python -m unittest discover -s spotalign/tests
```

Scripts under `remote/` and `bench/*.sh` contain the GPU server's directory layout; they document
what ran and are not portable entry points.
