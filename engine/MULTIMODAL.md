# Offline multimodal contact review

The optional rankers suggest timestamps for a reviewer. They never edit the score, rallies, player records or coaching advice. Retain the usual visual results if the video lacks synchronized sound, or the recording is edited or discontinuous. Ranks are uncalibrated. The experimental module is separate from the production command.

## Replay at 30 Hz

```sh
python -m tennis_engine.multimodal blind.csv 640 360 --swing swing.json --audio obs.wav --offset 0.01613 --context
```

Input uses frame,x,y,confidence,hit,bounce CSV in capture pixels (empty positions for missing ball), and frame-aligned JSON with normalized upper-body relative motion (body), racket proximity/motion (racket) and player-to-ball proximity (near). See [the visual extractor](https://github.com/Gary-Lin08/cerebel-ios/tree/593eb2d/Tools/eval/SwingCue5). Supply synchronized PCM WAV with first audio sample PTS minus first video frame PTS in seconds. The example offset applies only to one measurement. Use repeated --cut frame arguments to isolate edited segments. Pooled features and temporal windows stop at known cuts. Candidates within six frames of a cut are dropped. Unknown cuts can produce spurious peaks.

The original 12-column ranker pools local onset strength, optional learned impact score, energy contrast, short flux, relative motion, racket cue, reach, path reversal, visibility, event scores and travel. It can retime supported contacts within three frames using the racket box. It cannot infer actual 3D contact or player identity. For the learned audio version replace --context with --audio-model and a local copy of audio_pop_logmel_large_20260512231349.pth from [tennis_cut](https://github.com/atkaiser/tennis_cut/tree/702bf46867305439851ebbbc535514dd06d725fb), SHA-256 9de51d252f55012243c7a114294d0d22dcc08810187a79a7200751f9173a522a. The external checkpoint is excluded. Without either option the original head zeroes the learned impact feature.

The second head (--context) uses standard acoustic flux and local energy without the learned audio checkpoint. It includes player, racket and trajectory features directly in a time-context model. For each column it also compares the center to the local baseline, change across the event, persistence and short peak shape. It does not shift peaks again. Context uses up to 12 neighboring pooled frames on each side. Both paths use surrounding frames and clip-specific normalization and run offline. Missing WAV raises a CLI error. Silent audio yields no review suggestions and status no_audio_keep_visual.

## Train and check

```sh
export PYTHONPATH=.
python scripts/fit_contact_fusion.py benchmarks/fusion-development.json /tmp/first.json
python scripts/fit_contact_fusion.py --context benchmarks/fusion-development.json /tmp/second.json
python -m pytest -q tests
```

The dataset has 48 earlier contact estimates from five source IDs. Some windows share players. Threshold selection uses leave-one-video-out folds, then re-fits on the same development sources. The context design followed inspection of the separate 16-video evaluation, so those results are exploratory for this head. See [paired results and per-frame evidence](https://github.com/Gary-Lin08/cerebel-ios/tree/codex/reels-coaching/Tools/eval/CourtLab5). Distant players, commentary, echoes, tennis bounces and cropped views require review. No third-party model is cleared for distribution by this experiment.
