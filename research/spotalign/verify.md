# Server alignment verification

Run on the GPU server from the uploaded workspace root, with the existing
spotkit server environment and released checkpoint already installed. These
commands perform inference only. They have not been run on this laptop.
All three label splits are deliberately used for alignment calibration. Their
subsequent mAP values are alignment diagnostics, not blind test estimates.

## Protocol and estimator

A label frame f reads physical margin-clip frame `min(margin,start)+f+offset`.
Negative offsets sample earlier. Offsets JSON contains half-open ranges of clip
start frames; `to_start: null` means no upper bound. A transition is localized
between the previous observed clip start and the new segment's first start,
not to an exact source-video frame. It assumes no transition within a point.

The histogram counts each annotation's nearest confident local maximum of the
same class within +/-3 (ties: higher score, then earlier frame). Local maxima
use adjacent frames; all equal plateau maxima survive. Events without a match
are excluded; a missing prediction clip has zero evidence, not a zero error.
The model is a smoothed categorical residual distribution learned from known
zero-offset segments. For offset o it evaluates `p(d+o)`, conditioned on d in
[-3,3]. The dynamic program maximizes total log likelihood minus a fixed
penalty per change, with fewer segments winning ties. Every segment needs at
least N informative clips and N clips individually preferring its state over
all candidate states (ties count). Default states are 0,-1,1,-2,2,-3,3, default
N=8, penalty=12 log-likelihood units. This is regularized model selection, not
an unpenalized search for the fewest segments. Clips are the support unit;
within-clip events are not independent replicate clips.

`support` reports events, informative/supporting clip counts, likelihood, and
the gain over the next constant offset. `diagnostics.json` records each
change's unpenalized gain against the best single offset for its two adjacent
segments and gain after penalty. Fewer than N supporting clips leaves the
match at offset zero with `insufficient_evidence=true`; this is a refusal to
calibrate, not confirmation of alignment. Review these flags before use.

Integer shift and model bias cannot be identified independently without a
reference. The anchor below uses the problem's measured unshifted portion of
the first match; confirm this measurement is the intended reference. Without
`--anchors`, the estimator assumes chronological blocks of N informative clips
whose mean d has absolute value <=0.4 are unshifted. Automatic anchors are
explicitly marked assumed, and calibration refuses to run if none qualify.
Do not tune penalty, confidence, anchors or symmetry thresholds after examining
post-offset mAP. Bias stability across matches/classes is an assumption.

## Exact commands

Use the same checkpoint, precision, confidence, NMS, source clips, quality and
all other inference settings on both passes. This example uses the released
small model. Repeat independently for the large model if required.

```bash
export WORKSPACE="$(pwd)"
export PYTHON=python
export KIT="$WORKSPACE/spotkit"
export LABELS="$KIT/spot_compat/data/tennis"
export CLIPS="$WORKSPACE/data/spot_clips"
export DONE="$WORKSPACE/data/spot_done"
export MODEL="$KIT/checkpoints/tennis_rny002gsm_gru_rgb"
export ALIGN="$WORKSPACE/spotalign/server-results"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$ALIGN"

# Estimate JPEG storage first. Override --bytes-per-frame with a pilot mean.
# No decode, output directory creation, or full clip-tree traversal occurs here.
"$PYTHON" -m spotalign.unpack --clips "$CLIPS" --done-records "$DONE" \
  --labels "$LABELS/train.json" "$LABELS/val.json" "$LABELS/test.json" \
  --output "$ALIGN/frames-zero" --dry-run --bytes-per-frame 20000

# Pass one: offset zero still strips the leading/trailing margins.
"$PYTHON" -m spotalign.unpack --clips "$CLIPS" --done-records "$DONE" \
  --labels "$LABELS/train.json" "$LABELS/val.json" "$LABELS/test.json" \
  --output "$ALIGN/frames-zero" --workers 2 --quality 88

# test_e2e resolves data/tennis relative to its cwd. Run the licensed spotkit
# compatibility copy, never scripts directly under third_party/ or data/.
(
  cd "$KIT/spot_compat"
  for split in train val test; do
    "$PYTHON" -c 'import torch,runpy; torch.set_num_threads(2); runpy.run_path("test_e2e.py",run_name="__main__")' \
      "$MODEL" "$ALIGN/frames-zero" --split "$split" --dataset tennis \
      --autocast_dtype fp32 --save_as "$ALIGN/zero-$split"
  done
)

cat > "$ALIGN/anchors.json" <<'JSON'
{
  "usopen_2015_mens_final_federer_djokovic": [
    {"from_start": 0, "to_start": 145000}
  ]
}
JSON

"$PYTHON" -m spotalign.estimate \
  --predictions "$ALIGN/zero-train.recall.json.gz" "$ALIGN/zero-val.recall.json.gz" "$ALIGN/zero-test.recall.json.gz" \
  --labels "$LABELS/train.json" "$LABELS/val.json" "$LABELS/test.json" \
  --anchors "$ALIGN/anchors.json" --confidence 0.5 --penalty 12 --min-clips 8 \
  --output "$ALIGN/calibration"
cat "$ALIGN/calibration/report.txt"

# Review clips.csv, offsets.json and diagnostics.json, including insufficient
# evidence flags, change gains and anchor IDs, before interpreting calibration.
"$PYTHON" -m spotalign.unpack --clips "$CLIPS" --done-records "$DONE" \
  --labels "$LABELS/train.json" "$LABELS/val.json" "$LABELS/test.json" \
  --offsets "$ALIGN/calibration/offsets.json" \
  --output "$ALIGN/frames-aligned" --workers 2 --quality 88

(
  cd "$KIT/spot_compat"
  for split in train val test; do
    "$PYTHON" -c 'import torch,runpy; torch.set_num_threads(2); runpy.run_path("test_e2e.py",run_name="__main__")' \
      "$MODEL" "$ALIGN/frames-aligned" --split "$split" --dataset tennis \
      --autocast_dtype fp32 --save_as "$ALIGN/aligned-$split"
  done
)

for split in train val test; do
  for pass in zero aligned; do
    "$PYTHON" "$KIT/check_alignment.py" "$ALIGN/$pass-$split.recall.json.gz" \
      --labels "$LABELS/$split.json" --output "$ALIGN/$pass-$split.curve.json"
    "$PYTHON" "$KIT/check_alignment.py" "$ALIGN/$pass-$split.recall.json.gz" \
      --labels "$LABELS/$split.json" --nms-window 1 \
      --output "$ALIGN/$pass-$split.nms1.curve.json"
  done
 done
```

The unpacker exits nonzero if any clip fails. Check `summary.json` as well. A
resume always decodes to EOF and validates JPEG readability; changing offsets,
quality or source stat regenerates that clip. Do not run simultaneous exports
to the same output directory. The disk estimate is a declared size heuristic,
not measured compression; staging can temporarily consume one extra clip per
worker. Missing done records preserve legacy behavior and a margin source will
then fail its decoded count check. Wrong/incomplete done counts are refused.

## Acceptance rule, fixed before running

On each evaluated split, with identical settings, unshifted mAP@1 of the
aligned predictions must strictly exceed the zero-offset baseline. The aligned
mAP@1 shift curve must have a unique maximum at shift 0, decrease monotonically
on each side, and have symmetric fall-off: for each distance 1,2,3, the absolute
difference between mAP@1 at -distance and +distance must be <=0.5 percentage
points. This 0.5-point tolerance is a predeclared operational criterion, not a
measured noise bound. Report raw and NMS=1 curves separately; require the raw
rule, with NMS as a robustness diagnostic. Also inspect mAP@0 and per-match
curves for concealed opposing slips. Failure of any raw condition means the
calibration is not accepted; retain both artifacts and investigate rather than
choosing a favorable shift after the fact.

The following implements the raw rule without rounding:

```bash
"$PYTHON" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['ALIGN'])
passed = True
for split in ('train', 'val', 'test'):
    baseline = json.loads((root/f'zero-{split}.curve.json').read_text())
    aligned = json.loads((root/f'aligned-{split}.curve.json').read_text())
    before = {r['shift']:r['mAP@1'] for r in baseline['rows']}
    after = {r['shift']:r['mAP@1'] for r in aligned['rows']}
    gain = after[0] > before[0]
    peak = aligned['peak_shifts']['mAP@1'] == [0]
    falloff = all(after[side*d] >= after[side*(d+1)] for side in (-1,1) for d in range(3))
    symmetry = all(abs(after[-d]-after[d]) <= .5 for d in (1,2,3))
    ok = gain and peak and falloff and symmetry
    passed &= ok
    print(split, dict(accepted=ok, mAP1_zero=before[0], mAP1_aligned=after[0],
                      gain=gain, peak_zero=peak, monotonic=falloff, symmetric=symmetry))
raise SystemExit(0 if passed else 1)
PY
```

## Direct tspot reads

```python
from tspot.data import TennisDataset
aligned = TennisDataset('spotkit/spot_compat/data/tennis/train.json',
                        'data/spot_clips', classes, done_records='data/spot_done',
                        offsets='spotalign/server-results/calibration/offsets.json')
```

`ClipReader` accepts the same optional keywords. Labels, supervision and window
padding remain on the label timeline; margins never become extra labelled
frames. Omitting margin information retains legacy exact-count behavior.
Training/evaluation CLI flags are outside this assignment; callers must pass
these dataset keywords when constructing their datasets.
