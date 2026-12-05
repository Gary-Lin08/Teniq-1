#!/bin/bash
# Runs on the GPU server once every clip of all 28 matches is uploaded and spot_done/ is synced.
# 1) keep the 14-match calibration outputs, 2) calibrate frame offsets on all 28 matches,
# 3) re-score the authors' released model on the aligned val and test frames (per match too),
# 4) write the label folder and offsets the final tspot training reads.
export PATH=/root/miniconda3/bin:$PATH MPLBACKEND=Agg OMP_NUM_THREADS=4
cd /root/autodl-tmp/tennis
KIT=$PWD/spotkit; LABELS=$KIT/spot_compat/data/tennis; ALIGN=/root/autodl-tmp/align
MODEL=$KIT/checkpoints/tennis_rny002gsm_gru_rgb
mkdir -p $ALIGN/run14
mv $ALIGN/zero-* $ALIGN/aligned-* $ALIGN/compare.txt $ALIGN/calibration $ALIGN/estimate.log $ALIGN/pass1.log \
   $ALIGN/unpack-aligned.log $ALIGN/hd-test* $ALIGN/eval1080.log $ALIGN/run14/ 2>/dev/null
rm -rf $ALIGN/frames-1080 $ALIGN/frames-aligned $ALIGN/PASS1_DONE $ALIGN/PASS2_DONE $ALIGN/HD_DONE
./align_pass.sh > $ALIGN/pass1.log 2>&1
python -m spotalign.estimate --predictions $ALIGN/zero-train.recall.json.gz $ALIGN/zero-val.recall.json.gz $ALIGN/zero-test.recall.json.gz \
  --labels $LABELS/train.json $LABELS/val.json $LABELS/test.json --anchors $ALIGN/anchors.json \
  --penalty 12 --min-clips 8 --confidence .5 --output $ALIGN/calibration > $ALIGN/estimate.log 2>&1
[ -f $ALIGN/calibration/offsets.json ] || { echo "calibration failed" > $ALIGN/ALL28_FAILED; exit 1; }
cp $ALIGN/calibration/offsets.json $ALIGN/offsets-28.json
mkdir -p /root/autodl-tmp/tspot-labels-28
cp $LABELS/train.json $LABELS/val.json $LABELS/test.json $LABELS/class.txt /root/autodl-tmp/tspot-labels-28/
date > $ALIGN/OFFSETS28_DONE
rm -rf $ALIGN/frames-zero   # the disk cannot hold both frame sets
python -m spotalign.unpack --clips /root/autodl-tmp/data/spot_clips --done-records $PWD/spot_done \
  --labels $LABELS/val.json $LABELS/test.json --offsets $ALIGN/offsets-28.json \
  --output $ALIGN/frames-aligned --workers 6 --quality 88 > $ALIGN/unpack-aligned.log 2>&1
cd $KIT/spot_compat
for split in val test; do
  python test_e2e.py $MODEL $ALIGN/frames-aligned --split $split --dataset tennis --autocast_dtype fp32 --save_as $ALIGN/aligned-$split > $ALIGN/aligned-$split.log 2>&1
  for kind in zero aligned; do
    python eval.py $ALIGN/$kind-$split.recall.json.gz -d tennis -s $split -t 0 1 2 4 2>&1 | grep -E "^mAP" | sed "s/^/$kind $split (first line no-NMS, second NMS) /"
  done
done > $ALIGN/compare.txt 2>&1
cd /root/autodl-tmp/tennis
python - > $ALIGN/permatch.txt 2>&1 <<PY
import json, gzip, sys, subprocess, tempfile
A = "$ALIGN"; L = "$LABELS"
for split in ("val", "test"):
    labels = json.load(open(f"{L}/{split}.json"))
    for kind in ("zero", "aligned"):
        pred = json.load(gzip.open(f"{A}/{kind}-{split}.recall.json.gz"))
        for m in sorted({x["video"].rsplit("_", 2)[0] for x in labels}):
            d = tempfile.mkdtemp()
            json.dump([x for x in labels if x["video"].startswith(m)], open(f"{d}/l.json", "w"))
            with gzip.open(f"{d}/p.json.gz", "wt") as f:
                json.dump([x for x in pred if x["video"].startswith(m)], f)
            out = subprocess.run([sys.executable, "spotkit/check_alignment.py", f"{d}/p.json.gz", "--labels", f"{d}/l.json",
                                  "--tolerances", "0", "1", "2", "4", "--nms-window", "1"], capture_output=True, text=True)
            row = [l for l in out.stdout.splitlines() if l.startswith("0\t")]
            print(split, kind, m, row[0] if row else out.stderr[-200:])
PY
date > $ALIGN/ALL28_DONE
