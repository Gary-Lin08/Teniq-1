#!/bin/bash
# Runs on the GPU server once the hr1024 ball run exits: score it, then calibrate frame offsets
# on every match uploaded so far and re-check the authors' released model on corrected frames.
export PATH=/root/miniconda3/bin:$PATH MPLBACKEND=Agg HF_ENDPOINT=https://hf-mirror.com OMP_NUM_THREADS=4
cd /root/autodl-tmp/tennis
while ps -eo args | grep -q "^python -m ballnet.train.*hr1024"; do sleep 20; done
R=/root/autodl-tmp/runs/hr1024
if [ -f $R/peaks.json ]; then
  python bench/track_hysteresis.py --peaks $R/peaks.json --data /root/autodl-tmp/data/Dataset --out $R/bench-hysteresis.json > $R/bench.log 2>&1
  python -m bench.ball_report --peaks $R/peaks.json --data /root/autodl-tmp/data/Dataset --out $R/ball-report.json > $R/ball-report.log 2>&1
fi
date > $R/SCORED
ALIGN=/root/autodl-tmp/align; KIT=$PWD/spotkit; LABELS=$KIT/spot_compat/data/tennis; MODEL=$KIT/checkpoints/tennis_rny002gsm_gru_rgb
rm -f $ALIGN/PASS1_DONE $ALIGN/PASS2_DONE
./align_pass.sh > $ALIGN/pass1.log 2>&1
python -m spotalign.estimate --predictions $ALIGN/zero-train.recall.json.gz $ALIGN/zero-val.recall.json.gz $ALIGN/zero-test.recall.json.gz \
  --labels $LABELS/train.json $LABELS/val.json $LABELS/test.json --anchors $ALIGN/anchors.json \
  --penalty 12 --min-clips 8 --confidence .5 --output $ALIGN/calibration > $ALIGN/estimate.log 2>&1
if [ -f $ALIGN/calibration/offsets.json ]; then
  python -m spotalign.unpack --clips /root/autodl-tmp/data/spot_clips --done-records $PWD/spot_done \
    --labels $LABELS/val.json $LABELS/test.json --offsets $ALIGN/calibration/offsets.json \
    --output $ALIGN/frames-aligned --workers 6 --quality 88 > $ALIGN/unpack-aligned.log 2>&1
  cd $KIT/spot_compat
  for split in val test; do
    python test_e2e.py $MODEL $ALIGN/frames-aligned --split $split --dataset tennis --autocast_dtype fp32 --save_as $ALIGN/aligned-$split > $ALIGN/aligned-$split.log 2>&1
    for kind in zero aligned; do
      python eval.py $ALIGN/$kind-$split.recall.json.gz -d tennis -s $split -t 0 1 2 4 2>&1 | grep -E "^mAP" | sed "s/^/$kind $split (first line no-NMS, second NMS) /"
    done
  done > $ALIGN/compare.txt 2>&1
fi
date > $ALIGN/PASS2_DONE
