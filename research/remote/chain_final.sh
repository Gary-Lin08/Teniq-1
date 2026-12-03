#!/bin/bash
# Runs on the GPU server, unattended.
# 1) wait until every clip is uploaded (flag file), 2) calibrate all 28 matches and re-score the
# authors' model, 3) when the preliminary run has ended, train the final video spotters on all
# 28 matches (same sample budget as the E2E-Spot paper: 50 epochs x 5000 clips of 100 frames).
# Checkpoints are selected on the validation split; the test split is NOT scored here.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
ALIGN=/root/autodl-tmp/align; RUNS=/root/autodl-tmp/runs
until [ -f /root/autodl-tmp/CLIPS_COMPLETE ]; do sleep 30; done
[ -f $ALIGN/OFFSETS28_DONE ] || ./after_all28.sh > $ALIGN/after_all28.log 2>&1 &
until [ -f $ALIGN/OFFSETS28_DONE ] || [ -f $ALIGN/ALL28_FAILED ]; do sleep 30; done
[ -f $ALIGN/ALL28_FAILED ] && exit 1
while ps -eo args | grep -q "^python -m tspot.train"; do sleep 30; done
train() {  # name backbone
  [ -f $RUNS/$1/DONE ] && return
  python -m tspot.train --backbone $2 --temporal gate --weights weights/$2.pth \
    --labels /root/autodl-tmp/tspot-labels-28 --clips /root/autodl-tmp/data/spot_clips --done-records spot_done \
    --offsets $ALIGN/offsets-28.json --count-cache $RUNS/tspot-cache/frame-counts --output $RUNS/$1 \
    --length 100 --stride 50 --epochs 50 --warmup-epochs 3 --samples-per-epoch 5000 --batch-size 8 --eval-batch-size 8 \
    --workers 20 --val-every 5 --mixup --no-test > $RUNS/$1.log 2>&1 && date > $RUNS/$1/DONE
  rm -f $RUNS/$1/epoch-00[0-3]?.pt   # keep the last ten epoch checkpoints, best.pt and last.pt
}
train tspot-final-800 regnet_y_800mf
train tspot-final-400 regnet_y_400mf
date > $RUNS/CHAIN_DONE
