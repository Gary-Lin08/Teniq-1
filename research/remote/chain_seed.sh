#!/bin/bash
# Runs on a GPU server.  One more 800MF spotter that differs from tspot-final-800 only in the random
# seed (pre-registered in TODO.md, 2026-12-03 02:56), then its per-frame probabilities on val and test.
# Usage: chain_seed.sh SEED [FILE_TO_WAIT_FOR]
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
SEED=$1; RUNS=/root/autodl-tmp/runs; ALIGN=/root/autodl-tmp/align; L=/root/autodl-tmp/tspot-labels-28; N=tspot-final-800-s$SEED
[ -n "$2" ] && until [ -f "$2" ]; do sleep 60; done
if [ ! -f $RUNS/$N/DONE ]; then
  python -m tspot.train --backbone regnet_y_800mf --temporal gate --weights weights/regnet_y_800mf.pth \
    --labels $L --clips /root/autodl-tmp/data/spot_clips --done-records spot_done \
    --offsets $ALIGN/offsets-28.json --count-cache $RUNS/tspot-cache/frame-counts --output $RUNS/$N \
    --length 100 --stride 50 --epochs 50 --warmup-epochs 3 --samples-per-epoch 5000 --batch-size 8 --eval-batch-size 8 \
    --workers 20 --val-every 5 --mixup --no-test --seed $SEED > $RUNS/$N.log 2>&1 && date > $RUNS/$N/DONE
fi
[ -f $RUNS/$N/DONE ] || { date > $RUNS/$N.FAILED; exit 1; }
rm -f $RUNS/$N/epoch-00[0-3]?.pt
for split in val test; do
  python -m tspot.evaluate --checkpoint $RUNS/$N/best.pt --labels $L --clips /root/autodl-tmp/data/spot_clips --split $split \
    --output $RUNS/$N/eval-$split --done-records spot_done --offsets $ALIGN/offsets-28.json --length 100 --stride 50 \
    --batch-size 4 --workers 8 > $RUNS/$N/eval-$split.log 2>&1
done
date > $RUNS/$N/EVAL_DONE
