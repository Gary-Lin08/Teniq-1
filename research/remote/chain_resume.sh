#!/bin/bash
# Runs on the GPU server.  Continues remote/chain_final.sh after the first instance was powered
# off mid-run (account balance, 2026-12-02): the 800MF final run was already complete; the 400MF
# final run stopped after epoch 6 and is resumed from its last epoch checkpoint (which stores the
# optimiser, schedule and RNG state) with the same arguments.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
RUNS=/root/autodl-tmp/runs; ALIGN=/root/autodl-tmp/align
N=tspot-final-400; B=regnet_y_400mf
if [ ! -f $RUNS/$N/DONE ]; then
  python -m tspot.train --backbone $B --temporal gate --weights weights/$B.pth \
    --labels /root/autodl-tmp/tspot-labels-28 --clips /root/autodl-tmp/data/spot_clips --done-records spot_done \
    --offsets $ALIGN/offsets-28.json --count-cache $RUNS/tspot-cache/frame-counts --output $RUNS/$N \
    --length 100 --stride 50 --epochs 50 --warmup-epochs 3 --samples-per-epoch 5000 --batch-size 8 --eval-batch-size 8 \
    --workers 20 --val-every 5 --mixup --no-test --resume $RUNS/$N/last.pt >> $RUNS/$N.log 2>&1 && date > $RUNS/$N/DONE
fi
[ -f $RUNS/$N/DONE ] || { date > $RUNS/CHAIN_FAILED; exit 1; }
rm -f $RUNS/$N/epoch-00[0-3]?.pt
date > $RUNS/CHAIN_DONE
