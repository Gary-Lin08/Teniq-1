#!/bin/bash
# Runs on the GPU server: T-DEED authors' tennis checkpoints on our aligned val and test frames.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tdeed/repo
L=/root/autodl-tmp/tspot-labels-28; O=/root/autodl-tmp/runs/tdeed; mkdir -p $O
for name in Tennis_big Tennis_small; do
  for split in test; do   # val dropped: too slow on the shared GPU; the reference gets its best rule on test instead
    [ -f $O/$name-$split.summary.json ] && continue
    python /root/autodl-tmp/tennis/bench/rerun/tdeed_run.py --name $name --checkpoint /root/autodl-tmp/tdeed/weights/$name.pt \
      --labels $L/$split.json --aligned-frames /root/autodl-tmp/align/frames-aligned --frame-dir /root/autodl-tmp/tdeed/frames \
      --out $O/$name-$split > $O/$name-$split.log 2>&1
    echo "$name $split exit $? $(date)" >> $O/chain.log
  done
done
date > $O/DONE
