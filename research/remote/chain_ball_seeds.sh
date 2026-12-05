#!/bin/bash
# Runs on the GPU server after the video-spotter chain (remote/chain_final.sh) has finished.
#
# Pre-registered on 2026-12-02 before any of it was run (see TODO.md):
#   system  = heat-map average of three hr768 ball trackers that differ only in the random seed
#             (seed 0 = the existing runs/hr768, plus seeds 1 and 2 trained here with the same command),
#             fused by ballplus.ensemble_heatmaps with its default settings, then the unchanged
#             hysteresis tracker (constants in ballnet/tracking.py);
#   test    = scored once on games 8-10 and compared with the WASB authors' weights by the paired
#             clip-level bootstrap in bench/paired_wasb.py.
# Whatever the outcome, it is reported; no further variants are tried on these test games.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
RUNS=/root/autodl-tmp/runs; DATA=/root/autodl-tmp/data/Dataset
until [ -f $RUNS/CHAIN_DONE ]; do sleep 60; done
for seed in 1 2; do
  R=$RUNS/hr768-s$seed; mkdir -p $R
  [ -f $R/final.pt ] || python -m ballnet.train --data $DATA --out $R --size 768 432 --batch 12 --seed $seed > $R/stdout.log 2>&1
done
E=$RUNS/ens768x3; mkdir -p $E
python -m ballplus.ensemble_heatmaps --checkpoints $RUNS/hr768/final.pt $RUNS/hr768-s1/final.pt $RUNS/hr768-s2/final.pt \
  --data $DATA --out $E/peaks.json --workers 8 > $E/ensemble.log 2>&1
python bench/track_hysteresis.py --peaks $E/peaks.json --data $DATA --out $E/bench-hysteresis.json > $E/bench.log 2>&1
python -m bench.ball_report --peaks $E/peaks.json --data $DATA --out $E/ball-report.json > $E/ball-report.log 2>&1
python bench/paired_wasb.py --peaks $E/peaks.json --wasb $RUNS/wasb-official/step1.jsonl --data $DATA \
  --out $RUNS/wasb-official/paired-ens768x3.json > $E/paired.log 2>&1
date > $RUNS/BALL_SEEDS_DONE
