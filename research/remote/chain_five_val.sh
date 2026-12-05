#!/bin/bash
# Runs on the GPU server.  Once seed 3's per-frame probabilities exist, score the five-model average
# on the VALIDATION split only, under the same six post-processing rules (pre-registered in TODO.md,
# 2026-12-03 02:56).  Never reads the test split: whether the test split is scored at all is decided
# afterwards from this file (five-model val mAP@1 must exceed the two-model 0.98838795).
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/tspot-labels-28; O=$R/tspot-final-ens
until [ -f $R/tspot-final-800-s3/EVAL_DONE ] || [ -f $R/tspot-final-800-s3.FAILED ]; do sleep 60; done
[ -f $R/tspot-final-800-s3/EVAL_DONE ] || { date > $O/VAL5_FAILED; exit 1; }
python -m tspot.postprocess --labels $L/val.json --classes $L/class.txt --out $O/val-5models.json \
  --runs $R/tspot-final-800/eval-val $R/tspot-final-400/eval-val $R/tspot-final-800-s1/eval-val \
         $R/tspot-final-800-s2/eval-val $R/tspot-final-800-s3/eval-val > $O/val-5models.log 2>&1 \
  && date > $O/VAL5_DONE || date > $O/VAL5_FAILED
# single-model validation numbers for the two newest seeds (reporting only, not used for any choice)
for s in 2 3; do
  python -m tspot.postprocess --labels $L/val.json --classes $L/class.txt --out $O/val-s$s-single.json \
    --runs $R/tspot-final-800-s$s/eval-val > $O/val-s$s-single.log 2>&1
done
