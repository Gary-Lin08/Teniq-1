#!/bin/bash
# Runs on the GPU server.  Plan A, pre-registered in TODO.md on 2026-12-03 21:12: inference-only
# variants of the five-model spotter, compared on the VALIDATION split only.
#   V0 stride 50, no mirror (current system; scores already exist in eval-val)
#   V1 stride 25            V2 stride 50 + mirror average            V3 stride 25 + mirror average
# Nothing here reads or writes anything of the test split.  Whether the test split is scored is
# decided from val-A-summary.json by the registered gate.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/tspot-labels-28; ALIGN=/root/autodl-tmp/align; O=$R/tspot-plan-a
MODELS="tspot-final-800 tspot-final-400 tspot-final-800-s1 tspot-final-800-s2 tspot-final-800-s3"
mkdir -p $O; date > $O/STARTED
touch /root/autodl-tmp/KEEP_ON; trap 'rm -f /root/autodl-tmp/KEEP_ON' EXIT

run_eval() {  # model, tag, stride, extra flag
  [ -f $R/$1/eval-val-$2/DONE ] && return 0
  python -m tspot.evaluate --checkpoint $R/$1/best.pt --labels $L --clips /root/autodl-tmp/data/spot_clips --split val \
    --output $R/$1/eval-val-$2 --done-records spot_done --offsets $ALIGN/offsets-28.json --length 100 --stride $3 \
    --batch-size 4 --workers 7 $4 > $R/$1/eval-val-$2.log 2>&1 && date > $R/$1/eval-val-$2/DONE
}
for m in $MODELS; do
  run_eval $m s25 25 "" &
  run_eval $m flip 50 --flip-average &
  run_eval $m s25flip 25 --flip-average &
  wait
  for tag in s25 flip s25flip; do [ -f $R/$m/eval-val-$tag/DONE ] || { date > $O/FAILED; exit 1; }; done
done

runs_of() { for m in $MODELS; do printf '%s ' $R/$m/eval-val$1; done; }
python -m tspot.postprocess --labels $L/val.json --classes $L/class.txt --runs $(runs_of "") \
  --out $O/val-V0.json --dump-events $O/val-V0.events.json.gz > $O/val-V0.log 2>&1 || { date > $O/FAILED; exit 1; }
for v in V1:-s25 V2:-flip V3:-s25flip; do
  name=${v%%:*}; suffix=${v#*:}
  python -m tspot.postprocess --labels $L/val.json --classes $L/class.txt --runs $(runs_of $suffix) \
    --out $O/val-$name.json > $O/val-$name.log 2>&1 || { date > $O/FAILED; exit 1; }
  # rule for this variant: highest validation mAP@1, ties by mAP@2, then the simpler rule
  rule=$(python - <<EOF
import json
rules = json.load(open("$O/val-$name.json"))["rules"]
order = ["raw", "nms1", "nms2", "snms1", "snms2", "snms3"]
print(sorted(rules, key=lambda r: (-rules[r]["mAP@1"], -rules[r]["mAP@2"], order.index(r)))[0])
EOF
)
  echo $rule > $O/val-$name.rule
  python -m tspot.paired --runs $(runs_of $suffix) --reference $O/val-V0.events.json.gz --labels $L/val.json \
    --classes $L/class.txt --rule $rule --reference-rule snms1 --replicates 10000 --seed 20261203 --workers 24 \
    --out $O/val-paired-$name-vs-V0.json > $O/val-paired-$name-vs-V0.log 2>&1 || { date > $O/FAILED; exit 1; }
done
date > $O/VAL_DONE
