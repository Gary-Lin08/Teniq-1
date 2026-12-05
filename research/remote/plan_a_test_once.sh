#!/bin/bash
# Runs on the GPU server, ONCE, and only if the validation gate registered in TODO.md on
# 2026-12-03 21:12 passed.  usage: ./plan_a_test_once.sh <variant tag: s25|flip|s25flip> <rule>
# Generates test-split probabilities for the ONE selected inference variant of the five-model
# spotter, scores it once, and runs the same paired comparisons as five_test_once.sh.
# This is the third scoring of the test split, so every paired report also carries the
# Bonferroni interval (98.33%) next to the 95% one.
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
TAG=$1; RULE=$2
case "$TAG" in s25) STRIDE=25; FLIP="";; flip) STRIDE=50; FLIP=--flip-average;; s25flip) STRIDE=25; FLIP=--flip-average;; *) echo "bad variant"; exit 2;; esac
case "$RULE" in raw|nms1|nms2|snms1|snms2|snms3) ;; *) echo "bad rule"; exit 2;; esac
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/tspot-labels-28; ALIGN=/root/autodl-tmp/align; O=$R/tspot-plan-a
MODELS="tspot-final-800 tspot-final-400 tspot-final-800-s1 tspot-final-800-s2 tspot-final-800-s3"
[ -f $O/VAL_DONE ] || { echo "validation not finished"; exit 1; }
[ -e $O/TEST_STARTED ] && { echo "already started once; refusing to run again"; exit 1; }
echo "$(date) variant=$TAG rule=$RULE" > $O/TEST_STARTED
touch /root/autodl-tmp/KEEP_ON; trap 'rm -f /root/autodl-tmp/KEEP_ON' EXIT

for m in $MODELS; do
  ( python -m tspot.evaluate --checkpoint $R/$m/best.pt --labels $L --clips /root/autodl-tmp/data/spot_clips --split test \
      --output $R/$m/eval-test-$TAG --done-records spot_done --offsets $ALIGN/offsets-28.json --length 100 --stride $STRIDE \
      --batch-size 4 --workers 4 $FLIP > $R/$m/eval-test-$TAG.log 2>&1 && date > $R/$m/eval-test-$TAG/DONE ) &
done
wait
for m in $MODELS; do [ -f $R/$m/eval-test-$TAG/DONE ] || { date > $O/TEST_FAILED; exit 1; }; done

RUNS=$(for m in $MODELS; do printf '%s ' $R/$m/eval-test-$TAG; done)
python -m tspot.postprocess --labels $L/test.json --classes $L/class.txt --rules $RULE --runs $RUNS \
  --out $O/test-$TAG-$RULE.json > $O/test-$TAG-$RULE.log 2>&1 || { date > $O/TEST_FAILED; exit 1; }
for ref in e2espot:$ALIGN/aligned-test.recall.json.gz tdeed-big:$R/tdeed/Tennis_big-test.recall.json.gz \
           tdeed-small:$R/tdeed/Tennis_small-test.recall.json.gz adaspot-big:$R/adaspot/Tennis_big-test.recall.json.gz; do
  name=${ref%%:*}; file=${ref#*:}
  python -m tspot.paired --runs $RUNS --reference $file --labels $L/test.json --classes $L/class.txt \
    --rule $RULE --reference-rule snms2 --replicates 10000 --seed 20261203 --workers 24 --extra-level 0.9833 \
    --out $O/test-paired-$name-10k.json > $O/test-paired-$name-10k.log 2>&1 || { date > $O/TEST_FAILED; exit 1; }
  python -m tspot.paired --runs $RUNS --reference $file --labels $L/test.json --classes $L/class.txt \
    --rule nms1 --reference-rule nms1 --replicates 10000 --seed 20261203 --workers 24 --extra-level 0.9833 \
    --out $O/test-paired-$name-nms1-10k.json > $O/test-paired-$name-nms1-10k.log 2>&1 || { date > $O/TEST_FAILED; exit 1; }
done
(cd $R && sha256sum tspot-final-800-s3/best.pt tspot-final-800-s2/best.pt tspot-final-800-s1/best.pt tspot-final-800/best.pt tspot-final-400/best.pt) > $O/checkpoints.sha256
date > $O/TEST_DONE
