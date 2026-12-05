#!/bin/bash
# Runs on the GPU server, ONCE.  Pre-registered in TODO.md (2026-12-03 02:56, with the comparison plan
# of 2026-12-02 20:10): the five-model average beat the two-model system on validation
# (mAP@1 0.990265 vs 0.988388), the rule selected on validation is soft NMS window 1 (snms1), so the
# five-model system is scored on the test split once and replaces the two-model result.
# Main table: ours snms1 vs each reference under its own best rule (snms2).
# Secondary table: both sides with the original paper's hard NMS (nms1).
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/tennis
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/tspot-labels-28; O=$R/tspot-final-ens5
[ -e $O/STARTED ] && { echo "already started once; refusing to run again"; exit 1; }
mkdir -p $O; date > $O/STARTED
touch /root/autodl-tmp/KEEP_ON; trap 'rm -f /root/autodl-tmp/KEEP_ON' EXIT
RUNS="$R/tspot-final-800/eval-test $R/tspot-final-400/eval-test $R/tspot-final-800-s1/eval-test $R/tspot-final-800-s2/eval-test $R/tspot-final-800-s3/eval-test"
cp $R/tspot-final-ens/val-5models.json $O/val-5models.json
python -m tspot.postprocess --labels $L/test.json --classes $L/class.txt --rules snms1 --runs $RUNS \
  --out $O/test-5models-snms1.json > $O/test-5models-snms1.log 2>&1 || { date > $O/FAILED; exit 1; }
for ref in e2espot:/root/autodl-tmp/align/aligned-test.recall.json.gz tdeed-big:$R/tdeed/Tennis_big-test.recall.json.gz \
           tdeed-small:$R/tdeed/Tennis_small-test.recall.json.gz adaspot-big:$R/adaspot/Tennis_big-test.recall.json.gz; do
  name=${ref%%:*}; file=${ref#*:}
  python -m tspot.paired --runs $RUNS --reference $file --labels $L/test.json --classes $L/class.txt \
    --rule snms1 --reference-rule snms2 --replicates 10000 --seed 20261203 --workers 96 \
    --out $O/test-paired-$name-10k.json > $O/test-paired-$name-10k.log 2>&1 || { date > $O/FAILED; exit 1; }
  python -m tspot.paired --runs $RUNS --reference $file --labels $L/test.json --classes $L/class.txt \
    --rule nms1 --reference-rule nms1 --replicates 10000 --seed 20261203 --workers 96 \
    --out $O/test-paired-$name-nms1-10k.json > $O/test-paired-$name-nms1-10k.log 2>&1 || { date > $O/FAILED; exit 1; }
done
(cd $R && sha256sum tspot-final-800-s3/best.pt tspot-final-800-s2/best.pt tspot-final-800-s1/best.pt tspot-final-800/best.pt tspot-final-400/best.pt) > $O/checkpoints.sha256
date > $O/DONE
