#!/bin/bash
# Runs on the GPU server: calibrate frame offsets for the matches whose clips are fully uploaded.
export PATH=/root/miniconda3/bin:$PATH MPLBACKEND=Agg HF_ENDPOINT=https://hf-mirror.com OMP_NUM_THREADS=4
cd /root/autodl-tmp/tennis
KIT=$PWD/spotkit; LABELS=$KIT/spot_compat/data/tennis; CLIPS=/root/autodl-tmp/data/spot_clips; DONE=$PWD/spot_done
ALIGN=/root/autodl-tmp/align; MODEL=$KIT/checkpoints/tennis_rny002gsm_gru_rgb
mkdir -p $ALIGN
for s in train val test; do [ -f $LABELS/$s.full.json ] || cp $LABELS/$s.json $LABELS/$s.full.json; done
python - <<PY
import json, glob, os
done={os.path.basename(p)[:-5] for p in glob.glob("$DONE/*.json")}
have={os.path.basename(p)[:-4] for p in glob.glob("$CLIPS/*/*.mp4")}
for s in ("train","val","test"):
    full=json.load(open("$LABELS/%s.full.json"%s))
    sub=[x for x in full if x["video"].rsplit("_",2)[0] in done and x["video"] in have]
    miss=[x["video"] for x in full if x["video"].rsplit("_",2)[0] in done and x["video"] not in have]
    json.dump(sub, open("$LABELS/%s.json"%s,"w"))
    print(s, "clips", len(sub), "missing-from-done-matches", len(miss), "matches", sorted({x["video"].rsplit("_",2)[0] for x in sub}))
PY
python -m spotalign.unpack --clips $CLIPS --done-records $DONE --labels $LABELS/train.json $LABELS/val.json $LABELS/test.json --output $ALIGN/frames-zero --workers 6 --quality 88 2>&1 | tail -3
cd $KIT/spot_compat
for split in train val test; do
  n=$(python -c "import json;print(len(json.load(open('$LABELS/$split.json'))))")
  [ "$n" = "0" ] && continue
  python test_e2e.py $MODEL $ALIGN/frames-zero --split $split --dataset tennis --autocast_dtype fp32 --save_as $ALIGN/zero-$split > $ALIGN/zero-$split.log 2>&1
  python eval.py $ALIGN/zero-$split.recall.json.gz -d tennis -s $split -t 0 1 2 4 2>&1 | grep -E "^mAP" | head -1 | sed "s/^/zero $split no-NMS /"
done
date > $ALIGN/PASS1_DONE
