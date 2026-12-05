#!/bin/bash
# Runs on the GPU server.  One test match was fetched again from a 1080p source (the resolution the
# dataset authors extracted from); score the authors' released model on it and compare with the
# 720p-sourced copy of the same match.  Everything else in the test subset is linked unchanged.
export PATH=/root/miniconda3/bin:$PATH MPLBACKEND=Agg OMP_NUM_THREADS=4
cd /root/autodl-tmp/tennis
MATCH=usopen_2019_womens_osaka_gauff
KIT=$PWD/spotkit; LABELS=$KIT/spot_compat/data/tennis; ALIGN=/root/autodl-tmp/align
MODEL=$KIT/checkpoints/tennis_rny002gsm_gru_rgb; HD=/root/autodl-tmp/data/spot1080; F=$ALIGN/frames-1080
rm -rf $F; mkdir -p $F
for d in $ALIGN/frames-aligned/*; do
  case "$(basename $d)" in $MATCH*) ;; *) ln -s $d $F/$(basename $d) ;; esac
done
python - <<PY
import json
rows = [x for x in json.load(open("$LABELS/test.json")) if x["video"].startswith("$MATCH")]
json.dump(rows, open("$ALIGN/test-1080.json", "w")); print("clips", len(rows))
PY
python -m spotalign.unpack --clips $HD/clips --done-records $HD/done --labels $ALIGN/test-1080.json \
  --offsets $ALIGN/offsets-14.json --output $F --workers 6 --quality 88 2>&1 | tail -2
echo "frame dirs: $(ls $F | wc -l) (expected $(ls $ALIGN/frames-aligned | wc -l))"
cd $KIT/spot_compat
python test_e2e.py $MODEL $F --split test --dataset tennis --autocast_dtype fp32 --save_as $ALIGN/hd-test > $ALIGN/hd-test.log 2>&1
tail -3 $ALIGN/hd-test.log
cd /root/autodl-tmp/tennis
python - <<PY
import json, gzip, sys, subprocess, tempfile
A = "$ALIGN"; labels = json.load(open(f"{A}/test-1080.json"))
for kind in ("aligned", "hd"):
    pred = json.load(gzip.open(f"{A}/{kind}-test.recall.json.gz"))
    d = tempfile.mkdtemp()
    json.dump(labels, open(f"{d}/l.json", "w"))
    with gzip.open(f"{d}/p.json.gz", "wt") as f:
        json.dump([x for x in pred if x["video"].startswith("$MATCH")], f)
    out = subprocess.run([sys.executable, "spotkit/check_alignment.py", f"{d}/p.json.gz", "--labels", f"{d}/l.json",
                          "--tolerances", "0", "1", "2", "4", "--nms-window", "1"], capture_output=True, text=True)
    print("=====", kind, "$MATCH"); print(out.stdout[-900:], out.stderr[-300:])
PY
date > $ALIGN/HD_DONE
