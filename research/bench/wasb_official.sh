#!/bin/bash
# Runs on the GPU server.  Evaluate the WASB authors' released tennis weights with their own
# pipeline (nttcom/WASB-SBDT, MIT) on games 8-10, and export the per-frame output so it can be
# compared clip by clip with our model.  Changes to their code: three lines that write the tracker
# output to a JSON-lines file, and np.Inf -> np.inf for NumPy 2.  Detection, tracking and scoring
# are untouched.
export PATH=/root/miniconda3/bin:$PATH MPLBACKEND=Agg
W=/root/autodl-tmp/wasb; OUT=/root/autodl-tmp/runs/wasb-official; mkdir -p $OUT
cd $W/src
[ -f runners/eval.py.orig ] || cp runners/eval.py runners/eval.py.orig
# NumPy 2 removed the np.Inf alias their code uses; same value, new spelling
grep -rl 'np\.Inf' --include='*.py' . | xargs -r sed -i 's/np\.Inf/np.inf/g'
python - <<'PY'
src = open('runners/eval.py.orig').read()
anchor = "        result_dict[img_path] = tracker.update(preds)\n"
assert src.count(anchor) == 1
dump = anchor + (
    "    import json as _json\n"
    "    with open(os.environ['WASB_DUMP'], 'a') as _f:\n"
    "        _f.write(_json.dumps({p: {k: (bool(v) if k == 'visi' else float(v)) for k, v in r.items() if k in ('x', 'y', 'visi', 'score')} for p, r in result_dict.items()}) + '\\n')\n")
open('runners/eval.py', 'w').write(src.replace(anchor, dump))
PY
for step in 1 3; do
  rm -f $OUT/step$step.jsonl
  WASB_DUMP=$OUT/step$step.jsonl python main.py --config-name=eval dataset=tennis model=wasb \
    detector.model_path=../pretrained_weights/wasb_tennis_best.pth.tar detector.step=$step \
    dataset.root_dir=$W/datasets/tennis runner.gpus=[0] hydra.run.dir=$OUT/hydra-step$step \
    dataloader.inference_video_num_workers=4 dataloader.test_num_workers=4 > $OUT/step$step.log 2>&1
  echo "step $step exit $?"; grep -v "it/s\|CLIP-WISE" $OUT/step$step.log | tail -6
done
date > $OUT/DONE
