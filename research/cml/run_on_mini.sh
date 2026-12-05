#!/bin/bash
cd ~/tennis-models
mkdir -p out/coreml
./cmlvenv/bin/python -m cml.convert_bench --checkpoint runs/hr768/final.pt --video data/amateur/208196aa.mp4 --out out/coreml > out/coreml.log 2>&1
echo "exit $?" >> out/coreml.log
