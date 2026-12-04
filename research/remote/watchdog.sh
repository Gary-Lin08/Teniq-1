#!/bin/bash
# Runs on the rented GPU instance (the idle loop of finish.sh on its own).
# Powers the instance off after 40 idle minutes: no training/eval process, GPU idle, and no file
# written under data/ or runs/ in the last 5 minutes.  `touch /root/autodl-tmp/KEEP_ON` disables it.
idle=0
while true; do
  sleep 60
  busy=0
  ps -eo args | grep -q "^python -m \(ballnet\|spotnet\|tspot\)" && busy=1
  [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)" -gt 10 ] && busy=1
  [ -n "$(find /root/autodl-tmp/data /root/autodl-tmp/runs -mmin -5 -type f -not -name watchdog.state 2>/dev/null | head -1)" ] && busy=1
  [ -f /root/autodl-tmp/KEEP_ON ] && busy=1
  if [ $busy = 1 ]; then idle=0; else idle=$((idle+1)); fi
  echo "$(date +%H:%M) idle=$idle" > /root/autodl-tmp/watchdog.state
  [ $idle -ge 40 ] && /usr/bin/shutdown
done
