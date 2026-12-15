#!/bin/bash
# 26g supervision at it 100 (2026-12-11): after the it-110 checkpoint, continue with approach starts.
cd /home/spalder/Work/lsy_drone_racing || exit 1
D=runs/racer/20261210-222737; L=runs/racer/train_20261210-222732_26g.log
t0=$(stat -c %Y $D/checkpoint.pt)
until [ "$(stat -c %Y $D/checkpoint.pt)" != "$t0" ]; do sleep 10; done
sleep 30  # let the checkpoint write finish
kill 608166; while kill -0 608166 2>/dev/null; do sleep 2; done
echo "$(date +%T) stopped after: $(grep '^it' $L | tail -1 | cut -c1-12)"
setsid nohup .pixi/envs/tests/bin/python lsy_drone_racing/control/train_racer.py --continue_run $D \
  --approach_start_frac 0.3 --pole_start_frac 0.1 --total_timesteps 75000000 >> $L 2>&1 < /dev/null &
echo "$(date +%T) continued: PID $!"
