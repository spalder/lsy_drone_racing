#!/bin/bash
# Detached chain (2026-12-10): fine-tune 26f from run 26's final checkpoint, then run 27.
#     setsid nohup runs/racer/chain_26f_27.sh > runs/racer/chain_26f_27.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.." || exit 1
PY=.pixi/envs/tests/bin/python
evaluator() {  # The snapshot evaluator exits once every listed run is final: keep one running
    ps -eo args | awk '$1=="/bin/bash" && $2 ~ /eval_loop\.sh$/' | grep -q . \
        || { setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 < /dev/null & echo "$(date +%T) evaluator started"; }
}
source runs/racer/run26f_args.sh  # ARGS: run 26's settings + the fine-tune and pole clearance
LOG=runs/racer/train_$(date +%Y%m%d-%H%M%S)_26f.log
echo "$(date +%T) starting 26f, log $LOG"
"$PY" lsy_drone_racing/control/train_racer.py "${ARGS[@]}" \
  --note "Run 26f: fine-tune of run 26 (final, it 572; see its note.md for the design and the supervision log). Same inputs, reward, rules and starts (velocity heading 0.1, pole starts 0.3, pass starts 0.15) with crash -30, hover cutoff 5 s / -30, action noise x 0.5, learning rate 1e-4, 50M steps, and a POLE CLEARANCE penalty: 0.2 per step x linear from 0.35 m (drone to pole axis, xy) down to contact (0.085 m)." \
  > "$LOG" 2>&1 < /dev/null &
until grep -q "Run dir\|Traceback" "$LOG"; do sleep 5; done
if grep -q Traceback "$LOG"; then echo "$(date +%T) 26f failed to start"; tail -8 "$LOG"; exit 1; fi
DIR=$(realpath --relative-to="$PWD" "$(grep 'Run dir' "$LOG" | sed 's|.*Run dir: ||')")
echo "26f $DIR" >> runs/racer/level3_eval_runs.txt
echo "$(date +%T) 26f run dir $DIR"
evaluator
wait  # 26f finishes
echo "$(date +%T) 26f done: $(grep '^Trained\|Traceback' "$LOG" | head -1)"
sleep 30
PY=$PY DEVICE=cpu EXTRA="--num_envs 4096 --num_steps 64 --total_timesteps 150000000" scripts/train_run26.sh 27
evaluator
echo "$(date +%T) chain done"
