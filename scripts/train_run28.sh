#!/bin/bash
# Run 28 (simple inputs, shared pooled encoders) on level 3, two training seeds side by side.
# Runs are detached (they survive closing the terminal); logs go to runs/racer/train_<time>_<run>.log
# and every run is added to runs/racer/level3_eval_runs.txt for the snapshot evaluator.
#
#     scripts/train_run28.sh smoke      # 2 iterations in the foreground: does this machine work?
#     scripts/train_run28.sh            # 28a (seed 42) and 28b (seed 43)
#     scripts/train_run28.sh 28a        # only one of them; 28c / 28d: seeds 44 / 45 (second machine)
#     scripts/train_run28.sh sens       # pole test on every new snapshot of 28a/28b (foreground)
#     PY=... DEVICE=cpu scripts/train_run28.sh        # other python / device
#     EXTRA="--num_envs 8192" scripts/train_run28.sh  # extra or overriding train_racer arguments
set -e
cd "$(dirname "$0")/.."
PY=${PY:-$([ -x .pixi/envs/gpu-tests/bin/python ] && echo .pixi/envs/gpu-tests/bin/python || echo .pixi/envs/tests/bin/python)}
DEVICE=${DEVICE:-cuda}
WHICH=${1:-both}

# Run 26's final setup (the from-scratch baseline: 31.6% at 6.52 s), only the inputs and the policy
# changed: simple_obs (101 inputs + the pole field's 2) with the gate and pole codes summed, the
# target gate's slot masked out. Same batch as run 26 (4096 x 64 = 262,144 samples, 572 iterations
# for 150M steps), so iteration numbers compare 1:1 with run 26's evals.
COMMON=(
    --config level3.toml --device "$DEVICE" --num_envs 4096 --num_steps 64
    --total_timesteps 150000000
    --heading_frame True --yaw_rate True --simple_obs True --pole_field 1.0 --exit_gate 1.5
    --hidden 256 --privileged_critic True
    --height_weight 4 --crash_penalty 10 --any_gate_crash True --ceiling 1.55 --exit_dist 0.1
    --heading_coef 0.02 --velocity_heading_coef 0.1
    --ent_coef 0.01 --sigma_max "(0.5,0.25,0.25,0.25)" --failure_starts 0.5
    --air_start_frac 0.8 --air_start_yaw True --pole_start_frac 0.3 --pass_start_frac 0.15
)
NOTE="Run 28 (level 3, from scratch): SIMPLE inputs (racer_core.simple_obs_input): heading frame; velocity, body z axis, body rates, yaw setpoint offset; waypoints 1 and 2 (center, 3D pass direction, unrevealed flag; waypoint 2 = virtual exit gate 1.5 m behind the last gate); target gate corners; pole field (length 1 m, 2 inputs); 4 gates by ID through one shared encoder, codes SUMMED with the target gate's slot multiplied by 0; 4 poles as (s, l, unrevealed) along/across the line from the drone to the target gate, one shared encoder, codes SUMMED. 103 network inputs (+4 slot flags). No pass one-hot, no rotation matrix. Everything else is run 26's final setup: run 20's from-scratch reward (progress 5, height weight 4, crash -10, gate wall), nose toward the target 0.02, nose along the velocity 0.1, any-gate crash, ceiling 1.55 m, exit shaping 0.1 m; 80% mid-air starts (random heading, failure-weighted legs; of them 30% front, 15% pass, 30% pole). Stop rule: stop at it 300 if completion < 14.1% (run 26 at it 300) and the pole test still shows ~2 deg (run 26: 1.8 deg)."

start() {  # name, extra args...
    local name=$1; shift
    local log="runs/racer/train_$(date +%Y%m%d-%H%M%S)_${name}.log"
    # shellcheck disable=SC2086
    setsid nohup "$PY" lsy_drone_racing/control/train_racer.py "${COMMON[@]}" "$@" ${EXTRA:-} \
        > "$log" 2>&1 < /dev/null &
    until [ -f "$log" ] && grep -q "Run dir\|Traceback" "$log"; do sleep 2; done
    if grep -q Traceback "$log"; then
        echo "$name failed to start, see $log"; tail -5 "$log"; return 1
    fi
    local dir; dir=$(realpath --relative-to="$PWD" "$(grep "Run dir" "$log" | sed 's|.*Run dir: ||')")
    echo "$name $dir" >> runs/racer/level3_eval_runs.txt
    echo "$name: log $log, run dir $dir"
}

sens() {  # Pole test on every snapshot of the 28 runs, once each, until both runs are final
    local out=runs/racer/pole_sensitivity.txt
    while true; do
        local done_all=1
        while read -r name dir; do
            case $name in 28*) ;; *) continue ;; esac
            for snap in $(ls "$dir"/actor_it*.npz 2>/dev/null | sort -V); do
                local label="${name}_$(basename "$snap" .npz | sed 's/actor_//')"
                grep -q "^$label:" "$out" 2>/dev/null && continue
                "$PY" scripts/pole_sensitivity.py --run "$dir" --actor "$(basename "$snap")" \
                    --n 128 --out "$out" --label "$label" 2>&1 | grep -v "Warning\|c_arg"
            done
            rows=$(($(wc -l < "$dir/progress.csv") - 1))
            [ "$rows" -ge "$(cat "$dir/iterations.txt")" ] || done_all=0
        done < runs/racer/level3_eval_runs.txt
        [ "$done_all" = 1 ] && break
        sleep 300
    done
}

case $WHICH in
    smoke)  # Foreground, 2 iterations into runs/racer_smoke (not evaluated)
        "$PY" lsy_drone_racing/control/train_racer.py "${COMMON[@]}" --num_envs 512 --num_steps 16 \
            --total_timesteps 16384 --run_dir runs/racer_smoke --note "smoke test" ${EXTRA:-} ;;
    28a) start 28a --seed 42 --note "$NOTE Seed 42." ;;
    28b) start 28b --seed 43 --note "$NOTE Seed 43." ;;
    28c) start 28c --seed 44 --note "$NOTE Seed 44." ;;
    28d) start 28d --seed 45 --note "$NOTE Seed 45." ;;
    both) start 28a --seed 42 --note "$NOTE Seed 42."; sleep 5; start 28b --seed 43 --note "$NOTE Seed 43." ;;
    sens) sens ;;
    *) echo "usage: $0 [smoke|28a|28b|28c|28d|both|sens]"; exit 1 ;;
esac
if [ "$WHICH" != smoke ] && [ "$WHICH" != sens ]; then
    echo "Follow: tail -f runs/racer/train_*_28a.log | grep --line-buffered '^it\\|Traceback'"
    echo "Evaluate snapshots: setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 &"
    echo "Pole test on snapshots: setsid nohup scripts/train_run28.sh sens > runs/racer/sens28.log 2>&1 &"
fi
