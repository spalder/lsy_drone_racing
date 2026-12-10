#!/bin/bash
# Start run 26 (attitude + yaw rate, 50 Hz) and/or run 26b (body rates, 100 Hz) on a CUDA GPU.
# Both run detached (they survive closing the terminal); logs go to runs/racer/train_<time>_<run>.log
# and every run is added to runs/racer/level3_eval_runs.txt for the snapshot evaluator.
#
#     scripts/train_run26.sh            # both runs, side by side on the one GPU
#     scripts/train_run26.sh 26         # only run 26
#     scripts/train_run26.sh 26b        # only run 26b
#     scripts/train_run26.sh 27         # run 27 (world axes, target slot off)
#     PY=... DEVICE=cpu scripts/train_run26.sh 26   # other python / device
#     EXTRA="--num_envs 8192" scripts/train_run26.sh  # extra or overriding train_racer arguments
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.pixi/envs/gpu-tests/bin/python}
DEVICE=${DEVICE:-cuda}
WHICH=${1:-both}

# Shared by 26 and 26b: run 25's inputs in the drone's heading frame, run 20's from-scratch reward,
# the gate rules (any gate crossed other than the target's pass, flying above the poles), a
# privileged critic and shared object encoders. 16384 worlds x 32 steps = 524,288 samples/iteration.
COMMON=(
    --config level3.toml --device "$DEVICE" --num_envs 16384 --num_steps 32
    --total_timesteps 500000000
    --heading_frame True --next_rel_target True --id_gates True --nearest_poles 0
    --pass_onehot True --body_rates True --exit_gate 1.5
    --shared_encoders True --hidden 256 --privileged_critic True
    --height_weight 4 --crash_penalty 10 --any_gate_crash True --ceiling 1.55 --exit_dist 0.1
    --ent_coef 0.01 --sigma_max "(0.5,0.25,0.25,0.25)" --failure_starts 0.5
    --air_start_frac 0.8 --air_start_yaw True
)
# 26: attitude command [roll, pitch, yaw, thrust] with a yaw-rate output (the real drone's interface)
RUN26=(--yaw_rate True --heading_coef 0.02
       --note "Run 26 (level 3, from scratch, GPU): run 25's design (111 inputs + yaw setpoint offset = 112: velocity, attitude, body rates, target corners, next gate relative to the target with a virtual exit gate on the last pass, 4 gates and 4 poles in ID slots, pass one-hot; shared gate/pole encoders; privileged critic) in the drone's HEADING frame (x along the nose, z up). Outputs [thrust, roll, pitch, yaw rate]: attitude command whose yaw setpoint moves at up to pi rad/s (yaw over the full circle). Reward: run 20's from-scratch settings (progress 5, height weight 4, crash -10, gate wall) + nose toward the target gate (0.02 per step x (cos - 1)) + exit shaping 0.1 m; crashes also for flying through any gate other than the target's pass and for flying above the poles (1.55 m). Mid-air starts face a random direction. Pair: 26b (body rates).")
# 26b: body rates [wx, wy, wz, thrust] at 100 Hz (sim only: the real drone takes attitude commands).
# Per-step settings halved / horizon kept in seconds: gamma 0.995, GAE lambda 0.975.
RUN26B=(--control body_rate --freq 100 --gamma 0.995 --gae_lambda 0.975 --rate_coef 0.005
        --heading_coef 0.01
        --note "Run 26b: run 26 with BODY-RATE control at 100 Hz instead of attitude + yaw rate: outputs [thrust, roll rate, pitch rate, yaw rate] (roll/pitch up to 10 rad/s, yaw pi rad/s). Horizon kept in seconds (gamma 0.995, GAE lambda 0.975), per-step costs halved (rate 0.005, heading 0.01). Sim only. Pair: run 26.")

# 27: run 26's yaw behavior and final training setup (velocity heading 0.1, pole starts 0.3, pass
# starts 0.15) with inputs in WORLD axes and the target gate's ID slot switched off
RUN27=(--heading_frame False --yaw_rate True --heading_coef 0.02 --velocity_heading_coef 0.1
       --pole_start_frac 0.3 --pass_start_frac 0.15 --skip_target_slot True
       --note "Run 27 (level 3, from scratch): run 26 in WORLD axes. Inputs (112) as run 26 but in world x/y/z, and the target gate's ID slot switched off (corners 10 m on every axis, flag -1, left out of the normalization statistics), so the target is only the target block and never also an obstacle slot. Yaw as run 26: yaw-rate output (setpoint offset as input); roll/pitch outputs are world tilts, turned into the commanded heading. Reward and rules as run 26 incl. nose toward the target 0.02 and nose along the velocity 0.1. Starts as run 26's final setup: 80% mid-air, random headings, failure-weighted legs; of the mid-air starts 30% front, 15% pass, 30% pole.")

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

case $WHICH in
    26) start 26 "${RUN26[@]}" ;;
    26b) start 26b "${RUN26B[@]}" ;;
    27) start 27 "${RUN27[@]}" ;;
    both) start 26 "${RUN26[@]}"; sleep 5; start 26b "${RUN26B[@]}" ;;
    *) echo "usage: $0 [26|26b|both|27]"; exit 1 ;;
esac
echo "Follow: tail -f <log> | grep --line-buffered '^it\\|Traceback'"
echo "Evaluate snapshots as they come: setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 &"
