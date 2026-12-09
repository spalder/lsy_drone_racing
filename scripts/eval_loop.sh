#!/bin/bash
# Evaluate every new actor snapshot of the runs listed in runs/racer/level3_eval_runs.txt
# ("name run_dir" per line) on level 3 (512 courses, seed 0, ground start) and append one summary
# line per snapshot to runs/racer/level3_evals.txt. A run's final actor is evaluated once its
# progress.csv has all iterations (iterations.txt in the run dir; runs without it: 572). Exits when
# every listed run is final and the queue is empty.
#     setsid nohup scripts/eval_loop.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
SCRATCH=$(mktemp -d)
# Python of the gpu-tests env if installed (4090 machine), else the tests env
PY=${PY:-$([ -x .pixi/envs/gpu-tests/bin/python ] && echo .pixi/envs/gpu-tests/bin/python || echo .pixi/envs/tests/bin/python)}
OUT=runs/racer/level3_evals.txt
LIST=runs/racer/level3_eval_runs.txt

evaluate() {  # name, label, actor file
    local key="$1 $2" tmp="$SCRATCH/$1_$2"
    grep -q "^$key:" "$OUT" 2>/dev/null && return
    mkdir -p "$tmp" && cp "$3" "$tmp/actor.npz"
    local res
    res=$("$PY" scripts/eval_racer.py --run "$tmp" --start ground \
        --config level3.toml --n 512 --seed 0 2>&1 < /dev/null | grep -v "c_arg\|Warning")
    if ! grep -q "finished" <<<"$res"; then
        echo "$key: ERROR $(tail -2 <<<"$res" | tr '\n' ' ')" >> "$OUT"; return
    fi
    local fin lap fails
    fin=$(grep "finished" <<<"$res" | xargs)
    lap=$(grep "lap time" <<<"$res" | sed 's/lap time: //; s/, 10-90%.*//' | xargs)
    fails=$(grep "failed courses" <<<"$res" | sed 's/.*target pass: //' | xargs)
    echo "$key: $fin | lap ${lap:-none} | failed by pass: ${fails:-none}" >> "$OUT"
}

while true; do
    all_final=1
    while read -r name dir; do
        [ -z "$name" ] && continue
        for snap in $(ls "$dir"/actor_it*.npz 2>/dev/null | sort -V); do
            evaluate "$name" "it$(basename "$snap" .npz | sed 's/actor_it//')" "$snap" < /dev/null
        done
        [ -f "$dir/progress.csv" ] || { all_final=0; continue; }  # Not trained on this machine
        rows=$(($(wc -l < "$dir/progress.csv") - 1))
        n_iter=$(cat "$dir/iterations.txt" 2>/dev/null || echo 572)
        if [ "$rows" -ge "$n_iter" ]; then
            if ! grep -q "^$name final:" "$OUT"; then
                sleep 30  # The final checkpoint is written right after the last progress row
                evaluate "$name" "final" "$dir/actor.npz" < /dev/null
            fi
        else
            all_final=0
        fi
    done < "$LIST"
    if [ "$all_final" = 1 ] && grep -q "queue empty" runs/racer/level3_queue.log 2>/dev/null; then
        echo "evaluator done: all runs finished" >> "$OUT"; exit 0
    fi
    sleep 60
done
