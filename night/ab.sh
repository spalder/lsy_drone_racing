#!/bin/bash
# ab.sh <minutes> "name args..." "name args..." : runs sequentially (timing and GPU stay clean), prints a compact summary
cd "$(dirname "$(readlink -f "$0")")"; . ./env.sh; M=$1; shift
for spec in "$@"; do set -- $spec; n=$1; shift; ./run.sh $PY ppo.py name=$n minutes=$M $BASE "$@" > logs/$n.log 2>&1
  echo "== $n $*"; grep -E "NaN|Error" logs/$n.log | head -3 | cut -c1-200
  python3 - $n <<'P'
import json,sys
E=[json.loads(l) for l in open(f"runs/{sys.argv[1]}/log.jsonl")]; ev=[e for e in E if e.get("eval")]; tr=[e for e in E if not e.get("eval")]
print("  fin%:", " ".join(f"{100*e['fin']:.0f}" for e in ev), "| last: strict %.3f box %.3f crash %.3f ill %.3f lap %.1f fails %s"%(ev[-1]["strict"],ev[-1].get("box",0),ev[-1]["crash"],ev[-1]["ill"],ev[-1]["lap"],ev[-1]["fail_pass"]))
m=tr[-1]; print(f"  {m['M']:.0f}M {m['sps']/1e6:.2f}Msps ev {m['ev']:.2f} std {m['std']:.2f} lr {m['lr']:.1e} speed {m['speed']:.2f} rp {m['rp_fin']:.2f} bad {m['bad']:.0f} gskip {m['gskip']:.0f}")
P
done; tail -1 logs/watchdog_temps.csv
