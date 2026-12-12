#!/bin/bash
# Final runs with the final AFTA (adds the sustained-attack freeze; re-validated on the dev parts).
cd "$(dirname "$0")/.."
S="0 1 2 3 4"; SITES="unsw botiot"
python3 -I code/run_exp.py --scenario temporal --sites $SITES --seeds $S --shift none hop tunnel rate newdev --methods afta --tag main --out results/main.jsonl
python3 -I code/run_exp.py --scenario burst --sites $SITES --seeds $S --methods afta --tag main --out results/main.jsonl
echo MAIN_DONE
ABL='[["afta","afta",{}],["afta_nofreeze","afta",{"freeze":0}],["afta_noguard","afta",{"use_guard":false,"freeze":0}],["afta_nogate","afta",{"gate":"none"}],["afta_fedref","afta",{"ref":"fed"}],["afta_mom05","afta",{"mom":0.05}]]'
python3 -I code/run_exp.py --scenario temporal --sites $SITES --seeds $S --shift none tunnel newdev --variants "$ABL" --tag abl --out results/abl.jsonl
python3 -I code/run_exp.py --scenario burst --sites $SITES --seeds $S --variants "$ABL" --tag abl --out results/abl.jsonl
echo ABL_DONE
python3 -I code/run_exp.py --scenario crosssite --sites $SITES --seeds $S --methods source bn_adapt tent eata sar note afta --tag cross --out results/cross.jsonl
echo CROSS_DONE
python3 -I code/trace.py > logs_trace.txt 2>&1
echo TRACE_DONE
for rho in 0 0.1 0.25; do
python3 -I code/run_exp.py --scenario temporal --sites $SITES --targets unsw --max_rows 200000 --seeds 0 1 2 --methods source bn_adapt tent eata sar afta --attack_rho $rho --tag attack --out results/attack.jsonl
done
echo ATTACK_DONE
V='[["b0.2","afta",{"burst":0.2}],["b0.35","afta",{"burst":0.35}],["b0.5","afta",{}],["b0.8","afta",{"burst":0.8}],["t0.1","afta",{"tau":0.1}],["t0.5","afta",{"tau":0.5}],["f0.25","afta",{"freeze":0.25}],["f0.75","afta",{"freeze":0.75}]]'
python3 -I code/run_exp.py --scenario temporal --sites $SITES --seeds 0 1 2 --shift none tunnel newdev --variants "$V" --tag sens --out results/sens.jsonl
python3 -I code/run_exp.py --scenario burst --sites $SITES --seeds 0 1 2 --variants "$V" --tag sens --out results/sens.jsonl
echo SENS_DONE
