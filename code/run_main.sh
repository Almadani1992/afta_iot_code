#!/bin/bash
# Final test runs (hyper-parameters frozen from the dev grid: gate=both, tau=0.3, mom=0.01, burst=0.5)
cd "$(dirname "$0")/.."
SITES="${SITES:-unsw botiot}"
S="0 1 2 3 4"
ABL='[["afta","afta",{}],["afta_noguard","afta",{"use_guard":false}],["afta_nogate","afta",{"gate":"none"}],["afta_fedref","afta",{"ref":"fed"}],["afta_mom05","afta",{"mom":0.05}]]'
python3 -I code/run_exp.py --scenario temporal --sites $SITES --seeds $S --shift none hop tunnel rate newdev --methods source bn_adapt tent eata sar note afta --tag main --out results/main.jsonl
python3 -I code/run_exp.py --scenario burst --sites $SITES --seeds $S --methods source bn_adapt tent eata sar note afta --tag main --out results/main.jsonl
python3 -I code/run_exp.py --scenario temporal --sites $SITES --seeds $S --shift none tunnel newdev --variants "$ABL" --tag abl --out results/abl.jsonl
python3 -I code/run_exp.py --scenario burst --sites $SITES --seeds $S --variants "$ABL" --tag abl --out results/abl.jsonl
python3 -I code/run_exp.py --scenario crosssite --sites $SITES --seeds $S --methods source bn_adapt tent eata sar note afta --tag cross --out results/cross.jsonl
echo MAIN_DONE
