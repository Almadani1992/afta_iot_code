#!/bin/bash
cd "$(dirname "$0")/.."
while ! grep -q SENS_DONE logs_final.txt; do sleep 30; done
V='[["afta_noguard","afta",{"use_guard":false,"freeze":0}],["afta_nogate","afta",{"gate":"none"}],["afta_fedref","afta",{"ref":"fed"}]]'
for rho in 0.1 0.25; do
python3 -I code/run_exp.py --scenario temporal --sites unsw botiot --targets unsw --max_rows 200000 --seeds 0 1 2 --variants "$V" --attack_rho $rho --tag attack_abl --out results/attack_abl.jsonl
done
echo ATTACK_ABL_DONE
