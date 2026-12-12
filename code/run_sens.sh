#!/bin/bash
# Sensitivity of AFTA to beta and tau on the TEST streams (reported as sensitivity analysis only;
# the configuration used everywhere else was fixed on the development parts beforehand).
cd "$(dirname "$0")/.."
while ! grep -q ATTACK_DONE logs_attack.txt; do sleep 30; done
V='[["b0.2_t0.3","afta",{"burst":0.2}],["b0.35_t0.3","afta",{"burst":0.35}],["b0.5_t0.3","afta",{}],["b0.8_t0.3","afta",{"burst":0.8}],["b0.5_t0.1","afta",{"tau":0.1}],["b0.5_t0.5","afta",{"tau":0.5}]]'
python3 -I code/run_exp.py --scenario temporal --sites unsw botiot --seeds 0 1 2 --shift none tunnel newdev --variants "$V" --tag sens --out results/sens.jsonl
python3 -I code/run_exp.py --scenario burst --sites unsw botiot --seeds 0 1 2 --variants "$V" --tag sens --out results/sens.jsonl
python3 -I code/trace.py > logs_trace.txt 2>&1
echo SENS_DONE
