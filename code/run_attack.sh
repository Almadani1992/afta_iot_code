#!/bin/bash
# Adaptive poisoning (white-box, DIA-style) on the benign-majority site (UNSW), first 200k test flows.
cd "$(dirname "$0")/.."
while ! grep -q MAIN_DONE logs_main.txt; do sleep 30; done
for rho in 0.1 0.25; do
python3 -I code/run_exp.py --scenario temporal --sites unsw botiot --targets unsw --max_rows 200000 --seeds 0 1 2 --methods source bn_adapt tent eata sar afta --attack_rho $rho --tag attack --out results/attack.jsonl
done
python3 -I code/run_exp.py --scenario temporal --sites unsw botiot --targets unsw --max_rows 200000 --seeds 0 1 2 --methods source bn_adapt tent eata sar afta --attack_rho 0 --tag attack --out results/attack.jsonl
echo ATTACK_DONE
