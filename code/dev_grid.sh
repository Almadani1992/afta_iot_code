#!/bin/bash
cd "$(dirname "$0")/.."
V=$(cat code/grid_variants.json)
python3 -I code/run_exp.py --scenario temporal --sites unsw botiot --part dev --seeds 0 --shift none tunnel newdev rate --variants "$V" --tag grid --out results/dev_grid.jsonl
python3 -I code/run_exp.py --scenario burst --sites unsw botiot --part dev --seeds 0 --variants "$V" --tag grid --out results/dev_grid.jsonl
echo DONE
