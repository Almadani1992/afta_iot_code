# AFTA: attack-aware test-time adaptation for federated flow-based intrusion detection

Code and logged results for the paper

> A. M. Al-madani, X. Ying. *Attack-aware test-time adaptation for federated flow-based intrusion detection under traffic drift.* Submitted to Computer Networks, 2026.

Test-time adaptation (TTA) adapts a deployed model without labels, usually by re-normalising each batch with its
own statistics. In intrusion detection part of the test stream is produced by the attacker, so attack bursts can
redefine "normal". AFTA scores every flow independently of its batch and corrects the stored normalisation
statistics only by the drift of flows that both the frozen and the current model consider benign, relative to a
federated benign reference; updates are bounded and guarded against bursts.

## Repository layout

| Path | Content |
|---|---|
| `code/prep_sites.py` | Reads a NetFlow-v3 release zip, thins it uniformly (Bernoulli), sorts by flow start time, writes `sites/<site>.npz` |
| `code/fedtta.py` | Model, FedAvg, all test-time adaptation methods (Source, BN-adapt, Tent, EATA, SAR, NOTE-style, AFTA) and the controlled network-change shifts |
| `code/attack.py` | White-box adaptive poisoning (DIA-style) against batch-statistics TTA and against AFTA |
| `code/run_exp.py` | Experiment runner (temporal, burst, cross-site; dev or test part; shifts; attack); one JSON line per run |
| `code/trace.py` | Per-window detection traces for the timeline figure |
| `code/dev_grid.sh`, `code/grid_variants.json` | AFTA hyper-parameter selection on the development parts only |
| `code/run_main.sh`, `code/run_final.sh`, `code/run_attack.sh`, `code/run_attack_abl.sh`, `code/run_sens.sh` | The exact runs reported in the paper |
| `code/pilot_unsw.py` | First pilot (UNSW-NB15 only) |
| `results/*.jsonl`, `results/trace.json` | Every logged run (main, ablation, cross-site, attack, sensitivity, development grid) |
| `sites/*.json` | Site metadata (source file, rows in the release, rows kept, attack rate, family counts) |
| `paper/make_results.py` | Builds every table, figure and number of the paper from `results/` |

## Data

NF-UNSW-NB15-v3 and NF-BoT-IoT-v3, University of Queensland NIDS datasets (public). The raw files are not redistributed.

## Reproduce

```bash
pip install -r requirements.txt
python3 code/prep_sites.py --zip <NF-UNSW-NB15-v3 zip> --site unsw --keep 0.6
python3 code/prep_sites.py --zip <NF-BoT-IoT-v3 zip>   --site botiot --keep 0.085
bash code/dev_grid.sh          # hyper-parameter selection (development parts)
bash code/run_final.sh         # test runs (main, ablation, cross-site, trace, attack, sensitivity)
python3 paper/make_results.py  # tables, figures and numbers
```

CPU only (two cores are enough).

Note: `results/main.jsonl` also contains rows with method `afta_v0`, the first AFTA version without the
sustained-attack freeze. They are kept for transparency (see Section 5.4 of the paper).

## License

MIT, see `LICENSE`.
