"""Per-window detection traces for the timeline figure (seed 0).
UNSW test stream with simulated per-hour bursts, and the natural BoT-IoT test stream."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from fedtta import load_site, fedavg, METHODS, run_stream, bn_input_stats, to_meanvar
from run_exp import split, burst_order

torch.set_num_threads(2)
sites = ['unsw', 'botiot']
data = {s: load_site(f'sites/{s}.npz') for s in sites}
parts = {s: split(s, data[s]) for s in sites}
tot = sum(len(parts[s][0]) for s in sites)
mu = sum(data[s]['X'][parts[s][0]].astype(np.float64).sum(0) for s in sites) / tot
m2 = sum((data[s]['X'][parts[s][0]].astype(np.float64) ** 2).sum(0) for s in sites) / tot
sd = np.sqrt(np.maximum(m2 - mu ** 2, 1e-12)); norm = lambda X: ((X - mu) / (sd + 1e-6)).astype(np.float32)
clients = [(norm(data[s]['X'][parts[s][0]]), data[s]['y'][parts[s][0]]) for s in sites]
g = fedavg(clients, clients[0][0].shape[1], rounds=15, seed=0)
out = {}
for tgt, burst in [('unsw', True), ('botiot', False)]:
    d = data[tgt]; idx = parts[tgt][2]
    if burst: idx = burst_order(idx, d['t'], d['y'])
    X = norm(d['X'][idx]); y = d['y'][idx]; t = d['t'][idx]
    ref = to_meanvar(bn_input_stats(g, norm(d['X'][parts[tgt][0]][d['y'][parts[tgt][0]] == 0])))
    W = 20_000
    if tgt == 'unsw':  # one group per hour of capture (each hour holds one simulated burst)
        hour = t // 3_600_000; bounds = np.flatnonzero(np.r_[True, hour[1:] != hour[:-1], True])
        groups = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    else:
        groups = [(i, min(i + W, len(y))) for i in range(0, len(y), W)]
    res = {'window': W, 'groups': [[int(a), int(b)] for a, b in groups], 'attack_frac': [], 't': []}
    for a, b in groups:
        res['attack_frac'].append(float(y[a:b].mean())); res['t'].append(int(t[a]))
    for meth in ['source', 'bn_adapt', 'tent', 'afta']:
        kw = {'ref': ref} if meth == 'afta' else {}
        torch.manual_seed(0); p = run_stream(METHODS[meth](g, **kw), X, bs=256)
        yh = p >= 0.5
        res[meth] = [float(yh[a:b][y[a:b] == 1].mean()) if (y[a:b] == 1).any() else None for a, b in groups]
        print(tgt, meth, float(yh[y == 1].mean()), flush=True)
    out[tgt] = res
json.dump(out, open('results/trace.json', 'w'))
