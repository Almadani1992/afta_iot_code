"""Experiment runner for Paper 5 (AFTA).

Scenarios (all streams in true time order, prequential):
  temporal  : FedAvg on every site's early window; each site then adapts on its own later stream.
  burst     : as temporal, but inside each hour the attack flows of the deployment stream are moved
              into one contiguous block (SIMULATED stress test; the flows themselves are unchanged).
  crosssite : FedAvg on the early windows of all OTHER sites; the held-out site's later stream is
              the deployment stream (new client onboarding, no labels).
Every deployment stream is split into a dev part (first 20 %, used only for hyper-parameter
selection) and a test part (remaining 80 %, used for every reported number).
"""
import argparse, json, time, os, sys
import numpy as np, torch
from sklearn.metrics import f1_score, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from fedtta import apply_shift, load_site, fedavg, METHODS, run_stream, bn_input_stats, combine_stats, to_meanvar

SITES = ['unsw', 'botiot', 'toniot']

def split(site, d):
    n = len(d['y'])
    if site == 'unsw':  # natural split: January capture -> February capture
        day = (d['t'] // 86_400_000)
        src_end = int(np.searchsorted(day, day.min() + 7))
    else:
        src_end = int(0.4 * n)
    dep = np.arange(src_end, n)
    ndev = int(0.2 * len(dep))
    return np.arange(src_end), dep[:ndev], dep[ndev:]

def burst_order(idx, t, y):
    hour = t[idx] // 3_600_000
    return idx[np.lexsort((y[idx], hour))]

def metrics(y, p, fam, fam_names, novel):
    yh = (p >= 0.5).astype(int)
    r = dict(macroF1=float(f1_score(y, yh, average='macro')),
             DR=float(yh[y == 1].mean()) if (y == 1).any() else float('nan'),
             FPR=float(yh[y == 0].mean()) if (y == 0).any() else float('nan'),
             AUROC=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float('nan'),
             n=int(len(y)), n_attack=int(y.sum()))
    r['BA'] = 0.5 * (r['DR'] + 1 - r['FPR'])
    nm = np.isin(fam, novel) & (y == 1)
    r['DR_novel'] = float(yh[nm].mean()) if nm.any() else float('nan')
    r['n_novel'] = int(nm.sum())
    r['DR_family'] = {fam_names[f]: float(yh[fam == f].mean()) for f in np.unique(fam[y == 1])}
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', choices=['temporal', 'burst', 'crosssite'], required=True)
    ap.add_argument('--sites', nargs='+', default=SITES)
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--part', choices=['dev', 'test'], default='test')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--cfg', default='{}', help='JSON dict of method kwargs, e.g. {"afta": {"tau": 0.1}}')
    ap.add_argument('--tag', default=''); ap.add_argument('--out', default='results/main.jsonl')
    ap.add_argument('--rounds', type=int, default=15)
    ap.add_argument('--attack_rho', type=float, default=0.0)
    ap.add_argument('--targets', nargs='+', default=None, help='evaluate only these targets')
    ap.add_argument('--max_rows', type=int, default=0, help='use only the first N flows of the test stream')
    ap.add_argument('--shift', nargs='+', default=['none'], choices=['none', 'hop', 'tunnel', 'rate', 'newdev'])
    ap.add_argument('--variants', default='', help='JSON list of [label, method, kwargs]; overrides --methods/--cfg')
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = json.loads(a.cfg)
    data = {s: load_site(f'sites/{s}.npz') for s in a.sites}
    parts = {s: split(s, data[s]) for s in a.sites}
    targets = a.targets or a.sites
    for seed in a.seeds:
        models = {}
        for tgt_shift in [(t_, sh_) for sh_ in a.shift for t_ in targets]:
            tgt, shift = tgt_shift
            train_sites = [s for s in a.sites if s != tgt] if a.scenario == 'crosssite' else a.sites
            key = tuple(train_sites)
            if key not in models:
                # federated standardisation: size-weighted mean / second moment of client source data
                tot = sum(len(parts[s][0]) for s in train_sites)
                mu = sum(data[s]['X'][parts[s][0]].astype(np.float64).sum(0) for s in train_sites) / tot
                m2 = sum((data[s]['X'][parts[s][0]].astype(np.float64) ** 2).sum(0) for s in train_sites) / tot
                sd = np.sqrt(np.maximum(m2 - mu ** 2, 1e-12))
                norm = lambda X: ((X - mu) / (sd + 1e-6)).astype(np.float32)
                clients = [(norm(data[s]['X'][parts[s][0]]), data[s]['y'][parts[s][0]]) for s in train_sites]
                t0 = time.time()
                g = fedavg(clients, clients[0][0].shape[1], rounds=a.rounds, seed=seed)
                # benign reference statistics per training client; server keeps their federated average
                bstats = {s: bn_input_stats(g, norm(data[s]['X'][parts[s][0]][data[s]['y'][parts[s][0]] == 0])) for s in train_sites}
                fedref = combine_stats([bstats[s] for s in train_sites])
                lo = np.min([c[0].min(0) for c in clients], 0); hi = np.max([c[0].max(0) for c in clients], 0)
                models[key] = (g, norm, bstats, fedref, lo, hi)
                print(f'[seed {seed}] FedAvg on {train_sites}: {time.time()-t0:.0f}s', flush=True)
            g, norm, bstats, fedref, lo, hi = models[key]
            d = data[tgt]; src, dev, test = parts[tgt]
            idx = dev if a.part == 'dev' else test
            if a.max_rows: idx = idx[:a.max_rows]
            if a.scenario == 'burst': idx = burst_order(idx, d['t'], d['y'])
            # novel families: attack families with <0.1 % of their eventual count in the client's own source window
            fam_src = np.bincount(d['fam'][src], minlength=len(d['fam_names']))
            fam_all = np.bincount(d['fam'], minlength=len(d['fam_names']))
            novel = [f for f in range(len(d['fam_names'])) if d['fam_names'][f] != 'Benign'
                     and fam_all[f] > 0 and (a.scenario == 'crosssite' or fam_src[f] < 0.001 * fam_all[f])]
            X = norm(d['X'][idx] if shift == 'none' else apply_shift(d['Xraw'][idx], d['y'][idx], d['feats'], shift))
            variants = json.loads(a.variants) if a.variants else [[m_, m_, cfg.get(m_, {})] for m_ in a.methods]
            for label, meth, vkw in variants:
                kw = dict(vkw)
                if meth == 'afta':
                    refmode = kw.pop('ref', 'local')
                    kw['ref'] = to_meanvar(bstats[tgt]) if (refmode == 'local' and tgt in bstats) else fedref
                    kw_log = dict(vkw, ref=('local' if (refmode == 'local' and tgt in bstats) else 'fed'))
                else:
                    kw_log = kw
                torch.manual_seed(seed)
                ad = METHODS[meth](g, **kw)
                inj = None
                if a.attack_rho > 0:
                    from attack import make_injector
                    inj = make_injector(d['y'][idx], lo, hi, rho=a.attack_rho, seed=seed)
                t0 = time.time(); p = run_stream(ad, X, bs=a.bs, inject=inj)
                r = dict(tag=a.tag, scenario=a.scenario, shift=shift, attack_rho=a.attack_rho, label=label, part=a.part, target=tgt, train_sites=list(key) if a.scenario == 'crosssite' else a.sites,
                         method=meth, cfg=kw_log, seed=seed, bs=a.bs, secs=round(time.time() - t0, 1),
                         **metrics(d['y'][idx], p, d['fam'][idx], d['fam_names'], novel))
                if hasattr(ad, 'n_updates'): r['afta_update_frac'] = ad.n_updates / max(ad.n_batches, 1)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                  if k not in ('DR_family', 'cfg', 'train_sites')}), flush=True)
                with open(a.out, 'a') as f: f.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
