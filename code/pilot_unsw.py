"""Paper 5 pilot: does label-free test-time adaptation help or hurt a flow IDS under
real temporal drift?  NF-UNSW-NB15-v3, source = 22-23 Jan 2015 capture, deployment =
18 Feb 2015 capture, streamed in true time order (predict-then-adapt, prequential).

Methods: source (frozen), BN-adapt (test-batch statistics), Tent (BN affine, entropy min.).
Reports per-method macro-F1, attack detection rate (DR), FPR, AUROC and DR per family.
"""
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

DROP = ['FLOW_START_MILLISECONDS', 'FLOW_END_MILLISECONDS', 'IPV4_SRC_ADDR', 'L4_SRC_PORT',
        'IPV4_DST_ADDR', 'L4_DST_PORT', 'DNS_QUERY_ID', 'Label', 'Attack']

def load(path):
    df = pd.read_pickle(path)
    df = df.sort_values('FLOW_START_MILLISECONDS', kind='stable').reset_index(drop=True)
    day = pd.to_datetime(df.FLOW_START_MILLISECONDS, unit='ms').dt.strftime('%m-%d')
    X = df.drop(columns=DROP).to_numpy(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)  # NaN/inf appear in rate columns
    X = np.sign(X) * np.log1p(np.abs(X))
    return X.astype(np.float32), df.Label.to_numpy(np.int64), df.Attack.to_numpy(), day.to_numpy(), df.FLOW_START_MILLISECONDS.to_numpy()

class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, 2))
    def forward(self, x): return self.net(x)

def train_source(Xs, ys, seed, epochs=3, bs=1024):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MLP(Xs.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    w = torch.tensor([1.0, (ys == 0).sum() / max((ys == 1).sum(), 1)], dtype=torch.float32) ** 0.5
    Xt, yt = torch.from_numpy(Xs), torch.from_numpy(ys)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt)); m.train()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(m(Xt[idx]), yt[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    return m

def stream(m0, X, method, bs, lr):
    import copy
    m = copy.deepcopy(m0)
    if method == 'source':
        m.eval()
    else:
        m.train()  # BN uses test-batch statistics
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.track_running_stats = False; mod.running_mean = None; mod.running_var = None
    params = []
    if method == 'tent':
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                params += [mod.weight, mod.bias]
        for p in m.parameters(): p.requires_grad_(False)
        for p in params: p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr)
    probs = np.empty(len(X), np.float32)
    Xt = torch.from_numpy(X)
    for i in range(0, len(X), bs):
        xb = Xt[i:i + bs]
        if len(xb) < 2: m.eval() if method == 'source' else None
        if method == 'tent':
            logits = m(xb)
            p = logits.softmax(1)
            probs[i:i + bs] = p[:, 1].detach().numpy()
            ent = -(p * logits.log_softmax(1)).sum(1).mean()
            opt.zero_grad(); ent.backward(); opt.step()
        else:
            with torch.no_grad():
                probs[i:i + bs] = m(xb).softmax(1)[:, 1].numpy()
    return probs

def metrics(y, p, fam, thr=0.5):
    yh = (p >= thr).astype(int)
    out = dict(macroF1=f1_score(y, yh, average='macro'), DR=yh[y == 1].mean(), FPR=yh[y == 0].mean(),
               AUROC=roc_auc_score(y, p), pred_attack_rate=yh.mean())
    out['DR_family'] = {f: float(yh[fam == f].mean()) for f in np.unique(fam) if f != 'Benign'}
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='unsw_v3.pkl'); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--out', default='results/pilot_unsw.jsonl'); ap.add_argument('--max_train', type=int, default=0)
    ap.add_argument('--burst', action='store_true', help='SIMULATED stress test: within each hour, attack flows are moved into one contiguous burst')
    a = ap.parse_args()
    torch.set_num_threads(2)
    X, y, fam, day, t = load(a.data)
    src = np.isin(day, ['01-22', '01-23']); tgt = day == '02-18'
    mu, sd = X[src].mean(0), X[src].std(0) + 1e-6
    X = (X - mu) / sd
    Xs, ys = X[src], y[src]
    if a.max_train: Xs, ys = Xs[:a.max_train], ys[:a.max_train]
    ti = np.where(tgt)[0]
    if a.burst:
        hour = (t[ti] // 3_600_000)
        ti = ti[np.lexsort((y[ti], hour))]  # per hour: benign first, then all attacks as one burst
    print('source', Xs.shape, ys.mean(), 'target', tgt.sum(), y[tgt].mean(), flush=True)
    for seed in a.seeds:
        t0 = time.time(); m = train_source(Xs, ys, seed); print('trained', seed, f'{time.time()-t0:.0f}s', flush=True)
        for method in ['source', 'bn_adapt', 'tent']:
            p = stream(m, X[ti], method, a.bs, a.lr)
            r = dict(seed=seed, method=method, bs=a.bs, lr=a.lr, burst=a.burst, **metrics(y[ti], p, fam[ti]))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'DR_family'}), flush=True)
            with open(a.out, 'a') as f: f.write(json.dumps(r, default=float) + '\n')
