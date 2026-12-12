"""Test-time adaptation for federated flow-based IDS: baselines and AFTA.

All methods see the deployment stream once, in time order, in batches; each batch is
first predicted, then (optionally) used for adaptation (prequential protocol).
"""
import copy, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ----------------------------------------------------------------------------- data
def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))

def load_site(path):
    z = np.load(path, allow_pickle=False)
    return dict(Xraw=z['X'], X=signed_log(z['X'].astype(np.float64)).astype(np.float32), y=z['y'].astype(np.int64),
                fam=z['fam'].astype(np.int64), fam_names=[str(s) for s in z['fam_names']], t=z['t'],
                feats=[str(f) for f in z['feats']])

# --------------------------------------------------------------- controlled network-change shifts
def apply_shift(Xraw, y, feats, kind, rng=None):
    """Physically motivated covariate shifts of a deployment network (applied to raw NetFlow fields).
    hop    : one extra router hop on every path (all TTLs - 1).
    tunnel : traffic now carried in a tunnel adding 50 bytes per packet (lengths and byte counters grow).
    rate   : link upgraded 4x (durations and inter-arrival times / 4, throughput * 4).
    newdev : benign traffic now also comes from Linux-based devices (benign TTL 64-ish instead of 32).
    """
    X = Xraw.astype(np.float64).copy(); c = {f: i for i, f in enumerate(feats)}
    if kind == 'hop':
        for f in ['MIN_TTL', 'MAX_TTL']: X[:, c[f]] = np.maximum(X[:, c[f]] - 1, 0)
    elif kind == 'tunnel':
        add = 50.0
        for f in ['LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN']:
            X[:, c[f]] = np.where(X[:, c[f]] > 0, X[:, c[f]] + add, 0)
        X[:, c['IN_BYTES']] += add * X[:, c['IN_PKTS']]; X[:, c['OUT_BYTES']] += add * X[:, c['OUT_PKTS']]
        for f, pk in [('SRC_TO_DST_SECOND_BYTES', 'IN_PKTS'), ('DST_TO_SRC_SECOND_BYTES', 'OUT_PKTS')]:
            X[:, c[f]] = X[:, c[f]] * 1.0  # per-second byte counters also grow; keep proportional below
        dur = np.maximum(X[:, c['FLOW_DURATION_MILLISECONDS']], 1) / 1000.0
        X[:, c['SRC_TO_DST_AVG_THROUGHPUT']] += 8 * add * X[:, c['IN_PKTS']] / dur
        X[:, c['DST_TO_SRC_AVG_THROUGHPUT']] += 8 * add * X[:, c['OUT_PKTS']] / dur
    elif kind == 'rate':
        for f in ['FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT'] + [f for f in feats if '_IAT_' in f]:
            X[:, c[f]] = X[:, c[f]] / 4.0
        for f in ['SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES']:
            X[:, c[f]] = X[:, c[f]] * 4.0
    elif kind == 'newdev':
        b = y == 0
        for f in ['MIN_TTL', 'MAX_TTL']: X[b, c[f]] = X[b, c[f]] + 32
    else:
        raise ValueError(kind)
    return signed_log(X).astype(np.float32)

# ----------------------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.f1, self.b1 = nn.Linear(d, h), nn.BatchNorm1d(h)
        self.f2, self.b2 = nn.Linear(h, h), nn.BatchNorm1d(h)
        self.out = nn.Linear(h, 2)
    def forward(self, x):
        h = F.relu(self.b1(self.f1(x)))
        h = F.relu(self.b2(self.f2(h)))
        return self.out(h)
    def bns(self):
        return [self.b1, self.b2]

def class_weight(y):
    pos = max(int((y == 1).sum()), 1); neg = max(int((y == 0).sum()), 1)
    return torch.tensor([1.0, (neg / pos)], dtype=torch.float32).sqrt()

def fedavg(clients, d, rounds=15, local_steps=200, bs=512, lr=1e-3, seed=0, log=None):
    """clients: list of (X, y). FedAvg over all parameters and BN buffers, weighted by size."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    g = MLP(d)
    sizes = np.array([len(c[1]) for c in clients], float); wts = sizes / sizes.sum()
    for r in range(rounds):
        states = []
        for (X, y) in clients:
            m = copy.deepcopy(g); m.train()
            opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
            cw = class_weight(y)
            for s in range(local_steps):
                idx = rng.integers(0, len(y), bs)
                loss = F.cross_entropy(m(torch.from_numpy(X[idx])), torch.from_numpy(y[idx]), weight=cw)
                opt.zero_grad(); loss.backward(); opt.step()
            states.append(m.state_dict())
        new = {}
        for k in states[0]:
            if states[0][k].dtype in (torch.int64, torch.long):
                new[k] = states[0][k]
            else:
                new[k] = sum(w * s[k].float() for w, s in zip(wts, states))
        g.load_state_dict(new)
        if log: log(f'round {r+1}/{rounds}')
    g.eval()
    return g

# ----------------------------------------------------------------------------- helpers
def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)

def set_bn_batchstats(m):
    """BN layers normalise with the statistics of the current test batch (BN-adapt / Tent)."""
    m.train()
    for bn in m.bns():
        bn.track_running_stats = False; bn.running_mean = None; bn.running_var = None
    return m

def affine_params(m):
    ps = []
    for bn in m.bns(): ps += [bn.weight, bn.bias]
    for p in m.parameters(): p.requires_grad_(False)
    for p in ps: p.requires_grad_(True)
    return ps

# ----------------------------------------------------------------------------- adapters
class Source:
    name = 'source'
    def __init__(self, m0, **kw): self.m = copy.deepcopy(m0).eval()
    @torch.no_grad()
    def step(self, x): return self.m(x).softmax(1)[:, 1]

class BNAdapt(Source):
    name = 'bn_adapt'
    def __init__(self, m0, **kw): self.m = set_bn_batchstats(copy.deepcopy(m0))

class Tent:
    name = 'tent'
    def __init__(self, m0, lr=1e-3, **kw):
        self.m = set_bn_batchstats(copy.deepcopy(m0)); self.opt = torch.optim.Adam(affine_params(self.m), lr)
    def step(self, x):
        lo = self.m(x); p = lo.softmax(1)[:, 1].detach()
        loss = entropy(lo).mean(); self.opt.zero_grad(); loss.backward(); self.opt.step()
        return p

class EATA:
    """EATA without the Fisher regulariser: reliable (low-entropy) and non-redundant samples only."""
    name = 'eata'
    def __init__(self, m0, lr=1e-3, e_margin=0.4 * math.log(2), d_margin=0.05, **kw):
        self.m = set_bn_batchstats(copy.deepcopy(m0)); self.opt = torch.optim.Adam(affine_params(self.m), lr)
        self.e0, self.d0, self.mp = e_margin, d_margin, None
    def step(self, x):
        lo = self.m(x); pr = lo.softmax(1); p = pr[:, 1].detach(); ent = entropy(lo)
        keep = ent < self.e0
        if self.mp is not None:
            keep &= (F.cosine_similarity(pr, self.mp.unsqueeze(0), 1).abs() < 1 - self.d0)
        if keep.any():
            w = 1.0 / torch.exp(ent[keep].detach() - self.e0)
            loss = (ent[keep] * w).mean(); self.opt.zero_grad(); loss.backward(); self.opt.step()
            mp = pr[keep].detach().mean(0)
            self.mp = mp if self.mp is None else 0.9 * self.mp + 0.1 * mp
        return p

class SAR:
    """Sharpness-aware, reliable entropy minimisation with model recovery (Niu et al., 2023)."""
    name = 'sar'
    def __init__(self, m0, lr=1e-3, e_margin=0.4 * math.log(2), rho=0.05, reset_th=0.2, **kw):
        self.m0 = copy.deepcopy(m0)
        self.e0, self.rho, self.reset_th, self.lr = e_margin, rho, reset_th, lr
        self._reset(); self.ema = None
    def _reset(self):
        self.m = set_bn_batchstats(copy.deepcopy(self.m0)); self.ps = affine_params(self.m)
        self.opt = torch.optim.SGD(self.ps, self.lr * 10, momentum=0.9)
    def step(self, x):
        lo = self.m(x); p = lo.softmax(1)[:, 1].detach(); ent = entropy(lo); keep = ent < self.e0
        if keep.any():
            loss = ent[keep].mean(); self.opt.zero_grad(); loss.backward()
            gn = torch.norm(torch.stack([q.grad.norm() for q in self.ps if q.grad is not None]))
            eps = []
            with torch.no_grad():
                for q in self.ps:
                    e = self.rho * q.grad / (gn + 1e-12); q.add_(e); eps.append(e)
            ent2 = entropy(self.m(x)); keep2 = ent2 < self.e0
            self.opt.zero_grad()
            if keep2.any():
                l2 = ent2[keep2].mean(); l2.backward()
                with torch.no_grad():
                    for q, e in zip(self.ps, eps): q.sub_(e)
                self.opt.step()
                v = float(l2)
                self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
                if self.ema < self.reset_th * self.e0:  # collapse indicator -> recover
                    self._reset(); self.ema = None
            else:
                with torch.no_grad():
                    for q, e in zip(self.ps, eps): q.sub_(e)
        return p

class NOTEStyle:
    """NOTE-style: prediction-balanced reservoir memory; BN statistics from memory, Tent on memory."""
    name = 'note'
    def __init__(self, m0, lr=1e-3, mem=512, **kw):
        self.m = copy.deepcopy(m0); self.ps = affine_params(self.m); self.opt = torch.optim.Adam(self.ps, lr)
        self.cap = mem; self.mem = {0: [], 1: []}; self.seen = {0: 0, 1: 0}; self.rng = np.random.default_rng(0)
        self.mom = 0.1
    def _add(self, x, c):
        self.seen[c] += 1; L = self.mem[c]; per = self.cap // 2
        if len(L) < per: L.append(x)
        else:
            j = self.rng.integers(0, self.seen[c])
            if j < per: L[j] = x
    def step(self, x):
        self.m.eval()
        with torch.no_grad(): lo = self.m(x)
        p = lo.softmax(1)[:, 1]; yh = lo.argmax(1)
        for xi, c in zip(x, yh.tolist()): self._add(xi, c)
        M = torch.stack(self.mem[0] + self.mem[1])
        if len(M) >= 32:
            self.m.train()
            for bn in self.m.bns(): bn.momentum = self.mom
            loss = entropy(self.m(M)).mean(); self.opt.zero_grad(); loss.backward(); self.opt.step()
            self.m.eval()
        return p

@torch.no_grad()
def bn_input_stats(m, X, bs=8192):
    """Per BN layer: mean and second moment of the pre-BN activations of X under eval-mode m."""
    m = copy.deepcopy(m).eval(); acc = None; n = 0
    for i in range(0, len(X), bs):
        h = torch.from_numpy(X[i:i + bs]); cur = []
        for lin, bn in [(m.f1, m.b1), (m.f2, m.b2)]:
            z = lin(h); cur.append((z.double().sum(0), (z.double() ** 2).sum(0))); h = F.relu(bn(z))
        acc = cur if acc is None else [(a[0] + c[0], a[1] + c[1]) for a, c in zip(acc, cur)]
        n += len(h)
    return [(s1 / n, s2 / n) for s1, s2 in acc], n

def combine_stats(stats_list):
    """Size-weighted federated average of per-layer (mean, second moment) statistics."""
    tot = sum(n for _, n in stats_list); L = len(stats_list[0][0]); out = []
    for l in range(L):
        s1 = sum(st[l][0] * n for st, n in stats_list) / tot
        s2 = sum(st[l][1] * n for st, n in stats_list) / tot
        out.append((s1.float(), (s2 - s1 ** 2).clamp_min(1e-6).float()))
    return out

def to_meanvar(stats):
    st, n = stats
    return [(s1.float(), (s2 - s1 ** 2).clamp_min(1e-6).float()) for s1, s2 in st]

class AFTA:
    """Attack-aware federated test-time adaptation (ours).

    * Inference always uses fixed-per-batch BN statistics (eval mode): a flow's score never depends
      on the other flows of its batch, so an attack burst cannot re-normalise itself.
    * Benign-anchored drift correction: the client tracks (EMA) the statistics of the pre-BN
      activations of flows that BOTH the frozen source model (anchor) and the current model call
      benign with confidence, and shifts/rescales the source BN statistics by the drift of this
      benign population relative to a benign reference (local source benign, or, for a new client,
      the federated benign reference aggregated by the server).
    * Burst guard: no update if the anchor flags more than `burst` of the batch as attack.
    * Sustained-attack freeze: if the long-run (EMA) share of batches passing the guard falls below
      `freeze`, the site is treated as under sustained attack and adaptation is paused.
    * The per-batch movement is bounded by the EMA momentum `mom`.
    """
    name = 'afta'
    def __init__(self, m0, ref=None, tau=0.3, mom=0.01, burst=0.5, n_min=16, gate='both',
                 use_guard=True, vclip=(0.25, 4.0), freeze=0.5, freeze_mom=0.02, **kw):
        assert ref is not None, 'AFTA needs benign reference statistics'
        self.anchor = copy.deepcopy(m0).eval(); self.m = copy.deepcopy(m0).eval()
        self.tau, self.mom, self.burst, self.n_min = tau, mom, burst, n_min
        self.gate, self.use_guard, self.vclip = gate, use_guard, vclip
        self.base = [(bn.running_mean.clone(), bn.running_var.clone()) for bn in self.m.bns()]
        self.ref = [(mu.clone(), v.clone()) for mu, v in ref]
        self.cur = [(mu.clone(), v.clone()) for mu, v in ref]
        self.n_updates = 0; self.n_batches = 0
        self.freeze, self.freeze_mom, self.pass_rate = freeze, freeze_mom, 1.0

    @torch.no_grad()
    def _apply(self):
        for bn, (rm, rv), (mr, vr), (mc, vc) in zip(self.m.bns(), self.base, self.ref, self.cur):
            bn.running_mean.copy_(rm + (mc - mr))
            bn.running_var.copy_(rv * (vc / vr).clamp(*self.vclip))

    @torch.no_grad()
    def _update(self, xs):
        h = xs
        for l, (lin, bn) in enumerate([(self.m.f1, self.m.b1), (self.m.f2, self.m.b2)]):
            z = lin(h)
            mc, vc = self.cur[l]
            mc.mul_(1 - self.mom).add_(self.mom * z.mean(0))
            vc.mul_(1 - self.mom).add_(self.mom * z.var(0, unbiased=True).clamp_min(1e-6))
            self._apply()
            h = F.relu(bn(z))

    def step(self, x):
        self.n_batches += 1
        with torch.no_grad():
            p = self.m(x).softmax(1)[:, 1]
            pa = self.anchor(x).softmax(1)[:, 1]
        passed = float((pa >= 0.5).float().mean()) <= self.burst
        # sustained-attack freeze: long-run share of batches that pass the burst guard
        self.pass_rate = (1 - self.freeze_mom) * self.pass_rate + self.freeze_mom * float(passed)
        if self.use_guard and not passed:
            return p
        if self.freeze > 0 and self.pass_rate < self.freeze:
            return p
        if self.gate == 'both': sel = (pa < self.tau) & (p < self.tau)
        elif self.gate == 'current': sel = p < self.tau
        elif self.gate == 'anchor': sel = pa < self.tau
        else: sel = torch.ones_like(p, dtype=torch.bool)  # 'none': every flow of a non-burst batch
        if int(sel.sum()) >= self.n_min:
            self._update(x[sel]); self.n_updates += 1
        return p

METHODS = {c.name: c for c in [Source, BNAdapt, Tent, EATA, SAR, NOTEStyle, AFTA]}

def run_stream(adapter, X, bs=256, inject=None):
    """Prequential pass. `inject(x_batch, adapter) -> x_extra` lets an attacker append crafted flows."""
    out = np.empty(len(X), np.float32); Xt = torch.from_numpy(X)
    for i in range(0, len(X), bs):
        xb = Xt[i:i + bs]
        if len(xb) < 8:  # tiny tail batch: predict with the current model, no adaptation
            out[i:i + bs] = run_eval(adapter.m, xb); continue
        if inject is not None:
            xa = inject(xb, adapter)
            p = adapter.step(torch.cat([xb, xa], 0))[:len(xb)]
        else:
            p = adapter.step(xb)
        out[i:i + bs] = p.detach().numpy()
    return out

@torch.no_grad()
def run_eval(m, x):
    was = m.training
    if any(bn.running_mean is None for bn in m.bns()):
        r = m(torch.cat([x, x], 0))[:len(x)]
    else:
        m.eval(); r = m(x)
        if was: m.train()
    return r.softmax(1)[:, 1].numpy()
