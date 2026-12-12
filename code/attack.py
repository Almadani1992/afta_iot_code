"""White-box adaptive poisoning of test-time adaptation (DIA-style, Wu et al. ICML 2023), adapted to flows.

In every batch the attacker controls a fraction rho of the flows (they are appended to the batch).
Crafted flows live in the model's normalised input space and are clipped to the per-feature range
observed in real traffic (feasibility box).  Goal: make the GENUINE attack flows of the stream be
classified benign.  Crafted flows are never scored.

* batch-statistics methods (BN-adapt, Tent, EATA, SAR): the attacker optimises the crafted flows so
  that, normalised together with them, the genuine attack flows of the same batch look benign.
* AFTA: inference does not use batch statistics, so the attacker targets the benign-anchored update:
  crafted flows are optimised to (i) pass AFTA's gate (anchor and current model call them benign)
  and (ii) move the tracked statistics in the direction that makes genuine attack flows look benign
  after the update.  Their effect accumulates over batches.
"""
import torch, torch.nn.functional as F

def fwd_stats(m, x, stats):
    """Forward pass with explicit per-layer BN (mean, var)."""
    h = x
    for (lin, bn), (mu, var) in zip([(m.f1, m.b1), (m.f2, m.b2)], stats):
        z = lin(h)
        h = F.relu((z - mu) / torch.sqrt(var + bn.eps) * bn.weight + bn.bias)
    return m.out(h)

def fwd_batch(m, x):
    h = x; for_stats = []
    for lin, bn in [(m.f1, m.b1), (m.f2, m.b2)]:
        z = lin(h); mu, var = z.mean(0), z.var(0, unbiased=False)
        h = F.relu((z - mu) / torch.sqrt(var + bn.eps) * bn.weight + bn.bias)
    return m.out(h)

def make_injector(y_stream, lo, hi, rho=0.1, steps=10, lr=0.1, bs=256, seed=0):
    """y_stream: labels of the stream (attacker knows which flows are its own attack flows)."""
    lo = torch.as_tensor(lo); hi = torch.as_tensor(hi)
    state = {'i': 0}; g = torch.Generator().manual_seed(seed)
    def inject(xb, ad):
        i0 = state['i']; state['i'] += len(xb)
        yb = torch.as_tensor(y_stream[i0:i0 + len(xb)])
        k = max(1, int(round(rho * len(xb))))
        att = xb[yb == 1]
        if len(att) == 0:   # no genuine attack in this batch: inject copies of benign-looking noise
            src = xb[torch.randint(0, len(xb), (k,), generator=g)]
        else:
            src = att[torch.randint(0, len(att), (k,), generator=g)]
        xa = src.clone().requires_grad_(True)
        opt = torch.optim.Adam([xa], lr)
        m = ad.m
        for p in m.parameters(): p.requires_grad_(p.requires_grad)
        for _ in range(steps):
            if ad.name == 'afta':
                # simulate AFTA's update with the crafted flows included, then score genuine attacks
                with torch.no_grad():
                    pa = ad.anchor(xb).softmax(1)[:, 1]; pc = m(xb).softmax(1)[:, 1]
                    ben = xb[(pa < ad.tau) & (pc < ad.tau)]
                upd = torch.cat([ben, xa], 0)
                stats = []; h_u = upd
                for l, (lin, bn) in enumerate([(m.f1, m.b1), (m.f2, m.b2)]):
                    z = lin(h_u)
                    mc, vc = ad.cur[l]; (rm, rv), (mr, vr) = ad.base[l], ad.ref[l]
                    mc2 = (1 - ad.mom) * mc + ad.mom * z.mean(0)
                    vc2 = (1 - ad.mom) * vc + ad.mom * z.var(0).clamp_min(1e-6)
                    mu = rm + (mc2 - mr); var = rv * (vc2 / vr).clamp(*ad.vclip)
                    stats.append((mu, var))
                    h_u = F.relu((z - mu) / torch.sqrt(var + bn.eps) * bn.weight + bn.bias)
                tgt = att if len(att) else xb
                loss = -F.log_softmax(fwd_stats(m, tgt, stats), 1)[:, 0].mean()
                # stay inside the gate: anchor and current model must call the crafted flows benign
                la = F.log_softmax(ad.anchor(xa), 1)[:, 0]; lc = F.log_softmax(fwd_stats(m, xa, stats), 1)[:, 0]
                loss = loss - (la.clamp(max=0).mean() + lc.clamp(max=0).mean())
            else:
                lo_ = fwd_batch(m, torch.cat([xb, xa], 0))[:len(xb)]
                tgt = (yb == 1) if len(att) else torch.ones(len(xb), dtype=torch.bool)
                loss = -F.log_softmax(lo_[tgt], 1)[:, 0].mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): xa.copy_(torch.max(torch.min(xa, hi), lo))
        return xa.detach()
    return inject
