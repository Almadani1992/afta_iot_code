"""Generate every number, table and figure of the paper from the raw result files.
Run from the repository root:  python3 paper/make_results.py
"""
import json, collections, os, sys
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results'; G = 'paper/gen'; F = 'paper/figs'
os.makedirs(G, exist_ok=True); os.makedirs(F, exist_ok=True)
NAMES = {'source': 'Source', 'bn_adapt': 'BN-adapt', 'tent': 'Tent', 'eata': 'EATA', 'sar': 'SAR',
         'note': 'NOTE-style', 'afta': 'AFTA (ours)'}
ORDER = ['source', 'bn_adapt', 'tent', 'eata', 'sar', 'note', 'afta']
SITE = {'unsw': 'UNSW-NB15', 'botiot': 'BoT-IoT', 'toniot': 'ToN-IoT'}
SHIFTS = ['none', 'hop', 'tunnel', 'rate', 'newdev']
SHN = {'none': 'Natural', 'hop': 'Hop', 'tunnel': 'Tunnel', 'rate': 'Rate', 'newdev': 'New dev.', 'burst': 'Burst'}
macros = {}

def load(f):
    p = f'{R}/{f}'
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))
def M(name, val):
    name = ''.join(DIG.get(ch, ch) for ch in name if ch.isalnum())
    macros[name] = val

def pct(x, d=1):
    return f'{100 * x:.{d}f}'

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj

def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); b = p / 10 ** e
        return f'\\ensuremath{{{b:.1f}\\times10^{{{e}}}}}'
    return f'{p:.3f}'

main = load('main.jsonl')
sites = [s for s in ['unsw', 'botiot', 'toniot'] if any(r['target'] == s for r in main)]

# ------------------------------------------------------------------ condition table
def cond_of(r):
    return 'burst' if r['scenario'] == 'burst' else r['shift']

tab = collections.defaultdict(list)   # (cond, site, method) -> list of row dicts
for r in main:
    tab[(cond_of(r), r['target'], r['method'])].append(r)
conds = [c for c in SHIFTS + ['burst'] if any(k[0] == c for k in tab)]

def mean(cond, site, meth, key='BA'):
    v = [r[key] for r in tab[(cond, site, meth)]]
    return (np.mean(v), np.std(v), len(v)) if v else (np.nan, np.nan, 0)

# main BA table: rows methods, columns (site x condition), plus mean and worst
lines = []
colspec = 'l' + 'c' * (len(conds) * len(sites)) + 'cc'
hdr1 = ' & ' + ' & '.join(f'\\multicolumn{{{len(conds)}}}{{c}}{{{SITE[s]}}}' for s in sites) + ' & \\multicolumn{2}{c}{All}\\\\'
cm = ' '.join(f'\\cmidrule(lr){{{2 + i * len(conds)}-{1 + (i + 1) * len(conds)}}}' for i in range(len(sites))) + f' \\cmidrule(lr){{{2 + len(sites) * len(conds)}-{3 + len(sites) * len(conds)}}}'
hdr2 = 'Method & ' + ' & '.join(SHN[c] for s in sites for c in conds) + ' & Mean & Worst\\\\'
best = {}
for s in sites:
    for c in conds:
        vals = {m: mean(c, s, m)[0] for m in ORDER}
        best[(s, c)] = max(v for v in vals.values() if not np.isnan(v))
summary = {}
for m in ORDER:
    cells = []; allv = []
    for s in sites:
        for c in conds:
            mu, sd, n = mean(c, s, m)
            allv.append(mu)
            cell = pct(mu) if n else '--'
            if n and pct(mu) == pct(best[(s, c)]): cell = f'\\textbf{{{cell}}}'
            cells.append(cell)
    a = np.array(allv, float)
    summary[m] = (np.nanmean(a), np.nanmin(a))
    cells += [pct(np.nanmean(a)), pct(np.nanmin(a))]
    lines.append(f'{NAMES[m]} & ' + ' & '.join(cells) + '\\\\')
bm = max(v[0] for v in summary.values()); bw = max(v[1] for v in summary.values())
lines = [l.replace(f'& {pct(bm)} & ', f'& \\textbf{{{pct(bm)}}} & ') if l.split('&')[-2].strip() == pct(bm) else l for l in lines]
lines = [l[:-2].rsplit('&', 1)[0] + f'& \\textbf{{{pct(bw)}}}\\\\' if l[:-2].rsplit('&', 1)[1].strip() == pct(bw) else l for l in lines]
with open(f'{G}/tab_main.tex', 'w') as f:
    f.write('\\begin{table*}[t]\n\\centering\\small\n\\caption{Balanced accuracy (\\%) of all methods on the test streams (mean of five seeds).}\\label{tab:main}\n')
    f.write('\\setlength{\\tabcolsep}{3.2pt}\n')
    f.write(f'\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{hdr1}\n{cm}\n{hdr2}\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
for m in ORDER:
    k = NAMES[m].split()[0].replace('-', '')
    M(f'Mean{k}', pct(summary[m][0])); M(f'Worst{k}', pct(summary[m][1]))

# DR / FPR detail for natural and burst
det = []
for m in ORDER:
    cells = []
    for s in sites:
        for c in [c for c in ['none', 'burst'] if c in conds]:
            dr = mean(c, s, m, 'DR'); fp = mean(c, s, m, 'FPR')
            cells += [f'{pct(dr[0])}', f'{pct(fp[0], 2)}']
        if s == 'botiot':
            nv = mean('none', s, m, 'DR_novel'); cells.append(pct(nv[0]))
    det.append(f'{NAMES[m]} & ' + ' & '.join(cells) + '\\\\')
dc = [c for c in ['none', 'burst'] if c in conds]
hdr = []
for s in sites:
    for c in dc: hdr += [f'DR$_{{\\text{{{SHN[c]}}}}}$', f'FPR$_{{\\text{{{SHN[c]}}}}}$']
    if s == 'botiot': hdr.append('DR$_{\\text{novel}}$')
ncol = {s: 2 * len(dc) + (1 if s == 'botiot' else 0) for s in sites}
h1 = ' & ' + ' & '.join(f'\\multicolumn{{{ncol[s]}}}{{c}}{{{SITE[s]}}}' for s in sites) + '\\\\'
with open(f'{G}/tab_detail.tex', 'w') as f:
    f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{Detection rate and false-positive rate (\\%) under the natural and burst conditions.}\\label{tab:detail}\n\\setlength{\\tabcolsep}{2.5pt}\n')
    f.write(f'\\begin{{tabular}}{{l{"c" * sum(ncol.values())}}}\n\\toprule\n{h1}\nMethod & ' + ' & '.join(hdr) + '\\\\\n\\midrule\n' + '\n'.join(det) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# macros for text
for s in sites:
    for c in conds:
        for m in ORDER:
            for key in ['BA', 'DR', 'FPR']:
                mu = mean(c, s, m, key)[0]
                nm = f'{key}{s.capitalize()}{c.capitalize()}{NAMES[m].split()[0].replace("-", "")}'
                M(nm, pct(mu, 2 if key == 'FPR' else 1))
    nv = {m: mean('none', s, m, 'DR_novel')[0] for m in ORDER}
    for m in ORDER:
        if not np.isnan(nv[m]): M(f'Novel{s.capitalize()}{NAMES[m].split()[0].replace("-", "")}', pct(nv[m]))

# ------------------------------------------------------------------ cost (CPU seconds per 100k flows, natural streams)
for m in ORDER:
    v = [r['secs'] / r['n'] * 1e5 for r in main if r['method'] == m and r['scenario'] == 'temporal' and r['shift'] == 'none']
    if v: M(f'Cost{NAMES[m].split()[0].replace("-", "")}', f'{np.median(v):.1f}')

# ------------------------------------------------------------------ paired tests (AFTA vs each baseline, BA)
stats = []
for m in ORDER:
    if m == 'afta': continue
    a, b = [], []
    for s in sites:
        for c in conds:
            ra = {r['seed']: r['BA'] for r in tab[(c, s, 'afta')]}; rb = {r['seed']: r['BA'] for r in tab[(c, s, m)]}
            for sd in sorted(set(ra) & set(rb)): a.append(ra[sd]); b.append(rb[sd])
    a, b = np.array(a), np.array(b)
    if len(a) == 0: continue
    p = wilcoxon(a, b, alternative='greater').pvalue if np.any(a != b) else 1.0
    stats.append([m, len(a), np.mean(a - b), np.mean(a > b), np.mean(a < b), p])
adj = holm([s[-1] for s in stats])
rows = []
for s, pa in zip(stats, adj):
    rows.append(f'AFTA vs.\\ {NAMES[s[0]]} & {s[1]} & {100 * s[2]:+.1f} & {100 * s[3]:.0f} & {100 * s[4]:.0f} & {fmt_p(pa)}\\\\')
    M(f'PHolm{NAMES[s[0]].split()[0].replace("-", "")}', fmt_p(pa)); M(f'Win{NAMES[s[0]].split()[0].replace("-", "")}', f'{100 * s[3]:.0f}')
    M(f'Delta{NAMES[s[0]].split()[0].replace("-", "")}', f'{100 * s[2]:+.1f}')
    M(f'AbsDelta{NAMES[s[0]].split()[0].replace("-", "")}', f'{abs(100 * s[2]):.1f}')
with open(f'{G}/tab_stats.tex', 'w') as f:
    f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{Paired comparison of AFTA with each method.}\\label{tab:stats}\n')
    f.write('\\begin{tabular}{lccccc}\n\\toprule\nComparison & $n$ & $\\Delta$ BA & Win (\\%) & Loss (\\%) & $p_{\\text{Holm}}$\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# ------------------------------------------------------------------ ablation
abl = load('abl.jsonl')
if abl:
    AN = {'afta': 'AFTA (full)', 'afta_nofreeze': 'w/o sustained-attack freeze', 'afta_noguard': 'w/o burst guard and freeze', 'afta_nogate': 'w/o benign anchoring',
          'afta_fedref': 'federated reference', 'afta_mom05': 'momentum $m=0.05$'}
    at = collections.defaultdict(list)
    for r in abl: at[(cond_of(r), r['target'], r['label'])].append(r['BA'])
    ac = [c for c in ['none', 'tunnel', 'newdev', 'burst'] if any(k[0] == c for k in at)]
    lines = []
    for lab in AN:
        cells = []; vv = []
        for s in sites:
            for c in ac:
                v = at.get((c, s, lab), [])
                cells.append(pct(np.mean(v)) if v else '--'); vv.append(np.mean(v) if v else np.nan)
        cells.append(pct(np.nanmin(vv)))
        lines.append(f'{AN[lab]} & ' + ' & '.join(cells) + '\\\\')
        M(f'Abl{lab.replace("_", "")}Worst', pct(np.nanmin(vv)))
        for s in sites:
            for c in ac:
                v = at.get((c, s, lab), [])
                if v: M(f'Abl{lab.replace("_", "")}{s.capitalize()}{c.capitalize()}', pct(np.mean(v)))
    h1 = ' & ' + ' & '.join(f'\\multicolumn{{{len(ac)}}}{{c}}{{{SITE[s]}}}' for s in sites) + ' & \\\\'
    with open(f'{G}/tab_abl.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{Ablation of AFTA (balanced accuracy, \\%, five seeds).}\\label{tab:abl}\n\\setlength{\\tabcolsep}{3pt}\n')
        f.write(f'\\begin{{tabular}}{{l{"c" * (len(ac) * len(sites) + 1)}}}\n\\toprule\n{h1}\nVariant & ' + ' & '.join(SHN[c] for s in sites for c in ac) + ' & Worst\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# ------------------------------------------------------------------ attack
att = load('attack.jsonl')
if att:
    am = ['source', 'bn_adapt', 'tent', 'eata', 'sar', 'afta']
    at = collections.defaultdict(list)
    for r in att: at[(r['attack_rho'], r['method'])].append(r)
    rhos = sorted({r['attack_rho'] for r in att})
    lines = []
    for m in am:
        cells = []
        for rho in rhos:
            v = at[(rho, m)]
            cells += [pct(np.mean([x['DR'] for x in v])) if v else '--', pct(np.mean([x['FPR'] for x in v]), 2) if v else '--']
            if v:
                M(f'Att{NAMES[m].split()[0].replace("-", "")}R{int(rho * 100)}', pct(np.mean([x['DR'] for x in v])))
                M(f'AttFPR{NAMES[m].split()[0].replace("-", "")}R{int(rho * 100)}', pct(np.mean([x['FPR'] for x in v]), 1))
                M(f'AttBA{NAMES[m].split()[0].replace("-", "")}R{int(rho * 100)}', pct(np.mean([x['BA'] for x in v])))
        lines.append(f'{NAMES[m]} & ' + ' & '.join(cells) + '\\\\')
    h1 = ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{$\\rho={rho:g}$}}' for rho in rhos) + '\\\\'
    with open(f'{G}/tab_attack.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{White-box adaptive poisoning on UNSW-NB15 (DR and FPR, \\%, three seeds).}\\label{tab:attack}\n\\setlength{\\tabcolsep}{3pt}\n')
        f.write(f'\\begin{{tabular}}{{l{"cc" * len(rhos)}}}\n\\toprule\n{h1}\nMethod & ' + ' & '.join(['DR', 'FPR'] * len(rhos)) + '\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# ------------------------------------------------------------------ cross-site
cr = load('cross.jsonl')
if cr:
    ct = collections.defaultdict(list)
    for r in cr: ct[(r['target'], r['method'])].append(r)
    lines = []
    for m in ORDER:
        cells = []
        for s in sites:
            v = ct[(s, m)]
            cells += [pct(np.mean([x['BA'] for x in v])) if v else '--', f'{np.mean([x["AUROC"] for x in v]):.2f}' if v else '--']
        lines.append(f'{NAMES[m]} & ' + ' & '.join(cells) + '\\\\')
        for s in sites:
            v = ct[(s, m)]
            if v: M(f'Cross{s.capitalize()}{NAMES[m].split()[0].replace("-", "")}', pct(np.mean([x['BA'] for x in v])))
    h1 = ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{SITE[s]} (new)}}' for s in sites) + '\\\\'
    with open(f'{G}/tab_cross.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{Cross-site onboarding (BA and AUROC, five seeds).}\\label{tab:cross}\n')
        f.write(f'\\begin{{tabular}}{{l{"cc" * len(sites)}}}\n\\toprule\n{h1}\nMethod & ' + ' & '.join(['BA', 'AUROC'] * len(sites)) + '\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

# ------------------------------------------------------------------ figures
# MATLAB-like style: boxed axes, inward ticks, serif font, markers + dash styles, hatched black-edged bars
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                     'axes.grid': False, 'legend.frameon': True, 'legend.edgecolor': 'black', 'legend.fancybox': False,
                     'legend.framealpha': 1.0, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
MC = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']
COL = {'source': 'black', 'bn_adapt': MC[0], 'tent': MC[1], 'eata': MC[4], 'sar': MC[3], 'note': MC[2], 'afta': MC[6]}
MK = {'source': 's', 'bn_adapt': 'o', 'tent': 'v', 'eata': '^', 'sar': 'd', 'note': '<', 'afta': 'p'}
LS = {'source': '-', 'bn_adapt': '--', 'tent': ':', 'eata': '-.', 'sar': (0, (5, 1, 1, 1, 1, 1)), 'note': (0, (3, 1)), 'afta': '-'}
def mfc(c): return dict(markerfacecolor='white', markeredgecolor=c, markeredgewidth=1.0)

# Fig: mean vs worst-case BA
from matplotlib.patches import Patch
fig, ax = plt.subplots(figsize=(3.5, 2.5))
x = np.arange(len(ORDER)); w = 0.38
mv = [100 * summary[m][0] for m in ORDER]; wv = [100 * summary[m][1] for m in ORDER]
ax.bar(x - w / 2, mv, w, color='white', edgecolor='black', linewidth=0.7, hatch='////', label='Mean over conditions')
ax.bar(x + w / 2, wv, w, color='0.65', edgecolor='black', linewidth=0.7, hatch='\\\\\\\\', label='Worst condition')
ax.set_xticks(x); ax.set_xticklabels([NAMES[m].replace(' (ours)', '\n(ours)').replace('NOTE-style', 'NOTE-\nstyle').replace('BN-adapt', 'BN-\nadapt') for m in ORDER], fontsize=7)
ax.set_xlim(-0.6, len(ORDER) - 0.4)
ax.set_ylabel('Balanced accuracy (%)'); ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20))
ax.legend(loc='upper center', ncol=2, fontsize=7)
fig.tight_layout(); fig.savefig(f'{F}/meanworst.pdf'); plt.close(fig)

# Fig: timeline traces
if os.path.exists(f'{R}/trace.json') and 'groups' in json.load(open(f'{R}/trace.json'))['botiot']:
    tr = json.load(open(f'{R}/trace.json'))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={'width_ratios': [1, 1.25]})
    d = tr['unsw']; n = len(d['attack_frac']); xx = np.arange(1, n + 1)
    ax = axs[0]
    for m in ['source', 'bn_adapt', 'tent', 'afta']:
        yv = np.array([np.nan if v is None else 100 * v for v in d[m]])
        ax.plot(xx, yv, ls=LS[m], marker=MK[m], ms=4.5, color=COL[m], lw=1.1, label=NAMES[m], **mfc(COL[m]))
    ax.set_xlabel('Hour of the test capture (one attack burst each)'); ax.set_ylabel('Detection rate (%)')
    ax.set_title('(a) UNSW-NB15, attacks grouped per hour (simulated)', fontsize=8); ax.set_ylim(-3, 105); ax.set_xticks(xx)
    ax.set_xlim(0.5, n + 0.5)
    d = tr['botiot']; xb = np.array([g[0] for g in d['groups']]) / 1000
    ax = axs[1]
    ax.fill_between(xb, 0, 100 * np.array(d['attack_frac']), step='post', color='0.88', linewidth=0, label='Attack share')
    every = max(1, len(xb) // 10)
    for m in ['source', 'bn_adapt', 'tent', 'afta']:
        yv = np.array([np.nan if v is None else 100 * v for v in d[m]])
        ax.plot(xb, yv, ls=LS[m], marker=MK[m], markevery=every, ms=4.5, color=COL[m], lw=1.1, label=NAMES[m], **mfc(COL[m]))
    ax.set_title('(b) BoT-IoT, natural order', fontsize=8); ax.set_xlabel('Flows in test stream ($\\times 10^3$)'); ax.set_ylim(-3, 105)
    ax.set_xlim(xb.min(), xb.max())
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{F}/trace.pdf'); plt.close(fig)

# Fig: attack DR and FPR vs rho
if att:
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for m in ['source', 'bn_adapt', 'tent', 'eata', 'sar', 'afta']:
        for ax, key, sc in [(axs[0], 'DR', 100), (axs[1], 'FPR', 100)]:
            ys = [sc * np.mean([x[key] for x in at[(rho, m)]]) for rho in rhos]
            ax.plot(rhos, ys, ls=LS[m], marker=MK[m], ms=5, color=COL[m], label=NAMES[m], lw=1.1, **mfc(COL[m]))
    axs[0].set_ylabel('DR on genuine attacks (%)'); axs[0].set_ylim(-3, 105)
    axs[1].set_ylabel('FPR on genuine benign flows (%)')
    axs[0].set_title('(a) Detection rate', fontsize=8); axs[1].set_title('(b) False-positive rate', fontsize=8)
    for ax in axs:
        ax.set_xlabel('Injected fraction $\\rho$'); ax.set_xticks(rhos)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=6, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{F}/attack.pdf'); plt.close(fig)

# ------------------------------------------------------------------ data table
meta = {s: json.load(open(f'sites/{s}.json')) for s in sites}
sys.path.insert(0, 'code')
from run_exp import split
rows = []
for s in sites:
    z = np.load(f'sites/{s}.npz'); y = z['y']; fn = z['fam_names']; fam = z['fam']
    src, dev, test = split(s, dict(t=z['t'], y=y))
    fam_src = sorted({str(fn[f]) for f in np.unique(fam[src])} - {'Benign'})
    fam_test = sorted({str(fn[f]) for f in np.unique(fam[test])} - {'Benign'})
    novel = [f for f in fam_test if f not in fam_src]
    rows.append(f'{SITE[s]} & {meta[s]["rows_in_release"]:,} & {meta[s]["rows_kept"]:,} & {len(src):,} ({pct(y[src].mean())}) & {len(dev):,} & {len(test):,} ({pct(y[test].mean())}) & {len(fam_test)} ({len(novel)})\\\\')
    M(f'NTest{s.capitalize()}', f'{len(test):,}'); M(f'NBenTest{s.capitalize()}', f'{int((y[test] == 0).sum()):,}')
    M(f'AttTest{s.capitalize()}', pct(y[test].mean())); M(f'AttSrc{s.capitalize()}', pct(y[src].mean()))
with open(f'{G}/tab_data.tex', 'w') as f:
    f.write('\\begin{table*}[t]\n\\centering\\small\n\\caption{Data used in the experiments.}\\label{tab:data}\n')
    f.write('\\begin{tabular}{lrrrrrc}\n\\toprule\nSite & Release & Kept & Source (attack \\%) & Dev. & Test (attack \\%) & Families (novel)\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')

with open(f'{G}/numbers.tex', 'w') as f:
    for k, v in sorted(macros.items()):
        f.write(f'\\newcommand{{\\N{k}}}{{{v}}}\n')
json.dump(macros, open(f'{G}/numbers.json', 'w'), indent=0)
print('macros', len(macros))

# fit wide tables to the text width
for fn in ['tab_main', 'tab_detail', 'tab_abl', 'tab_data', 'tab_stats', 'tab_attack']:
    p = f'{G}/{fn}.tex'
    if os.path.exists(p):
        t = open(p).read()
        if '\\resizebox' not in t:
            t = t.replace('\\begin{tabular}', '\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}').replace('\\end{tabular}', '\\end{tabular}}')
        open(p, 'w').write(t)

# attack ablation macros
aa = load('attack_abl.jsonl')
if aa:
    t = collections.defaultdict(list)
    for r in aa: t[(r['attack_rho'], r['label'])].append(r['DR'])
    for (rho, lab), v in t.items():
        M(f'AttAbl{lab.replace("_", "")}R{int(round(rho * 100))}', pct(np.mean(v)))
    with open(f'{G}/numbers.tex', 'w') as f:
        for k, v in sorted(macros.items()):
            f.write(f'\\newcommand{{\\N{k}}}{{{v}}}\n')

# sensitivity (test streams; NOT used for selection)
se = load('sens.jsonl')
if se:
    SN = {'b0.2': '$\\beta=0.2$', 'b0.35': '$\\beta=0.35$', 'b0.5': '$\\beta=0.5$, $\\tau=0.3$, $\\phi=0.5$ (used)', 'b0.8': '$\\beta=0.8$',
          't0.1': '$\\tau=0.1$', 't0.5': '$\\tau=0.5$', 'f0.25': '$\\phi=0.25$', 'f0.75': '$\\phi=0.75$'}
    st_ = collections.defaultdict(list)
    for r in se: st_[(cond_of(r), r['target'], r['label'])].append(r['BA'])
    sc = [c for c in ['none', 'tunnel', 'newdev', 'burst'] if any(k[0] == c for k in st_)]
    lines = []
    for lab in SN:
        cells = []; vv = []
        for s_ in sites:
            for c in sc:
                v = st_.get((c, s_, lab), [])
                cells.append(pct(np.mean(v)) if v else '--'); vv.append(np.mean(v) if v else np.nan)
        cells.append(pct(np.nanmin(vv)) if not np.all(np.isnan(vv)) else '--')
        lines.append(f'{SN[lab]} & ' + ' & '.join(cells) + '\\\\')
    h1 = ' & ' + ' & '.join(f'\\multicolumn{{{len(sc)}}}{{c}}{{{SITE[s_]}}}' for s_ in sites) + ' & \\\\'
    with open(f'{G}/tab_sens.tex', 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{Sensitivity of AFTA to its thresholds (BA in \\%, three seeds).}\\label{tab:sens}\n\\resizebox{\\linewidth}{!}{%\n')
        f.write(f'\\begin{{tabular}}{{l{"c" * (len(sc) * len(sites) + 1)}}}\n\\toprule\n{h1}\nSetting & ' + ' & '.join(SHN[c] for s_ in sites for c in sc) + ' & Worst\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n')

# wide tables span both columns in the two-column journal layout
for fn in ['tab_detail', 'tab_abl', 'tab_sens']:
    p_ = f'{G}/{fn}.tex'
    if os.path.exists(p_):
        t = open(p_).read()
        t = t.replace('\\begin{table}[t]', '\\begin{table*}[t]').replace('\\end{table}', '\\end{table*}')
        open(p_, 'w').write(t)
