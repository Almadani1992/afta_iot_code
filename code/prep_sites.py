"""Build time-ordered, uniformly thinned site files from the official NF-v3 CSVs.

Uniform Bernoulli thinning keeps the time order, class priors and burst structure of the
original capture while making CPU experiments feasible.  Output: <site>.npz with
X (raw 46 features, float32), y (0/1), fam (int code), fam_names, t (ms).
"""
import argparse, json, zipfile, io
import numpy as np, pandas as pd

DROP = ['FLOW_START_MILLISECONDS', 'FLOW_END_MILLISECONDS', 'IPV4_SRC_ADDR', 'L4_SRC_PORT',
        'IPV4_DST_ADDR', 'L4_DST_PORT', 'DNS_QUERY_ID', 'Label', 'Attack']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True); ap.add_argument('--site', required=True)
    ap.add_argument('--keep', type=float, required=True, help='Bernoulli keep probability')
    ap.add_argument('--out', default='sites'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    zf = zipfile.ZipFile(a.zip)
    name = [n for n in zf.namelist() if n.endswith('.csv') and 'NF-' in n.split('/')[-1]][0]
    parts, cols, n_total = [], None, 0
    with zf.open(name) as fh:
        for ch in pd.read_csv(fh, chunksize=1_000_000, low_memory=False):
            n_total += len(ch)
            ch = ch[rng.random(len(ch)) < a.keep]
            parts.append(ch)
            print(name, n_total, flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values('FLOW_START_MILLISECONDS', kind='stable').reset_index(drop=True)
    feats = [c for c in df.columns if c not in DROP]
    X = df[feats].to_numpy(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    fam_names = sorted(df.Attack.astype(str).unique())
    fam = df.Attack.astype(str).map({f: i for i, f in enumerate(fam_names)}).to_numpy(np.int16)
    np.savez_compressed(f'{a.out}/{a.site}.npz', X=X, y=df.Label.to_numpy(np.int8), fam=fam,
                        fam_names=np.array(fam_names), t=df.FLOW_START_MILLISECONDS.to_numpy(np.int64),
                        feats=np.array(feats))
    meta = dict(site=a.site, source_file=name, rows_in_release=n_total, keep=a.keep, rows_kept=len(df),
                attack_rate=float(df.Label.mean()),
                family_counts=df.Attack.value_counts().to_dict())
    json.dump(meta, open(f'{a.out}/{a.site}.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))

if __name__ == '__main__':
    main()
