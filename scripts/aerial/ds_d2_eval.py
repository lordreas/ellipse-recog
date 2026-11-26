"""D2 evaluation (agent "desc", ORACLE): selectivity of the sampled descriptors (``ds_d2.py`` output).

For each model, point set, compression and mode (exact heading, nearest of R = 4 / 8 / 12 / 24 banks, no rotation
handling), on all pairs and on the pairs that pass the direction test (10 deg; the null that matters after
today's test): the threshold on the similarity that keeps 1/2, 1/4, 1/16, 1/64 of the chance pairs and the share of
the true pairs it keeps; the bits (-log2 of the chance share kept) at 90 / 80 / 70% of the true pairs kept; the
area under the curve.

Compressions (no truth used; fitted on the map descriptors and the bank-0 query descriptors of the flight area):
raw (float, cosine); dc (each domain minus its own mean, then cosine); pca16 / pca32 at 8 bits (joint PCA of the
domain-centred descriptors, per-dimension 8-bit codes, cosine of the codes); bin64 / bin128 (signs of the first 64 /
128 PCA numbers; similarity = equal bits). Storage per point in bytes: raw float16 2 C; pcaD 8-bit D; binB B / 8.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_d2_eval.py --models sp25 dS50
Output: results/ds-d2-table.csv (one row per model, point set, compression, mode, filter), and the per-pair
similarities desc/d2/sims_<model>_<pset>.npz.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

KEEP = (2, 4, 16, 64)
SURV = (0.9, 0.8, 0.7)


def fit_compress(fm, fq, rng, nmax=40000):
    """Domain means and a joint PCA basis of the domain-centred descriptors (float64)."""
    fm = fm[rng.choice(len(fm), min(nmax, len(fm)), replace=False)].astype(np.float64)
    fq = fq[rng.choice(len(fq), min(nmax, len(fq)), replace=False)].astype(np.float64)
    mu_m, mu_q = fm.mean(0), fq.mean(0)
    X = np.concatenate([fm - mu_m, fq - mu_q])
    w, V = np.linalg.eigh(X.T @ X / len(X))
    o = np.argsort(-w)
    Xm = fm - mu_m                                      # map side only (no query descriptor used)
    wm, Vm = np.linalg.eigh(Xm.T @ Xm / len(Xm))
    om = np.argsort(-wm)
    return dict(mu_m=mu_m, mu_q=mu_q, mu_j=0.5 * (mu_m + mu_q), V=V[:, o], sd=np.sqrt(np.maximum(w[o], 1e-12)),
                Vm=Vm[:, om], sdm=np.sqrt(np.maximum(wm[om], 1e-12)))


def codes(x, mu, P, kind, dim):
    """Compressed form of descriptors x (n, C)."""
    x = x.astype(np.float64)
    if kind == 'raw':
        return x
    if kind == 'pcam':                                  # mean and basis of the map descriptors only
        s = 127.0 / (4.0 * P['sdm'][:dim])
        return np.clip(np.round(((x - P['mu_m']) @ P['Vm'][:, :dim]) * s), -127, 127)
    if kind == 'pcaj':                                  # one joint mean for both domains (no domain centring)
        xc = x - P['mu_j']
        s = 127.0 / (4.0 * P['sd'][:dim])
        return np.clip(np.round((xc @ P['V'][:, :dim]) * s), -127, 127)
    xc = x - mu
    if kind == 'dc':
        return xc
    z = xc @ P['V'][:, :dim]
    if kind == 'pca':
        s = 127.0 / (4.0 * P['sd'][:dim])
        return np.clip(np.round(z * s), -127, 127)
    if kind == 'bin':
        return (z > 0).astype(np.float64)
    raise ValueError(kind)


def sim(a, b, kind):
    if kind == 'bin':
        return (a == b).sum(1).astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.maximum(na * nb, 1e-12)


COMPS = [('raw', 'raw', 0), ('dc', 'dc', 0), ('pca16', 'pca', 16), ('pca32', 'pca', 32), ('pcaj32', 'pcaj', 32), ('pcam32', 'pcam', 32),
         ('bin64', 'bin', 64), ('bin128', 'bin', 128)]


def stats(st, sc, rng):
    """Selectivity numbers of true similarities st against chance similarities sc (higher = more alike)."""
    st = st + rng.uniform(0, 1e-6, len(st)) if np.all(st == np.round(st)) else st
    sc = sc + rng.uniform(0, 1e-6, len(sc)) if np.all(sc == np.round(sc)) else sc
    out = {}
    scs = np.sort(sc)
    for k in KEEP:
        th = np.quantile(sc, 1 - 1 / k)
        out[f'true_kept_at_1/{k}'] = float(np.mean(st > th))
    for s in SURV:
        th = np.quantile(st, 1 - s)
        frac = (len(scs) - np.searchsorted(scs, th, side='right')) / len(scs)
        out[f'bits_at_{int(s * 100)}'] = float(-np.log2(max(frac, 0.5 / len(scs))))
    # AUC (Mann-Whitney)
    allv = np.concatenate([st, sc])
    r = np.argsort(np.argsort(allv))
    out['auc'] = float((r[:len(st)].sum() - len(st) * (len(st) - 1) / 2) / (len(st) * len(sc)))
    out['true_median'] = float(np.median(st))
    out['chance_median'] = float(np.median(sc))
    return out


def evaluate(model, ps, rng):
    z = np.load(f'{D.DESC}/d2/{model}_{ps}.npz')
    modes = list(z['modes'])
    T, C = z['T'], z['C']
    P = fit_compress(z['fit_m'], z['fit_q'], rng)
    rows, sims = [], {}
    C_dim = z['tm'].shape[1]
    for name, kind, dim in COMPS:
        if kind in ('pca', 'pcaj', 'pcam', 'bin') and dim > C_dim:
            continue
        tm = codes(z['tm'], P['mu_m'], P, kind, dim)
        cm = codes(z['cm'], P['mu_m'], P, kind, dim)
        store = {'raw': 2 * C_dim, 'dc': 2 * C_dim, 'pca': dim, 'pcaj': dim, 'pcam': dim, 'bin': dim // 8}[kind]
        for mi, mode in enumerate(modes):
            tq = codes(z['tq'][:, mi], P['mu_q'], P, kind, dim)
            cq = codes(z['cq'][:, mi], P['mu_q'], P, kind, dim)
            st, sc = sim(tq, tm, kind), sim(cq, cm, kind)
            sims[f'{name}/{mode}/true'] = st.astype(np.float32)
            sims[f'{name}/{mode}/chance'] = sc.astype(np.float32)
            for filt in ('all', 'dir'):
                mt = np.ones(len(st), bool) if filt == 'all' else T[:, 4] > 0
                mc = np.ones(len(sc), bool) if filt == 'all' else C[:, 4] > 0
                r = dict(model=model, pset=ps, comp=name, mode=mode, filter=filt, bytes_per_point=store,
                         n_true=int(mt.sum()), n_chance=int(mc.sum()))
                r.update(stats(st[mt], sc[mc], rng))
                rows.append(r)
    np.savez_compressed(f'{D.DESC}/d2/sims_{model}_{ps}.npz', T=T, C=C, **sims)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--psets', nargs='+', default=['h5k', 'h12k'])
    ap.add_argument('--out', default='ds-d2-table')
    a = ap.parse_args()
    rows = []
    for m in a.models:
        for ps in a.psets:
            if os.path.exists(f'{D.DESC}/d2/{m}_{ps}.npz'):
                rows += evaluate(m, ps, np.random.default_rng(0))
    df = pd.DataFrame(rows)
    p = f'{D.RES}/{a.out}.csv'
    if os.path.exists(p):                                    # merge with other models
        old = pd.read_csv(p)
        old = old[~old.model.isin(a.models)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(p, index=False)
    show = df[(df['filter'] == 'dir') & df['mode'].isin(['exact', 'R8', 'R24', 'none'])
              & df.comp.isin(['raw', 'dc', 'pca32', 'bin128'])]
    cols = ['model', 'pset', 'comp', 'mode', 'n_true', 'n_chance', 'true_kept_at_1/4', 'true_kept_at_1/16',
            'bits_at_90', 'bits_at_80', 'bits_at_70', 'auc']
    pd.set_option('display.width', 250)
    print(show[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
