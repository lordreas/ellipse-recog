"""Camera landmark study, Task B (steps C2, C3): selecting the landmarks of an image that are found again.

Validation split, ground truth (diagnosis). Landmarks and measurement as in ``redetect.py``. The query
images are split into two halves by place (alternating 100 m blocks of the map route); every selector
is fitted on one half and applied to the other, both ways round (two folds). B2 (dirty lens) is left
out everywhere.

1. ``words``: 256 k-means words of the map-side DINOv2 landmark features; a word's rate = mean
   (found - chance) of its landmarks in the fitting half. Ranked on the opposite-direction queries only
   (B, D), on the same-direction queries only (A, C), or on all; reported per session.
2. ``mlp``: a small network (two hidden layers of 64) predicts "found again" from the DINOv2 feature, the
   landmark's height and range (from the query's own depth source), its semantic class (one-hot) and
   its detector score. Label: a map landmark of the M1 map (LiDAR depth) within 0.8 m of the landmark's
   LiDAR-depth position. Compared with words (ranked with the same label), random and nearest selection,
   at 40, 80, 150 landmarks per image; inputs dropped one group at a time.

Usage: ``env -u PYTHONPATH CUDA_VISIBLE_DEVICES= uv run python scripts/study/selection.py {words|mlp|all}``.
Tables: ``camlm/results/select_words.csv``, ``camlm/results/select_mlp.csv``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camlm  # noqa: E402
import redetect as R  # noqa: E402
from camera_landmarks import ESTIMATORS, SOURCES  # noqa: E402

OUT = camlm.ROOT / 'results'
TYPES = [('corners_static', 'median'), ('sam_static', 'median')]
CONFIGS = [('M1', 'lidar', 'lidar'), ('M1', 'lidar', 'mono'), ('M1', 'mono', 'mono')]
NS = (40, 80, 150)
OPP, SAME = ('B', 'D'), ('A', 'C')


def blocks(D):
    mp = D.df[D.role == 'map']
    _, nearest = cKDTree(mp[['x', 'y']].values).query(D.df[['x', 'y']].values)
    return (np.floor(mp['s'].values[nearest] / 100.0).astype(int) % 2).astype(bool)


def measured(D, v, est, side, msrc, qsrc):
    t, fsel = R.VARIANTS[v]
    sel = fsel(D.lm(t))
    tree, _, _ = R.map_tree(D, t, sel, side, msrc, est)
    L = R.measure(D, t, sel, qsrc, est, tree)
    L = L[L['set'] != 'B2'].copy()
    L['excess'] = L['hit_0.8'].astype(float) - L['ch_0.8']
    return L


def pick(test, N, how, score=None):
    if how == 'random':
        return test.sample(frac=1.0, random_state=0).groupby('frame').head(N)
    if how == 'nearest':
        return test.sort_values('depth').groupby('frame').head(N)
    return test.assign(_s=score).sort_values('_s', ascending=False).groupby('frame').head(N)


def summary(pick_, key):
    rows = []
    groups = {'opposite (B, D)': pick_['set'].isin(OPP), 'same (A, C)': pick_['set'].isin(SAME)}
    for g in sorted(pick_['group'].unique()):
        groups[g] = pick_['group'] == g
    for gname, m in groups.items():
        g = pick_[m]
        if not len(g):
            continue
        per = g.groupby('frame').agg(n=('hit_0.8', 'size'), f=('hit_0.8', 'sum'), c=('ch_0.8', 'sum'))
        rows.append(dict(**key, group=gname, images=len(per), n_med=float(per['n'].median()),
                         share_0_8=float(per['f'].sum() / per['n'].sum()), share_med_0_8=float((per['f'] / per['n']).median()),
                         chance_0_8=float(per['c'].sum() / per['n'].sum()), refound_med=float((per['f'] - per['c']).median())))
    return rows


def word_ids(D, v):
    """256 k-means words of the map-side DINOv2 features of a variant; word id per landmark row (-1: no feature)."""
    path = camlm.ROOT / 'lm' / f'{v}_words.npy'
    if path.exists():
        return np.load(path)
    t, fsel = R.VARIANTS[v]
    z = D.lm(t)
    F = R.landmark_dino(D, t).astype(np.float32)
    ok = np.isfinite(F).all(1)
    X = F[fsel(z) & ok & (D.role[z['frame']] == 'map')]
    if len(X) > 150000:
        X = X[np.random.default_rng(0).choice(len(X), 150000, replace=False)]
    C = R.kmeans(X, 256)
    word = np.full(len(F), -1)
    word[ok] = R.assign(F[ok], C)
    np.save(path, word)
    return word


def word_scores(L, word, half, value, sets=None):
    """Two-fold word rate: mean of ``value`` per word in the other half (shrunk to the mean), as a score."""
    out = np.zeros(len(L))
    w = word[L['row'].values]
    for fold in (False, True):
        tr = (half != fold) & np.isfinite(value)
        if sets is not None:
            tr &= L['set'].isin(sets).values
        prior = np.nanmean(value[tr])
        g = pd.DataFrame({'w': w[tr], 'x': value[tr]}).groupby('w')['x'].agg(['mean', 'size'])
        rate = (g['mean'] * g['size'] + prior * 5) / (g['size'] + 5)
        te = half == fold
        out[te] = pd.Series(w[te]).map(rate).fillna(prior).values
    return out


# ---- 1. words ranked by direction -------------------------------------------------------------------
def words(D):
    rows = []
    blk = blocks(D)
    for v, est in TYPES:
        word = word_ids(D, v)
        for side, msrc, qsrc in CONFIGS:
            L = measured(D, v, est, side, msrc, qsrc)
            half = blk[L['frame'].values]
            for rank_on, sets in (('opposite', OPP), ('same', SAME), ('all', OPP + SAME)):
                sc = word_scores(L, word, half, L['excess'].values, sets)
                for N in NS:
                    key = dict(variant=v, map=side, map_src=msrc, query_src=qsrc, ranked_on=rank_on, N=N, selection='words')
                    rows += summary(pick(L, N, 'words', sc), key)
            test = L
            for N in NS:
                for how in ('random', 'nearest'):
                    key = dict(variant=v, map=side, map_src=msrc, query_src=qsrc, ranked_on='-', N=N, selection=how)
                    rows += summary(pick(test, N, how), key)
            print(f'words {v} {side} {msrc}/{qsrc}', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'select_words.csv', index=False, float_format='%.3f')
    return r


# ---- 2. small network -------------------------------------------------------------------------------
GROUPS = ('dino', 'height', 'range', 'class', 'score')


def features(D, t, rows, qsrc, F):
    """Inputs per landmark row, by group. Height and range come from the query's own depth source."""
    z = D.lm(t)
    si = SOURCES.index(qsrc)
    p = z['pos'][rows, si, ESTIMATORS.index('median')].astype(np.float64)
    rng_ = np.linalg.norm(p[:, :2], axis=1)
    cls = np.zeros((len(rows), 66), np.float32)
    cls[np.arange(len(rows)), np.clip(z['cls'][rows], 0, 65)] = 1
    sc = z['score'][rows].astype(np.float64)
    if t == 'sam':
        sc = np.c_[sc, np.log1p(z['area'][rows])]
    return {'dino': F[rows], 'height': p[:, 2:3] / 5.0, 'range': np.c_[rng_ / 30.0, np.log(np.maximum(rng_, 1.0))],
            'class': cls, 'score': np.atleast_2d(sc.T).T}


def train_mlp(X, y, epochs=8, seed=0):
    import torch
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(Xt), 1024):
            b = perm[s:s + 1024]
            opt.zero_grad()
            lossf(net(Xt[b])[:, 0], yt[b]).backward()
            opt.step()
    return net


def predict(net, X):
    import torch
    with torch.no_grad():
        return torch.sigmoid(net(torch.as_tensor(X, dtype=torch.float32))[:, 0]).numpy()


def mlp(D, epochs=5, max_train=100000):
    import torch
    torch.set_num_threads(2)
    rows, ab_rows = [], []
    blk = blocks(D)
    variants = {'all inputs': GROUPS}
    variants.update({f'without {g}': tuple(x for x in GROUPS if x != g) for g in GROUPS})
    for v, est in TYPES:
        t, fsel = R.VARIANTS[v]
        F = R.landmark_dino(D, t).astype(np.float32)
        word = word_ids(D, v)
        # label: the landmark's LiDAR-depth position has an M1 map landmark (LiDAR depth) within 0.8 m
        lab = measured(D, v, est, 'M1', 'lidar', 'lidar').set_index('row')
        for qsrc in ('lidar', 'mono'):
            base = measured(D, v, est, 'M1', 'lidar', qsrc)
            base = base[np.isfinite(F[base['row'].values]).all(1)]
            rws = base['row'].values
            half = blk[base['frame'].values]
            feats = features(D, t, rws, qsrc, F)
            y = lab['hit_0.8'].astype(float).reindex(rws).values           # NaN: no LiDAR depth, no label
            exc = (lab['hit_0.8'].astype(float) - lab['ch_0.8']).reindex(rws).values
            scores = {f'mlp: {k}': np.zeros(len(base)) for k in variants}
            t0 = time.time()
            for fold in (False, True):
                tr = (half != fold) & np.isfinite(y)
                te = half == fold
                trn = np.flatnonzero(tr)
                if len(trn) > max_train:
                    trn = np.random.default_rng(0).choice(trn, max_train, replace=False)
                for name, groups in variants.items():
                    X = np.concatenate([feats[g] for g in groups], 1).astype(np.float32)
                    mu, sd = X[trn].mean(0), X[trn].std(0) + 1e-6
                    Xn = (X - mu) / sd
                    net = train_mlp(Xn[trn], y[trn].astype(np.float32), epochs)
                    scores[f'mlp: {name}'][te] = predict(net, Xn[te])
            scores['words (same label)'] = word_scores(base, word, half, exc)
            score_of = {k: pd.Series(v_, index=rws) for k, v_ in scores.items()}
            print(f'mlp {v} {qsrc}: trained in {time.time() - t0:.0f} s', flush=True)
            for side, msrc, q in CONFIGS:
                if q != qsrc:
                    continue
                L = measured(D, v, est, side, msrc, q)
                L = L[L['row'].isin(rws)]
                for N in NS:
                    for k, sr in score_of.items():
                        key = dict(variant=v, map=side, map_src=msrc, query_src=q, N=N, selection=k)
                        r = summary(pick(L, N, 'score', sr.reindex(L['row'].values).values), key)
                        (ab_rows if k.startswith('mlp: without') else rows).extend(r)
                    for how in ('random', 'nearest'):
                        rows += summary(pick(L, N, how), dict(variant=v, map=side, map_src=msrc, query_src=q, N=N, selection=how))
    r = pd.DataFrame(rows + ab_rows)
    r.to_csv(OUT / 'select_mlp.csv', index=False, float_format='%.3f')
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['words', 'mlp', 'all'])
    a = ap.parse_args(argv)
    D = R.Data()
    if a.cmd in ('words', 'all'):
        words(D)
    if a.cmd in ('mlp', 'all'):
        mlp(D)


if __name__ == '__main__':
    main()
