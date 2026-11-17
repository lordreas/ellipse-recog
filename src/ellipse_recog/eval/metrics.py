"""Metrics over a results table (plan section 9). Every metric exists before and after ICP."""
from __future__ import annotations

import numpy as np
import pandas as pd

# name, translation (m), rotation (deg)
LEVELS = [('place', 15.0, 180.0), ('2m5d', 2.0, 5.0), ('0.5m5d', 0.5, 5.0), ('0.25m2d', 0.25, 2.0)]
IN_MAP = ('same', 'opposite')
BLOCK_M = 100.0
# Reference only (2026-11-17, user's request): the common ICP with a fitness gate. The ICP result is used if its
# fitness (share of scan points within 0.5 m of the dense map) is at least this value; otherwise the pose of
# the method stays. Chosen on the Glen Shields validation region alone: the ICP moves 9 of 387 right answers
# of the frozen triples out of (2 m, 5 deg) there, all with a fitness of 0.37-0.47, and the answers it keeps
# have a fitness of 0.60 or more. The columns "after ICP" are not changed by this; see scripts/boreas/icp_gate.py.
FITNESS_GATE = 0.5


def errors(df: pd.DataFrame, icp) -> tuple[np.ndarray, np.ndarray]:
    """Translation and rotation error per row (inf = no answer). ``icp``: False = pose of the method, True =
    after the common ICP, 'gate' = after the ICP where its fitness is at least ``FITNESS_GATE``, else before."""
    if icp == 'gate':
        te0, re0 = errors(df, False)
        if 'te_icp' not in df or 'fitness' not in df:
            return te0, re0
        te1, re1 = errors(df, True)
        use = (pd.to_numeric(df['fitness'], errors='coerce').fillna(0.0).to_numpy() >= FITNESS_GATE) & np.isfinite(te1)
        return np.where(use, te1, te0), np.where(use, re1, re0)
    te = df['te_icp' if icp else 'te'] if (not icp or 'te_icp' in df) else pd.Series(np.nan, index=df.index)
    re = df['re_icp' if icp else 're'] if (not icp or 're_icp' in df) else pd.Series(np.nan, index=df.index)
    te = pd.to_numeric(te, errors='coerce').fillna(np.inf).to_numpy()
    re = pd.to_numeric(re, errors='coerce').fillna(np.inf).to_numpy()
    ok = (df['status'] == 'ok').to_numpy()
    return np.where(ok, te, np.inf), np.where(ok, re, np.inf)


def correct(df: pd.DataFrame, level: str, icp=False) -> np.ndarray:
    _, t, r = next(L for L in LEVELS if L[0] == level)
    te, re = errors(df, icp)
    return (te <= t) & (re <= r)


def recall_table(df: pd.DataFrame, by=('method', 'set')) -> pd.DataFrame:
    """Success rate (top-1, no acceptance threshold) per group, for in-map queries."""
    rows = []
    for key, g in df[df['label'].isin(IN_MAP)].groupby(list(by), sort=False):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)), n=len(g))
        for name, _, _ in LEVELS:
            row[name] = correct(g, name).mean()
            row[name + '_icp'] = correct(g, name, True).mean() if 'te_icp' in g else np.nan
            row[name + '_gate'] = correct(g, name, 'gate').mean() if 'te_icp' in g else np.nan
        te, re = errors(g, False)
        good = correct(g, 'place')
        row['med_te'] = float(np.median(te[good])) if good.any() else np.nan
        row['med_re'] = float(np.median(re[good])) if good.any() else np.nan
        row['answered'] = float((g['status'] == 'ok').mean())
        rows.append(row)
    return pd.DataFrame(rows)


def block_bootstrap(df: pd.DataFrame, level: str, icp: bool = False, reps: int = 1000, seed: int = 0):
    """95% interval of the success rate, resampling 100 m route blocks of the query drives."""
    g = df[df['label'].isin(IN_MAP)]
    if g.empty:
        return np.nan, np.nan
    c = correct(g, level, icp).astype(float)
    blocks = (g['sequence'].astype(str) + ':' + (g['s'] // BLOCK_M).astype(int).astype(str)).to_numpy()
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, c, len(uniq))
    cnts = np.bincount(inv, None, len(uniq))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), (reps, len(uniq)))
    rates = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def pr_curve(df: pd.DataFrame, level: str, icp: bool = False, score: str = 'score'):
    """Precision and recall over the score threshold.

    Accepted = has an estimate with score >= threshold. True positive: accepted,
    in-map and correct at ``level``. False positive: accepted and (wrong or absent).
    Recall is over all in-map queries.
    """
    s = pd.to_numeric(df[score], errors='coerce').to_numpy(dtype=float)
    answered = (df['status'] == 'ok').to_numpy() & np.isfinite(s)
    inmap = df['label'].isin(IN_MAP).to_numpy()
    good = correct(df, level, icp) & inmap
    order = np.argsort(-np.where(answered, s, -np.inf), kind='stable')
    order = order[answered[order]]
    tp = np.cumsum(good[order])
    fp = np.cumsum(~good[order])
    n_pos = max(int(inmap.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    return s[order], precision, recall


def average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    if len(recall) == 0:
        return 0.0
    r = np.r_[0, recall]
    p = np.maximum.accumulate(np.r_[precision, 0][::-1])[::-1][:-1] if len(precision) else precision
    return float(np.sum(np.diff(r) * p))


def operating_point(val: pd.DataFrame, test: pd.DataFrame, level: str, icp: bool = False,
                    min_precision: float = 0.95, score: str = 'score') -> dict:
    """Lowest threshold whose validation precision is at least ``min_precision``; applied to test."""
    th, p, _ = pr_curve(val, level, icp, score)
    ok = np.flatnonzero(p >= min_precision)
    tau = float(th[ok[-1]]) if len(ok) else np.inf
    s = pd.to_numeric(test[score], errors='coerce').to_numpy(dtype=float)
    acc = (test['status'] == 'ok').to_numpy() & (s >= tau)
    inmap = test['label'].isin(IN_MAP).to_numpy()
    good = correct(test, level, icp) & inmap
    tp, fp = int((acc & good).sum()), int((acc & ~good).sum())
    return {'threshold': tau, 'precision': tp / max(tp + fp, 1) if tp + fp else np.nan,
            'recall': tp / max(int(inmap.sum()), 1), 'accepted': int(acc.sum())}


def timing_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith('t_')] + ['total_s'] + (['refine_s'] if 'refine_s' in df else [])
    rows = []
    for m, g in df.groupby('method', sort=False):
        row = {'method': m}
        for c in cols:
            v = pd.to_numeric(g[c], errors='coerce').dropna()
            if len(v):
                row[c + '_med'] = float(v.median())
                row[c + '_p95'] = float(v.quantile(.95))
        rows.append(row)
    return pd.DataFrame(rows)
