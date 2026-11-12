"""Tuple-rule coverage on the validation queries, and map indexes for denser rules (steps V0, V2).

Hypothesis under test: tuple hashing needs coverage; the query must re-find map tuples. A query
tuple can only produce a correct candidate if (1) all four of its objects have a map counterpart at
the true pose and (2) the four counterparts form a tuple of the map index. This script counts, per
validation query and per tuple rule:

- ``common``: query objects with a map object within 0.8 m at the true pose (one-to-one, closest);
- ``tuples``: query tuples of the rule (all, and the ``cap`` largest by span as the method uses);
- ``matched``: query tuples whose four objects all have a counterpart;
- ``true``: matched tuples whose counterpart 4-set is a tuple of the map index (true tuple matches).

Rules, the same on both sides unless written ``query/map`` (e.g. ``take9/take5``): ``take k`` = each object with every 3 of its k nearest neighbours
(``wide_pool``; k = 5 is the present rule, per map keyframe as in ``keyframe_index``), and
``radius R`` = every 4-subset whose largest pairwise distance lies in [min_span, R]; on the map side
a radius-rule tuple exists if one keyframe observed all four objects (counted, not enumerated).

Ground truth is used here (diagnosis, validation split only).

Usage:
  env -u PYTHONPATH uv run python scripts/bench/tuple_rules.py diagnose --rules take5 take7 take9 take12 radius8 radius12
  env -u PYTHONPATH uv run python scripts/bench/tuple_rules.py build --take 7 9      # map indexes for the method
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from ellipse_recog.api import make_method
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, prepare_map
from ellipse_recog.landmarks.base import Landmarks
from ellipse_recog.landmarks.map import LandmarkMap
from ellipse_recog.methods.ours import wide_pool
from ellipse_recog.tuplehash.descriptors import pairs

REPO = Path(__file__).resolve().parents[2]
OUT = work_root() / 'bench' / 'vote'
RULE_DIR = OUT / 'rules'
SETS = ['A', 'B', 'B2', 'C', 'D', 'E']
M1, M2, M3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)


def key4(t: np.ndarray) -> np.ndarray:
    """64-bit hash of sorted 4-sets of ids (rows); collisions are negligible at these sizes."""
    s = np.sort(t, axis=1).astype(np.uint64)
    with np.errstate(over='ignore'):
        return ((s[:, 0] * M1 + s[:, 1]) * M2 + s[:, 2]) * M3 + s[:, 3]


def radius_pool(x: np.ndarray, cfg, R: float) -> np.ndarray:
    """All 4-subsets with largest pairwise distance in [min_span, R] (sorted rows)."""
    n = len(x)
    if n < 4:
        return np.empty((0, 4), int)
    tree = cKDTree(x)
    nb = tree.query_ball_point(x, R)
    out = []
    for i in range(n):
        j = np.asarray([v for v in nb[i] if v > i], int)
        if len(j) < 3:
            continue
        c = np.asarray(list(combinations(j, 3)))
        t = np.concatenate([np.full((len(c), 1), i), c], 1)
        out.append(t)
    if not out:
        return np.empty((0, 4), int)
    t = np.concatenate(out)
    pts = x[t]
    ij = pairs(4)
    span = np.linalg.norm(pts[:, ij[:, 0]] - pts[:, ij[:, 1]], axis=-1).max(1)
    return t[(span >= cfg.min_span) & (span <= R)]


def rule_pool(x, cfg, desc, rule: str) -> np.ndarray:
    if rule.startswith('take'):
        return wide_pool(x, desc, cfg, int(rule[4:]))
    return radius_pool(x, cfg, float(rule[6:]))


def keyframe_sets(lm: LandmarkMap):
    kfs = np.unique(lm.obs_kf)
    out = []
    for k in kfs:
        ids = np.unique(lm.obs_owner[(lm.obs_kf == k) & (lm.obs_owner >= 0)])
        if len(ids) >= 4:
            out.append(ids)
    return out


def map_keys(lm: LandmarkMap, cfg, desc, rule: str) -> np.ndarray:
    """Sorted keys of the map tuples of a take rule (per keyframe, as ``keyframe_index``); cached."""
    RULE_DIR.mkdir(parents=True, exist_ok=True)
    path = RULE_DIR / f'{rule}_keys.npy'
    if path.exists():
        return np.load(path)
    t0 = time.perf_counter()
    keys = []
    for ids in keyframe_sets(lm):
        local = rule_pool(lm.xyz[ids], cfg, desc, rule)
        if len(local):
            keys.append(np.unique(key4(ids[local])))
    k = np.unique(np.concatenate(keys))
    np.save(path, k)
    print(f'{rule}: {len(k)} map tuples, {time.perf_counter() - t0:.0f} s', flush=True)
    return k


def radius_map_count(lm: LandmarkMap, cfg, R: float, sample: int = 100) -> float:
    """Map index size of a radius rule, extrapolated from a sample of keyframes (duplicates between
    keyframes are removed only within the sample, so this is an upper estimate)."""
    sets = keyframe_sets(lm)
    pick = np.linspace(0, len(sets) - 1, min(sample, len(sets))).astype(int)
    keys = [np.unique(key4(sets[i][radius_pool(lm.xyz[sets[i]], cfg, R)])) for i in pick]
    raw = sum(len(k) for k in keys)
    uniq = len(np.unique(np.concatenate(keys)))
    return raw / len(pick) * len(sets), uniq / len(pick) * len(sets)


def counterparts(x, gt, tree, radius=0.8):
    """Map id of every query object at the true pose (closest query per map object), -1 if none."""
    p = x @ gt[:3, :3].T + gt[:3, 3]
    d, nn = tree.query(p)
    ok = np.flatnonzero(d <= radius)
    ok = ok[np.argsort(d[ok], kind='stable')]
    _, first = np.unique(nn[ok], return_index=True)
    m = np.full(len(x), -1)
    m[ok[first]] = nn[ok[first]]
    return m


def load_queries(sets, split='validation'):
    from ellipse_recog.eval.runner import load_results
    runs = [f'imp17-ours_refit_p06_polish-{s}' for s in ('ab', 'c', 'de')]
    ref = pd.concat([load_results(work_root() / 'runs' / r) for r in runs]).drop_duplicates(['method', 'uid'], keep='last')
    return ref[(ref.method == 'ours_refit_p06_polish') & ref.set.isin(sets) & (ref.split == split)].reset_index(drop=True)


def load_ours(extra=None):
    cfg = RunConfig.load(REPO / 'configs/boreas/vote.toml')
    params = dict(cfg.methods['ours_vote'])
    params.pop('method', None)
    params.update(extra or {})
    return cfg, make_method('ours_vote', params)


def cmd_diagnose(a):
    cfg_run, m = load_ours()
    wd = map_workdir(m, cfg_run.map_split, work_root())
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    cfg, desc = m.cfg, m.desc
    tree = cKDTree(lm.xyz)
    # map side: index keys of take rules; keyframe incidence matrix for radius rules
    split = lambda r: tuple(r.split('/')) if '/' in r else (r, r)      # 'query/map', or one rule for both
    keys = {split(r)[1]: map_keys(lm, cfg, desc, split(r)[1]) for r in a.rules if split(r)[1].startswith('take')}
    inc = None
    if any(r.startswith('radius') for r in a.rules):
        rows, cols = lm.obs_owner[lm.obs_owner >= 0], lm.obs_kf[lm.obs_owner >= 0]
        inc = sparse.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(lm), int(lm.obs_kf.max()) + 1))
        inc.data[:] = 1
    sizes = {r: float(len(keys[split(r)[1]])) for r in a.rules if split(r)[1] in keys}
    for r in a.rules:
        if r.startswith('radius') and '/' not in r:
            raw, uniq = radius_map_count(lm, cfg, float(r[6:]))
            sizes[r] = uniq
            print(f'{r}: map index estimate {uniq / 1e6:.1f} M tuples (sample of keyframes)', flush=True)
    ref = load_queries(SETS[:5])
    rng = np.random.default_rng(a.seed)
    rows = []
    for k, r in enumerate(ref.itertuples()):
        path = m.extract.path(r.uid)
        if not path.exists():
            continue
        x = Landmarks.load(path).xyz.astype(np.float64)
        if a.keep < 1:
            x = x[np.sort(rng.choice(len(x), int(round(a.keep * len(x))), replace=False))]
        gt = np.asarray(r.gt).reshape(4, 4)
        cp = counterparts(x, gt, tree)
        row = dict(uid=r.uid, set=r.set, objects=len(x), common=int((cp >= 0).sum()))
        for rule in a.rules:
            qrule, mrule = split(rule)
            pool = rule_pool(x, cfg, desc, qrule)
            if len(pool):
                pts = x[pool]
                ij = pairs(4)
                span = np.linalg.norm(pts[:, ij[:, 0]] - pts[:, ij[:, 1]], axis=-1).max(1)
                order = np.argsort(-span, kind='stable')
                pool = pool[order]
            mt = cp[pool] if len(pool) else np.empty((0, 4), int)
            matched = (mt >= 0).all(1) if len(pool) else np.zeros(0, bool)
            if mrule.startswith('take'):
                exists = np.zeros(len(pool), bool)
                if matched.any():
                    kk = key4(mt[matched])
                    pos = np.searchsorted(keys[mrule], kk).clip(max=len(keys[mrule]) - 1)
                    exists[matched] = keys[mrule][pos] == kk
            else:
                exists = np.zeros(len(pool), bool)
                R = float(mrule[6:])
                if matched.any():
                    t4 = mt[matched]
                    pts = lm.xyz[t4]
                    ij = pairs(4)
                    span = np.linalg.norm(pts[:, ij[:, 0]] - pts[:, ij[:, 1]], axis=-1).max(1)
                    co = inc[t4[:, 0]].multiply(inc[t4[:, 1]]).multiply(inc[t4[:, 2]]).multiply(inc[t4[:, 3]]).getnnz(axis=1) > 0
                    exists[matched] = co & (span >= cfg.min_span) & (span <= R)
            cap = a.cap
            row.update({f'{rule}_tuples': len(pool), f'{rule}_matched': int(matched.sum()), f'{rule}_true': int(exists.sum()),
                        f'{rule}_true_cap': int(exists[:cap].sum()), f'{rule}_tuples_cap': min(len(pool), cap)})
        rows.append(row)
        if k % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(ref)}', flush=True)
    df = pd.DataFrame(rows)
    tag = (f'_keep{a.keep}' if a.keep < 1 else '') + (f'_{a.tag}' if a.tag else '')
    df.to_csv(OUT / f'tuple_rules{tag}.csv', index=False)
    (OUT / f'tuple_rules{tag}.meta.json').write_text(json.dumps(dict(rules=a.rules, sizes=sizes, cap=a.cap, keep=a.keep), indent=1))
    report(df, a.rules, sizes, a.found)


def report(df, rules, sizes, found_run=None):
    """Medians per group of queries: found / lost by the vote-first decision, lost in D."""
    if found_run:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from vote_first import decide_all, VOTE_DEFAULTS
        v = pd.read_json(OUT / f'{found_run}.jsonl', lines=True)
        meta = json.loads((OUT / f'{found_run}.meta.json').read_text())
        params = {**VOTE_DEFAULTS, **{k: x for k, x in meta['vote'].items() if k in VOTE_DEFAULTS}}
        v = decide_all(v, params)
        found = set(v.uid[v.ans & (v.ans_te <= 15)])
        df['group'] = np.where(df.uid.isin(found), 'found', np.where(df.set == 'D', 'lost, D', 'lost, A-C'))
    else:
        df['group'] = 'all'
    print('\nmedian per query (validation, in-map sets A B B2 C D); true = true tuple matches (all four objects '
          'matched at the true pose and the 4-set is a map tuple); cap = the largest-span tuples kept by the method')
    for g, q in df.groupby('group'):
        print(f'\n{g} (n = {len(q)}): objects {q.objects.median():.0f}, with a map counterpart {q.common.median():.0f} '
              f'({100 * (q.common / q.objects).median():.0f}%)')
        print('| rule | map tuples (M) | query tuples | matched (4 of 4) | true | true within cap | queries with 0 true within cap |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for r in rules:
            print(f'| {r} | {sizes.get(r, np.nan) / 1e6:.1f} | {q[f"{r}_tuples"].median():.0f} | {q[f"{r}_matched"].median():.0f} | '
                  f'{q[f"{r}_true"].median():.0f} | {q[f"{r}_true_cap"].median():.0f} | {int((q[f"{r}_true_cap"] == 0).sum())} |')


def cmd_report(a):
    tag = (f'_keep{a.keep}' if a.keep < 1 else '') + (f'_{a.tag}' if a.tag else '')
    df = pd.read_csv(OUT / f'tuple_rules{tag}.csv')
    meta = json.loads((OUT / f'tuple_rules{tag}.meta.json').read_text())
    report(df, meta['rules'], meta['sizes'], a.found)


def cmd_build(a):
    """Map index of ``ours`` with the rule take k (per keyframe), through the runner's map cache. Built
    with the processor method ``ours`` (same map key and folder as ``ours_vote``), so no GPU is needed."""
    for take in a.take:
        cfg, _ = load_ours()
        params = dict(cfg.methods['ours_vote'])
        params.pop('method', None)
        params.pop('vote', None)
        params.update(tuple_take=take, record_bytes_per_point=a.record_bytes)
        m = make_method('ours', params)
        wd = map_workdir(m, cfg.map_split, work_root())
        print(f'take {take}: {wd}', flush=True)
        t0 = time.perf_counter()
        info = prepare_map(m, cfg, SequenceCache(cfg.roots()[0]), print)
        print(f'take {take}: {len(m.index.tuples)} tuples, {info["map_bytes"] / 2 ** 20:.0f} MB, {time.perf_counter() - t0:.0f} s',
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('diagnose')
    d.add_argument('--rules', nargs='+', default=['take5', 'take7', 'take9', 'take12', 'radius8', 'radius12'])
    d.add_argument('--cap', type=int, default=1024)
    d.add_argument('--keep', type=float, default=1.0)
    d.add_argument('--seed', type=int, default=0)
    d.add_argument('--found', default='', help='vote_first run whose answers split the queries into found / lost')
    d.add_argument('--tag', default='')
    r = sub.add_parser('report')
    r.add_argument('--keep', type=float, default=1.0)
    r.add_argument('--found', default='')
    r.add_argument('--tag', default='')
    b = sub.add_parser('build')
    b.add_argument('--take', type=int, nargs='+', required=True)
    b.add_argument('--record-bytes', type=int, default=200000)
    a = ap.parse_args()
    {'diagnose': cmd_diagnose, 'report': cmd_report, 'build': cmd_build}[a.cmd](a)


if __name__ == '__main__':
    main()
