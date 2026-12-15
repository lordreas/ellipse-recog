"""Third count form: queries selected by their scan overlap with the map (docs/eval_overlap.md). Evaluation only: the
overlap uses the ground-truth poses and is the same for every method; no method is run again.

Overlap of a query = the largest value, over the map scans whose true position is within 100 m of the query, of the
share of the query's occupied cells that are also occupied in that map scan (or in one of its 6 face neighbours),
both scans moved into the world with the ground-truth poses. Cells of 0.5 m in the world frame; points up to 60 m from
the sensor; ground removed: in every 2 m column (world) the points below the lowest point + 0.3 m. Map scans: the map
entries of the benchmark taken one per 2 m of travel; for loop closure the map at query time (the earlier frames of
the benchmark rule). The share is computed on 2,000 occupied cells of the query drawn at random (fixed seed per
query). Variants: 'a' (main: 0.5 m, ground removed), 'g' (ground kept), 'c' (cells of 1.0 m).

  overlap.py compute --set kgl_klc --seq 00          one job (KITTI: global localisation and loop closure together)
  overlap.py compute --set mlc --seq KAIST01 | mxs --seq DCC02 | nclt
  overlap.py add --name sejong --data mulran --kind lc|xs --seqs S1,S2 [--map M]   a new set: compute and register
  overlap.py table                                    tables of all sets (docs/eval_overlap.md), figure
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')       # the pose file of the stored KITTI runs (and of data.Kitti)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402

OUT = Dm.OUT.parent / 'eval_overlap'
VARIANTS = {'a': (0.5, True), 'g': (0.5, False), 'c': (1.0, True)}
RANGE, GROUND_COL, GROUND_UP, NEAR, STEP, NSAMP = 60.0, 2.0, 0.3, 100.0, 2.0, 2000
B = 21
OFF = 1 << (B - 1)
NB = np.array([0, 1, -1, 1 << B, -(1 << B), 1 << (2 * B), -(1 << (2 * B))], np.int64)
THRESH = (0.1, 0.2, 0.3, 0.5)
PLAIN = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
SETS_FILE = OUT / 'sets.json'
BASE = {'kgl': ('kitti', 'kgl', ('00', '02', '05', '06', '08'), None),
        'klc': ('kitti', 'lc', ('00', '02', '05', '06', '08'), None),
        'mlc': ('mulran', 'lc', ('KAIST01', 'KAIST02', 'KAIST03', 'DCC03', 'Riverside02'), None),
        'mxs': ('mulran', 'xs', ('DCC02', 'Riverside02'), {'DCC02': 'DCC01', 'Riverside02': 'Riverside01'}),
        'nclt': ('nclt', 'xs', ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23'),
                 {s: '2012-01-15' for s in ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16',
                                             '2013-02-23')})}


def sets():
    s = {k: dict(data=v[0], kind=v[1], seqs=list(v[2]), maps=v[3]) for k, v in BASE.items()}
    if SETS_FILE.exists():
        s.update(json.loads(SETS_FILE.read_text()))
    return s


# ---- cells ---------------------------------------------------------------------------------------------------------
def cells(p_sensor, T):
    """Occupied-cell keys of one scan per variant (world frame)."""
    p = np.asarray(p_sensor, np.float64)[:, :3]
    p = p[np.linalg.norm(p, axis=1) <= RANGE]
    w = p @ T[:3, :3].T + T[:3, 3]
    col = np.floor(w[:, :2] / GROUND_COL).astype(np.int64)
    cid = (col[:, 0] << 32) ^ (col[:, 1] & 0xffffffff)
    u, inv = np.unique(cid, return_inverse=True)
    zmin = np.full(len(u), np.inf)
    np.minimum.at(zmin, inv, w[:, 2])
    keep = w[:, 2] > zmin[inv] + GROUND_UP
    out = {}
    for v, (c, ground_removed) in VARIANTS.items():
        q = w[keep] if ground_removed else w
        ijk = np.floor(q / c).astype(np.int64) + OFF
        out[v] = np.unique((ijk[:, 0] << (2 * B)) | (ijk[:, 1] << B) | ijk[:, 2])
    return out


def share(qs, m):
    """Share of the sampled query cells that are occupied in m (sorted keys) or in a face neighbour."""
    if not len(qs) or not len(m):
        return 0.0
    k = (qs[None, :] + NB[:, None]).ravel()
    j = np.searchsorted(m, k)
    j[j == len(m)] = 0
    hit = (m[j] == k).reshape(len(NB), -1).any(axis=0)
    return float(hit.mean())


def every_2m(P, frames):
    return np.asarray(Dm.keyframes(P, np.asarray(frames, int), STEP), int)


def query_frames(name, spec):
    """Own query frames of every stored method of a set (union), per sequence."""
    rows = method_rows(name, spec)
    out = {}
    for m, d in rows.items():
        d = d[d['own']]
        for s, f in zip(d['seq'].astype(str), d['frame'].astype(int)):
            out.setdefault(s, set()).add(int(f))
    return {s: np.array(sorted(v), int) for s, v in out.items()}


def cmd_compute(a, spec=None, name=None):
    name = name or a.set
    spec = spec or sets()[name if name != 'kgl_klc' else 'klc']
    data, kind = spec['data'], spec['kind']
    D = Dm.dataset(data)
    names = ['kgl', 'klc'] if name == 'kgl_klc' else [name]
    seqs = [a.seq] if a.seq else spec['seqs']
    OUT.mkdir(parents=True, exist_ok=True)
    qf = {}
    for n in names:
        for s, f in query_frames(n, sets()[n]).items():
            if s in seqs:
                qf.setdefault((n, s), f)
    cache = {}

    def keys(seq, i, keep):
        k = (seq, int(i))
        if k in cache:
            return cache[k]
        c = cells(D.scan(seq, int(i)), D.poses(seq)[int(i)])
        if keep:                                     # map scans stay in memory; query scans do not
            cache[k] = c
        return c
    for (n, s), frames in qf.items():
        f = OUT / f'{n}_{s}.parquet'
        if f.exists():
            continue
        t0 = time.perf_counter()
        sk = sets()[n]
        kind_n = sk['kind']
        P = D.poses(s)
        if kind_n == 'kgl':
            import kitti as K
            mseq, ment = s, np.arange(K.split(s))
        elif kind_n == 'lc':
            mseq = s
            ment = np.arange(D.n(s)) if data == 'kitti' else D.sampled(s)
        else:
            mseq = sk['maps'][s]
            ment = D.sampled(mseq) if data != 'kitti' else np.arange(D.n(mseq))
        PM = D.poses(mseq)
        m2 = every_2m(PM, ment)
        pos_all, pos2 = PM[ment, :3, 3], PM[m2, :3, 3]
        if kind_n == 'lc':
            if data == 'kitti':
                lim_all = lambda i: np.searchsorted(ment, i - 100)            # noqa: E731  frames before i - 100
            else:
                t = D.times(s)
                lim_all = lambda i: np.searchsorted(t[ment], t[i] - 90.0, 'left')   # noqa: E731  older than 90 s
        rows = []
        for i in frames:
            p = P[i, :3, 3]
            if kind_n == 'lc':
                n_all = lim_all(i)
                ok_all = np.arange(len(ment)) < n_all
                ok2 = m2 < (ment[n_all - 1] + 1 if n_all > 0 else -1)
            else:
                ok_all = np.ones(len(ment), bool)
                ok2 = np.ones(len(m2), bool)
            d_all = np.linalg.norm(pos_all[ok_all] - p, axis=1)
            dmin = float(d_all.min()) if len(d_all) else np.inf
            d2 = np.linalg.norm(pos2 - p, axis=1)
            cand = m2[ok2 & (d2 <= NEAR)]
            rec = dict(seq=s, frame=int(i), dmin=dmin, ncand=int(len(cand)))
            if len(cand):
                q = keys(s, i, False)
                rng = np.random.default_rng(int(i))
                qs = {v: (q[v] if len(q[v]) <= NSAMP else rng.choice(q[v], NSAMP, replace=False)) for v in VARIANTS}
                best = {v: 0.0 for v in VARIANTS}
                for j in cand:
                    mk = keys(mseq, j, True)
                    for v in VARIANTS:
                        best[v] = max(best[v], share(qs[v], mk[v]))
                rec.update({f'ov_{v}': best[v] for v in VARIANTS})
                rec['ncell_a'] = int(len(q['a']))
            else:
                rec.update({f'ov_{v}': 0.0 for v in VARIANTS})
            rows.append(rec)
        pd.DataFrame(rows).to_parquet(f)
        print(f'{n} {s}: {len(rows)} queries, {time.perf_counter() - t0:.0f} s', flush=True)


# ---- stored rows of every method ---------------------------------------------------------------------------------
METHODS = ('ours_uf', 'ours_ufa', 'bevplace', 'egonn', 'sc', 'std', 'btc', 'imlpr', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap')


def generic_rows(spec, m):
    """Rows of a set added with `add` (MulRan-like layout of lc.py / xs.py runs), as u_test_eval.frames does for the
    fixed sets: own rows and the control rows of xs.py --control; baselines at the thresholds of their data set;
    ours with the map rule (statistics of the final design must exist for its maps)."""
    import lc as L
    import lc_eval as LE
    import xs as X
    import xs_eval as XE
    import map_null as M
    D = Dm.dataset(spec['data'])
    parts = []
    for s in spec['seqs']:
        if spec['kind'] == 'lc':
            d = LE.load(L.out_root(spec['data']), m, s, 'lc', 'main')
            d = None if d is None else LE.score_rows(D, d)
        else:
            d = XE.load(X.out_root(spec['data']), m, s, 'own')
            if d is not None:
                d = XE.score_rows(D, d)
                d['pos'], d['R'] = d['pos5'], 5.0
        if d is not None:
            parts.append(d.assign(own=True))
        c = XE.load(X.out_root(spec['data']), m, s, 'control')
        if c is not None:
            parts.append(XE.score_rows(D, c).assign(own=False))
    if not parts:
        raise FileNotFoundError(f'no rows of {m}')
    d = pd.concat(parts, ignore_index=True)
    if 'pos' not in d:
        d['pos'] = False
    d['pos'] = d['pos'].fillna(False)
    if m in ('ours_uf', 'ours_ufa'):
        M.set_mode('final' if m == 'ours_uf' else 'final_accrw')
        d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
        d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
        keys = []
        for r in d.to_dict('records'):
            if spec['kind'] == 'lc' and r['own']:
                keys.append(dict(M.lc_keys(D, r['seq'])).get(int(r['block'])))
            else:
                keys.append(f"ours_u_{r['map']}")
        d['mkey'] = keys
        S, G = np.zeros(len(d)), np.zeros(len(d))
        mv = 100 if m == 'ours_ufa' else M.MIN_VIEWS
        for key, idx in d[d['mkey'].notna()].groupby('mkey').groups.items():
            b = M.bg(spec['data'], key)
            if len(b['best']) < mv:
                continue
            ii = d.index.get_indexer(idx)
            S[ii] = -np.log10(M.tail_p(d.loc[idx, 's'].to_numpy(float), M.tail_model(b['best'])))
            G[ii] = -np.log10(M.tail_p(d.loc[idx, 'g'].to_numpy(float), M.tail_model(b['lead'])))
        d['acc'] = d['est'].notna().to_numpy() & (S >= 3) & (G >= 3)
        d['sc'] = np.where(d['est'].notna().to_numpy(), np.minimum(S, G), -np.inf)
    else:
        thr = json.loads((X.out_root(spec['data']) / 'thresholds.json').read_text()).get(m, {}).get('threshold')
        if thr is not None:
            d['acc'] = d['acc'] & (d['sc'] > thr)
    return d


def method_rows(name, spec):
    """Stored test rows per method (columns own, seq, frame, te, re, acc, sc, pos)."""
    import u_test_eval as UT
    import map_null as M
    out = {}
    for m in METHODS:
        try:
            if name not in BASE:
                d = generic_rows(spec, m)
            elif m == 'ours_uf':
                d = M.rule_frame(name, 'ours_uf', 'final')
            elif m == 'ours_ufa':
                d = M.rule_frame(name, 'ours_ufa', 'final_accrw', 100)
            else:
                M.set_mode('')
                d = pd.concat(UT.frames(name, m), ignore_index=True)
        except Exception as e:                      # noqa: BLE001  (a method without rows on a set)
            print(f'{name} {m}: no rows ({type(e).__name__}: {str(e)[:80]})', flush=True)
            continue
        d = d.copy()
        d['seq'] = d['seq'].astype(str)
        out[m] = d[['own', 'seq', 'frame', 'te', 're', 'acc', 'sc', 'pos']].reset_index(drop=True)
    return out


def r100(sc, right, false, denom):
    """Recall with the threshold that removes every false answer: score above the largest false score."""
    sc = np.where(np.isfinite(sc), sc, -np.inf)
    thr = sc[false].max() if false.any() else -np.inf
    return round(100.0 * float((right & (sc > thr)).sum()) / max(denom, 1), 1)


def cmd_table(a):
    res = {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hist = []
    for name, spec in sets().items():
        files = sorted(OUT.glob(f'{name}_*.parquet'))
        if not files:
            continue
        ov = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ov['seq'] = ov['seq'].astype(str)
        rows = method_rows(name, spec)
        for m, d in rows.items():
            own = d[d['own']].merge(ov, on=['seq', 'frame'], how='left')
            ctrl = d[~d['own']]
            acc_all = d['acc'].to_numpy(bool)
            pose_all = (d['te'] <= 2.0) & (d['re'] <= 5.0)
            false_all = (d['own'] & (d['te'] > 15.0)) | ~d['own']
            n_false = int((acc_all & false_all.to_numpy()).sum())
            sc_all = np.where(acc_all, d['sc'].to_numpy(float), -np.inf)
            thr = sc_all[false_all.to_numpy() & acc_all].max() if (false_all.to_numpy() & acc_all).any() else -np.inf
            acc = own['acc'].to_numpy(bool)
            found = acc & ((own['te'] <= 2.0) & (own['re'] <= 5.0)).to_numpy()
            near = acc & (own['te'] > 2.0).to_numpy() & (own['te'] <= 15.0).to_numpy() & ~found
            wrong = acc & (own['te'] > 15.0).to_numpy()
            sco = np.where(acc, own['sc'].to_numpy(float), -np.inf)
            r = dict(queries=int(len(own)), control_queries=int(len(ctrl)), positives=int(own['pos'].astype(bool).sum()),
                     false_all=n_false, found_all=int(found.sum()), missing_overlap=int(own['ov_a'].isna().sum()))
            for v in VARIANTS:
                for t in THRESH:
                    ans = (own[f'ov_{v}'].fillna(0).to_numpy() >= t)
                    na = int(ans.sum())
                    r[f'{v}{int(t * 100)}'] = dict(
                        answerable=na, found=int((found & ans).sum()), near=int((near & ans).sum()),
                        wrong=int((wrong & ans).sum()), recall=round(100.0 * (found & ans).sum() / max(na, 1), 1),
                        right_outside=int((found & ~ans).sum()),
                        r100=round(100.0 * float((found & ans & (sco > thr)).sum()) / max(na, 1), 1),
                        far5=int((ans & (own['dmin'].to_numpy() > 5.0)).sum()))
            res[f'{name}/{m}'] = r
            if m == 'ours_uf':
                notpos = found & ~own['pos'].astype(bool).to_numpy()
                hist.append((name, own.loc[notpos, 'ov_a'].fillna(0).to_numpy()))
            print(name, m, json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}),
                  json.dumps(r.get('a20')), flush=True)
    (OUT / 'overlap_eval.json').write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    for name, h in hist:
        ax.hist(h, bins=bins, histtype='step', label=f'{PLAIN.get(name, name)} ({len(h)} queries)')
    ax.set_title('Overlap of the queries found by ours that are not positives under the papers\' rule')
    ax.set_xlabel('scan overlap with the map (share of occupied cells)')
    ax.set_ylabel('queries')
    ax.legend()
    fig.savefig(OUT / 'overlap_found_not_positive.png', dpi=130, bbox_inches='tight')


def cmd_sweep(a):
    """Recall at 100% precision under the overlap rule by a full sweep of the score, the definition of the other
    tables (u_test_eval.r100, map_null.test_table): right = found answer of a counted query, false = an answer beyond
    15 m or an answer to a control query (all queries), total = counted queries. Column 'all': every own query counted
    (must reproduce the all-queries values of docs/map_null.md). Sejong: the rows of sejong_eval.frame (both control
    sets). Output OUT/overlap_sweep.json."""
    import u_test_eval as UT
    res = {}
    for name, spec in sets().items():
        files = sorted(OUT.glob(f'{name}_*.parquet'))
        if not files:
            continue
        ov = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ov['seq'] = ov['seq'].astype(str)
        if name == 'sejong':
            sys.path.insert(0, str(HERE.parent / 'baseline_scale'))
            import sejong_eval as SE
            rows = {}
            for m in METHODS:
                d = SE.frame(m)
                if d is not None:
                    rows[m] = d.assign(seq=d['seq'].astype(str))
        else:
            rows = method_rows(name, spec)
        for m, d in rows.items():
            d = d.merge(ov[['seq', 'frame', 'ov_a']].drop_duplicates(['seq', 'frame']), on=['seq', 'frame'], how='left')
            own = d['own'].to_numpy(bool)
            te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
            sc = d['sc'].to_numpy(float)
            sc = np.where(np.isfinite(sc), sc, -np.inf)
            pose = (te <= 2.0) & (re <= 5.0)
            false = (own & (te > 15.0)) | ~own
            r = dict(all=UT.r100(own & pose, false, sc, int(own.sum())))
            for t in THRESH:
                ans = own & (d['ov_a'].fillna(0).to_numpy() >= t)
                r[f'a{int(t * 100)}'] = dict(counted=int(ans.sum()), r100=UT.r100(ans & pose, false, sc, int(ans.sum())))
            res[f'{name}/{m}'] = r
            print(name, m, json.dumps(r), flush=True)
    (OUT / 'overlap_sweep.json').write_text(json.dumps(res, indent=1))


def cmd_add(a):
    s = json.loads(SETS_FILE.read_text()) if SETS_FILE.exists() else {}
    seqs = a.seqs.split(',')
    s[a.name] = dict(data=a.data, kind=a.kind, seqs=seqs, maps={q: a.map for q in seqs} if a.kind == 'xs' else None)
    OUT.mkdir(parents=True, exist_ok=True)
    SETS_FILE.write_text(json.dumps(s, indent=1))
    a.seq = ''
    cmd_compute(a, s[a.name], a.name)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('compute')
    b.add_argument('--set', required=True)
    b.add_argument('--seq', default='')
    b = sp.add_parser('add')
    b.add_argument('--name', required=True)
    b.add_argument('--data', required=True)
    b.add_argument('--kind', required=True, choices=('lc', 'xs'))
    b.add_argument('--seqs', required=True)
    b.add_argument('--map', default='')
    sp.add_parser('table')
    sp.add_parser('sweep')
    a = ap.parse_args()
    {'compute': cmd_compute, 'add': cmd_add, 'table': cmd_table, 'sweep': cmd_sweep}[a.cmd](a)


if __name__ == '__main__':
    main()
