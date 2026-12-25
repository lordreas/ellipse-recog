"""Equality of two code versions on data the branch authors did not use (docs/proof/branches_verification.md).

  branch_eq.py run --repo R --out DIR [--sets kitti00,nclt0204,dcc02] [--nq 300] [--nacc 100] [--nviews 60]
               [--variant default|fallback] [--lm-only]
  branch_eq.py compare DIR_A DIR_B

run: queries of the final design (single scan and accumulated) with the code of worktree R (package and scripts of
R; data, maps and odometry files read from the main checkout). Every query stores its pose T, its score and every
value of ``Estimate.debug`` (hypotheses, counts, picks; timing keys excluded); per set also the map-only statistics
of single and raw accumulated map views and the values S and G of every query (as data/work/cleanup/regress.py).
WORK_ROOT is DIR/work, so the landmark cache starts empty and the front-end runs live: the cache files written are
the landmarks of every scan used (query scans and the earlier scans of the accumulated windows), compared bit for
bit by ``compare``.
variant fallback: the front-end's host paths (the GPU corner step's self-check forced to fail, objects_topview with
its processor objects); for the front-end branch only.
Sets (not KITTI 13 / NCLT 2012-05-26 / Venman / MulRan Riverside03): KITTI 00 against its own map (frames < 3000),
NCLT 2012-02-04 against the 2012-01-15 map, MulRan DCC02 against the DCC01 map (maps of the map-size bench).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

MAIN = Path('/home/leonard/git/ellipse-recog')
DEMOS = MAIN / 'data' / 'work' / 'demos'
PARTS = DEMOS / 'mapsize' / 'parts'
LB = DEMOS / 'lidar_benchmarks'
# set: (data, query seq, map seq, map group, map name, odometry file of the query seq)
SETS = {
    'kitti00': ('kitti', '00', '00', 'ours_u_kitti', 'ours_u_kitti_own_kitti00', LB / 'kitti_lc' / 'kf' / '00' / 'rel.npy'),
    'nclt0204': ('nclt', '2012-02-04', '2012-01-15', 'ours_u_nclt', 'ours_u_nclt_own_nclt0204',
                 LB / 'nclt_xs' / 'kf' / '2012-02-04' / 'rel.npz'),
    'dcc02': ('mulran', 'DCC02', 'DCC01', 'ours_u_mulran', 'ours_u_mulran_own_dcc02',
              LB / 'mulran_xs' / 'kf' / 'DCC02' / 'rel.npz'),
}
SKIP = ('timing',)
FALLBACK_CALLS = [0]
EXACT_CALLS = [0]


def mirror(name_set, out):
    _, _, _, grp, name, _ = SETS[name_set]
    wd = out / 'mirror' / grp / name / 'map'
    wd.mkdir(parents=True, exist_ok=True)
    for f in (PARTS / grp / name / 'map').iterdir():
        (wd / f.name).unlink(missing_ok=True)
        (wd / f.name).symlink_to(f)
    eng = out / 'mirror' / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for f in (PARTS / 'demos' / 'boreas' / 'engine').glob(f'{name}-*'):
        (eng / f.name).unlink(missing_ok=True)
        (eng / f.name).symlink_to(f)
    return wd


def val(v):
    if isinstance(v, (str, bytes)):
        return str(v)
    a = np.asarray(v)
    if a.dtype == object:
        return repr(v)
    return a.copy()


def full(est):
    d = {'T': None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).copy(), 'score': float(est.score)}
    for k, v in est.debug.items():
        if k not in SKIP:
            d['dbg.' + k] = val(v)
    return d


def set_fallback(m):
    """Front-end host paths: self-check of the exact corner kernels forced to fail; objects_topview processor objects."""
    import ellipse_recog.landmarks.frontend_cuda as FC
    if hasattr(FC, 'exact_matches'):
        FC.exact_matches = lambda *a, **k: False
    ex = m.m.extract
    inner = getattr(ex, 'extractor', ex)
    if type(inner).__name__ == 'ObjectsTopview' and hasattr(inner, 'fe'):
        inner.fe = None                       # processor objects and the TopviewCuda host corner step
    if hasattr(FC.FrontendCuda, '_corners'):  # count the host corner calls (proof that the fall-back ran)
        orig = FC.FrontendCuda._corners

        def counted(self, *a, **k):
            FALLBACK_CALLS[0] += 1
            return orig(self, *a, **k)
        FC.FrontendCuda._corners = counted
    for o in (inner, getattr(inner, 't', None)):
        if o is not None and hasattr(o, 'host_corners'):
            o.host_corners = True
    return inner


def run_set(sname, out, a, L, MN, Dm):
    data, qseq, mseq, _, _, relf = SETS[sname]
    D = Dm.dataset(data)
    wd = mirror(sname, Path(a.mirror) if a.mirror else out)
    m = L.unified('ours_uf', data)
    m.load(wd)
    inner = set_fallback(m) if a.variant == 'fallback' else getattr(m.m.extract, 'extractor', m.m.extract)
    import ellipse_recog.landmarks.frontend_cuda as FC
    if hasattr(FC, 'exact_peaks') and not getattr(FC, '_counted', False):     # count the GPU corner-step calls
        ep = FC.exact_peaks

        def counted_peaks(*x, **k):
            EXACT_CALLS[0] += 1
            return ep(*x, **k)
        FC.exact_peaks, FC._counted = counted_peaks, True
    print(sname, 'extractor', type(inner).__name__, 'fe' if getattr(inner, 'fe', 'x') is not None else 'no fe', flush=True)
    store = {}

    def query(p, uid):
        from lc import _frame
        est = m.m.localize(_frame(uid, p), None)
        store['last'] = est
        d = est.debug
        return dict(lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                    lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                    lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None)
    m.query = query
    if data == 'kitti':
        q = np.arange(3200, D.n(qseq))
    else:
        q = D.sampled(qseq)
    q = q[np.linspace(0, len(q) - 1, a.nq).astype(int)]
    rows = []
    if a.lm_only:
        for i in q:
            m.m.extract(L._frame(D.uid(qseq, i), D.scan(qseq, int(i))))
        return rows
    for i in q:
        query(D.scan(qseq, int(i)), D.uid(qseq, i))
        rows.append(dict(kind='single', frame=int(i), **full(store['last'])))
    rel = np.load(relf)
    rel = rel['rel'] if isinstance(rel, np.lib.npyio.NpzFile) else rel
    acc = L.Accum(m, D, qseq, rel)
    for i in q[np.linspace(0, len(q) - 1, a.nacc).astype(int)]:
        r = acc.query(int(i), D.scan(qseq, int(i)), D.uid(qseq, i))
        rows.append(dict(kind='acc', frame=int(i), views=r.get('views'), **full(store['last'])))
    # map-only statistics (single and raw accumulated map views) and S, G of every query (regress.py rule)
    m.m.lmrule['top'] = 50
    z = np.load(wd / 'landmarks.npz')
    nk = len(z['keyframes'])
    sel = np.linspace(0, nk - 1, a.nviews).astype(int)
    MN.run_views(m.m, wd, out / f'stats_{sname}_final.npz', sel=sel, tag='eq')
    from scipy.spatial import cKDTree
    PM = D.poses(mseq)
    kf_idx = cKDTree(PM[:, :3, 3]).query(z['keyframes'][:, :3, 3])[1]
    raw = MN.raw_fn(m, D, mseq, kf_idx, wd)
    MN.run_views(m.m, wd, out / f'stats_{sname}_final_accr.npz', sel=sel, tag='eq', accum='raw', raw=raw)
    m.m.lmrule['top'] = 5
    for kind, f, win in (('single', 'final', False), ('acc', 'final_accr', True)):
        s = np.load(out / f'stats_{sname}_{f}.npz')
        rr = MN.file_rule(s, window=win)
        rows.append(dict(kind=f'stats_{kind}', **{k: np.asarray(s[k]).copy() for k in s.files},
                         best=np.asarray(rr['best']), lead=np.asarray(rr['lead'])))
        b, l = rr['best'][np.isfinite(rr['best'])], rr['lead'][np.isfinite(rr['lead'])]
        tb, tl = MN.tail_model(b), MN.tail_model(l)
        for r in rows:
            if r['kind'] != kind or 'dbg.lm_score' not in r:
                continue
            sc = float(np.asarray(r['dbg.lm_score'])[int(r['dbg.lm_pick'])])
            r['S'] = float(-np.log10(MN.tail_p(sc, tb)))
            r['G'] = float(-np.log10(MN.tail_p(float(r['dbg.lm_margin']), tl)))
    return rows


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ['WORK_ROOT'] = str(out / 'work')
    R = Path(a.repo).resolve()
    for p in ('scripts/kitti_baselines', 'scripts/spires_baselines', 'scripts/forest', 'scripts/lidar_benchmarks', 'src'):
        sys.path.insert(0, str(R / p))
    import data as Dm
    import lc as L
    import map_null as MN
    import ellipse_recog
    print('package', Path(ellipse_recog.__file__).resolve(), 'scripts', Path(L.__file__).resolve(), flush=True)
    assert str(Path(ellipse_recog.__file__).resolve()).startswith(str(R))
    for s in a.sets.split(','):
        rows = run_set(s, out, a, L, MN, Dm)
        with open(out / f'rows_{s}.pkl', 'wb') as fh:
            pickle.dump(rows, fh)
        print(s, len(rows), 'rows', 'host corner calls', FALLBACK_CALLS[0], 'GPU corner calls', EXACT_CALLS[0], flush=True)


def same(x, y):
    """(equal bit for bit, largest absolute difference or None)."""
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or x.dtype != y.dtype:
            return False, f'shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}'
        if x.dtype.kind in 'fc':
            eq = x.tobytes() == y.tobytes() or bool(np.array_equal(x, y, equal_nan=True))
            if eq:
                return True, None
            ok = np.isfinite(x) & np.isfinite(y)
            return False, float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 'nan pattern'
        return bool(np.array_equal(x, y)), None
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return True, None
    eq = x == y
    return bool(eq), (abs(x - y) if isinstance(x, float) and isinstance(y, float) else None)


def cmd_compare(a):
    A, B = Path(a.a), Path(a.b)
    total = {}
    for fa in sorted(A.glob('rows_*.pkl')):
        fb = B / fa.name
        if not fb.exists():
            print(fa.name, 'missing in', B)
            continue
        ra, rb = pickle.loads(fa.read_bytes()), pickle.loads(fb.read_bytes())
        if len(ra) != len(rb):
            print(fa.name, 'row count', len(ra), len(rb))
            continue
        nd, nval, worst, keyd = 0, 0, {}, set()
        for x, y in zip(ra, rb):
            ks = set(x) | set(y)
            bad = False
            for k in sorted(ks):
                if k not in x or k not in y:
                    keyd.add((x['kind'], k, k in x, k in y))
                    bad = True
                    continue
                nval += 1
                ok, d = same(x[k], y[k])
                if not ok:
                    bad = True
                    worst.setdefault((x['kind'], k), []).append((x.get('frame'), d))
            nd += bad
        print(f'{fa.stem}: {len(ra)} rows, {nval} values compared, {nd} rows differ')
        for kk in sorted(keyd):
            print('  key only on one side (kind, key, in A, in B):', kk)
        for (kind, k), lst in sorted(worst.items()):
            nums = [d for _, d in lst if isinstance(d, float)]
            print(f'  {kind} {k}: {len(lst)} rows differ; largest |diff| {max(nums) if nums else "-"}; '
                  f'first frames {[f for f, _ in lst[:5]]}; e.g. {lst[0][1]}')
        total[fa.stem] = nd
    # landmark caches: every file bit for bit (arrays of the npz)
    la, lb = A / 'work' / 'landmarks', B / 'work' / 'landmarks'
    fa_ = {p.relative_to(la): p for p in la.rglob('*.npz')} if la.exists() else {}
    fb_ = {p.relative_to(lb): p for p in lb.rglob('*.npz')} if lb.exists() else {}
    common = sorted(set(fa_) & set(fb_))
    nlm, ndiff, nfile_diff, ex = 0, 0, 0, []
    for k in common:
        za, zb = np.load(fa_[k]), np.load(fb_[k])
        keys = (set(za.files) | set(zb.files)) - {'extract_s'}
        bad = False
        for f in sorted(keys):
            if f not in za.files or f not in zb.files:
                bad = True
                continue
            x, y = za[f], zb[f]
            if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                bad = True
                if len(ex) < 10:
                    ex.append((str(k), f, x.shape, y.shape))
        n = len(za['xyz'])
        nlm += n
        nfile_diff += bad
    print(f'landmark files: {len(fa_)} in A, {len(fb_)} in B, {len(common)} common, {nlm} landmarks in A of the common '
          f'files, {nfile_diff} files differ (xyz, saliency, size, tag, kind, features; extract_s excluded)')
    for e in ex:
        print('  differs:', e)
    print('rows that differ per set:', json.dumps(total))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'compare'])
    ap.add_argument('--repo', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--mirror', default='', help='folder of the map symlinks (default: --out; exFAT has no links)')
    ap.add_argument('--sets', default='kitti00,nclt0204,dcc02')
    ap.add_argument('--nq', type=int, default=300)
    ap.add_argument('--nacc', type=int, default=100)
    ap.add_argument('--nviews', type=int, default=60)
    ap.add_argument('--variant', default='default', choices=['default', 'fallback'])
    ap.add_argument('--lm-only', action='store_true')
    ap.add_argument('a', nargs='?')
    ap.add_argument('b', nargs='?')
    a = ap.parse_args()
    cmd_run(a) if a.cmd == 'run' else cmd_compare(a)


if __name__ == '__main__':
    main()
