"""Planned experiment M29 (docs/proof/dense_check.md): dense check of the 20 stored false answers of the two-test
design (docs/fp_audit.md section 2) and of a random sample of found and near answers of the same sets.

Audit after the fact, evaluation side only: the method does no dense registration and stores no point cloud. The
ground truth is read here only for the labels (stored) and for the choice of the sample.

Score (definition of scripts/fp_audit/dcc03_check.py and scripts/paper_tables/truth_check.py): the query scan
(0.25 m voxels) is put at the answered pose; fitness = share of its points with a point of the map scan (0.25 m
voxels) within 0.5 m. Map scan = the map keyframe nearest (horizontal) to the answered position. Also:
  fit_u    the same against the union of the 3 nearest map keyframes,
  fit_reg  after GICP started at the answered pose (3-stage schedule of truth_check.py), with the shift (m, deg).
Accumulated rows (ours_ufa): the query cloud is the current scan only (the answered pose is the pose of that scan).

  dense_check.py run --part car|rt     write <OUT>/<part>.jsonl (resumes; one line per case)
Threshold A: 1 % of the pooled found sample. Threshold B: 1 % of the found answers whose answered position has a
map keyframe within 15 m (a distance known without the truth); answers with no map keyframe within 15 m are not checked.

  dense_check.py table                 tables for the document, OUT/summary.json, docs/figures/proof/dense_check.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'fp_audit'))
sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
OUT = Path('/media/leonard/T9/ellipse-recog/dense_check')
FIG = ROOT / 'docs' / 'figures' / 'proof' / 'dense_check.png'
SEED = 20261225
N_FOUND, N_NEAR = 200, 30
K_MAP = 3
VOX = 0.25
THREADS = 2
D_NEAR = 15.0                        # threshold B: answers with a map keyframe within 15 m
SETS = {'car': [('mlc', 'ours_uf'), ('klc', 'ours_ufa')],
        'rt': [('rt_glen', 'ours_uf'), ('rt_glen', 'ours_ufa'), ('rt_short', 'ours_uf'), ('rt_l1204', 'ours_ufa')]}
# F of each stored false answer: docs/proof/critique_checks.md table 1.5 (key: set, row, seq, frame)
F_VAL = {('mlc', 'ours_uf', 'DCC03', 2795): 3.73, ('klc', 'ours_ufa', '08', 913): 3.18,
         ('rt_glen', 'ours_uf', '2024-12-03-13-13', 861): 3.41, ('rt_glen', 'ours_uf', '2024-12-03-13-13', 863): 3.35,
         ('rt_glen', 'ours_uf', '2024-12-10-12-07', 831): 2.54, ('rt_glen', 'ours_uf', '2024-12-10-12-07', 851): 2.43,
         ('rt_glen', 'ours_uf', '2024-12-10-12-07', 1113): 2.40, ('rt_glen', 'ours_uf', '2024-12-10-12-38', 814): 2.58,
         ('rt_glen', 'ours_uf', '2024-12-10-12-56', 1): 2.78, ('rt_glen', 'ours_uf', '2024-12-10-12-56', 704): 2.93,
         ('rt_glen', 'ours_uf', '2024-12-10-12-56', 897): 2.34, ('rt_short', 'ours_uf', '2024-12-04-15-10', 85): 2.62,
         ('rt_glen', 'ours_ufa', '2024-12-03-13-13', 6756): 3.16, ('rt_glen', 'ours_ufa', '2024-12-10-12-07', 6941): 2.14,
         ('rt_glen', 'ours_ufa', '2024-12-10-12-07', 7354): 2.67, ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 3960): 2.69,
         ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 5156): 2.44, ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 5180): 2.46,
         ('rt_l1204', 'ours_ufa', '2024-12-04-11-56', 3752): 19.98,
         ('rt_l1204', 'ours_ufa', '2024-12-04-12-08', 3381): 23.59}


def key(c):
    return f"{c['kind']}|{c['set']}|{c['row']}|{c['seq']}|{c['frame']}"


def cases(part):
    import fp_frames as F
    f = F.load()
    rng = np.random.default_rng(SEED)
    out = []
    for s, row in SETS[part]:
        g = f[(f['set'] == s) & (f['row'] == row)]
        pick = [('wrong', g[g['lab'] == 'wrong'])]
        for lab, n in (('found', N_FOUND), ('near', N_NEAR)):
            x = g[g['lab'] == lab]
            pick.append((lab, x.iloc[np.sort(rng.choice(len(x), min(n, len(x)), replace=False))]))
        for lab, x in pick:
            for _, r in x.iterrows():
                st = r['stamp']
                out.append(dict(kind=lab, set=s, row=row, seq=str(r['seq']), frame=int(r['frame']), mkey=r['mkey'],
                                stamp=None if st is None or (isinstance(st, float) and np.isnan(st)) else int(st),
                                te=float(r['te']), re=float(r['re']), S=float(r['S']), G=float(r['G']),
                                est=np.asarray(r['est'], float).reshape(4, 4)))
    return out


class CarMaps:
    """Loop closure (KITTI, MulRan): map of block b = 2 m keyframes of frames [0, block_limit) (scripts/lidar_benchmarks/lc.py)."""

    def __init__(self):
        import data as Dm
        import lc as L
        self.Dm, self.L, self.D, self.kf = Dm, L, {}, {}

    def ds(self, s):
        name = 'mulran' if s == 'mlc' else 'kitti'
        if name not in self.D:
            self.D[name] = self.Dm.dataset(name)
        return self.D[name]

    def query(self, c):
        D = self.ds(c['set'])
        return D.scan(c['seq'], c['frame'])

    def map_scans(self, c, xy):
        D = self.ds(c['set'])
        b = int(c['mkey'].rsplit('_b', 1)[1])
        k = (c['seq'], b)
        P = D.poses(c['seq'])
        if k not in self.kf:
            lim = self.L.block_limit(D, c['seq'], b)
            self.kf[k] = np.asarray(self.Dm.keyframes(P, np.arange(lim)), int)
        kf = self.kf[k]
        d = np.hypot(*(P[kf, :2, 3] - xy).T)
        o = np.argsort(d)[:K_MAP]
        return [(int(kf[i]), float(d[i]), P[kf[i]], (lambda j=int(kf[i]): D.scan(c['seq'], j))) for i in o]


class RtMaps:
    """Road Trip: map = the 2 m keyframes of the map drive (scripts/boreas/rt_night.py _map_drive)."""

    def __init__(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'farm_check'))
        sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
        import rt_night as N
        self.N, self.maps, self.seq = N, {}, {}
        self.route = {'rt_glen_map': 'glen', 'rt_short_map': 'short', 'rt_l1204_map': 'l1204'}

    def S(self, q):
        from ellipse_recog.boreas.sequence import Sequence
        if q not in self.seq:
            self.seq[q] = Sequence(self.N.RT.seqname(q), root=self.N.LINKS, require_complete=False)
        return self.seq[q]

    def query(self, c):
        p = self.S(c['seq']).deskewed_scan(int(c['stamp']))[:, :3].astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def map_scans(self, c, xy):
        if c['mkey'] not in self.maps:
            D, P, _ = self.N._map_drive(self.N.routes()[self.route[c['mkey']]])
            self.maps[c['mkey']] = (D, P)
        D, P = self.maps[c['mkey']]
        d = np.hypot(*(P[:, :2, 3] - xy).T)
        o = np.argsort(d)[:K_MAP]
        return [(int(D.stamps[i]), float(d[i]), P[i], (lambda j=int(i): D.scan(None, j))) for i in o]


def check(M, c):
    import small_gicp
    import truth_check as TC
    from scipy.spatial import cKDTree
    t0 = time.time()
    Ta = c['est']
    try:
        q = M.query(c).astype(np.float64)
        ms = M.map_scans(c, Ta[:2, 3])
        clouds = [(j, d, Pj, f().astype(np.float64)) for j, d, Pj, f in ms]
    except (OSError, FileNotFoundError, ValueError, KeyError, IndexError) as e:
        return dict(status='not checked', error=f'{type(e).__name__}: {e}')
    t_io = time.time() - t0
    t1 = time.time()
    srcd = small_gicp.voxelgrid_sampling(q, VOX).points()[:, :3]
    j0, d0, P0, m0 = clouds[0]
    tree = cKDTree(small_gicp.voxelgrid_sampling(m0, VOX).points()[:, :3])
    X0 = np.linalg.inv(P0) @ Ta
    fit, rmse = TC.fitness(tree, srcd, X0)
    t_score = time.time() - t1
    world = np.concatenate([m @ Pj[:3, :3].T + Pj[:3, 3] for _, _, Pj, m in clouds])
    tu = cKDTree(small_gicp.voxelgrid_sampling(world, VOX).points()[:, :3])
    fit_u, _ = TC.fitness(tu, srcd, Ta)
    t2 = time.time()
    X, conv, _ = TC.register(m0, q, X0, threads=THREADS)
    fit_reg, _ = TC.fitness(tree, srcd, X)
    t_reg = time.time() - t2
    return dict(status='ok', map=[j for j, _, _, _ in clouds], map_d=[d for _, d, _, _ in clouds], n_q=int(len(srcd)),
                fit=fit, rmse=rmse, fit_u=fit_u, fit_reg=fit_reg, converged=conv,
                move=float(np.linalg.norm(X[:3, 3] - X0[:3, 3])), move_deg=TC.rot_deg(X0[:3, :3].T @ X[:3, :3]),
                t_io=t_io, t_score=t_score, t_reg=t_reg)


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f'{a.part}.jsonl'
    done = set()
    if fn.exists():
        done = {json.loads(x)['key'] for x in fn.read_text().splitlines() if x.strip()}
    cs = [c for c in cases(a.part) if key(c) not in done]
    if a.limit:
        cs = cs[:a.limit]
    M = CarMaps() if a.part == 'car' else RtMaps()
    print(f'{len(cs)} cases to do, {len(done)} done', flush=True)
    with open(fn, 'a') as fh:
        for i, c in enumerate(cs):
            r = check(M, c)
            rec = {k: v for k, v in c.items() if k != 'est'}
            rec.update(key=key(c), ans_xyz=c['est'][:3, 3].tolist(), **r)
            fh.write(json.dumps(rec, default=float) + '\n')
            fh.flush()
            if i % 20 == 0 or c['kind'] == 'wrong':
                print(i, rec['kind'], rec['set'], rec['row'], rec['seq'], rec['frame'], rec.get('status'),
                      'fit %.3f reg %.3f' % (rec.get('fit', np.nan), rec.get('fit_reg', np.nan)), flush=True)


def load_all():
    rows = []
    for p in ('car', 'rt'):
        fn = OUT / f'{p}.jsonl'
        if fn.exists():
            rows += [json.loads(x) for x in fn.read_text().splitlines() if x.strip()]
    return rows


def cmd_table(a):
    import pandas as pd
    d = pd.DataFrame(load_all())
    ok = d[d['status'] == 'ok']
    fd = ok[ok['kind'] == 'found']
    summ = dict(n=len(d), not_checked=d[d['status'] != 'ok'][['set', 'row', 'seq', 'frame', 'kind']].to_dict('records'))
    thr = {}
    for sc in ('fit', 'fit_u', 'fit_reg'):
        thr[sc] = float(np.quantile(fd[sc], 0.01))
    summ['threshold_pooled_1pct'] = thr
    # threshold B: found answers whose answered position has a map keyframe within D_NEAR (known without the truth)
    fd15 = fd[fd['map_d'].apply(lambda v: v[0]) <= D_NEAR]
    thr15 = {sc: float(np.quantile(fd15[sc], 0.01)) for sc in ('fit', 'fit_u', 'fit_reg')}
    summ['threshold_B_1pct'] = thr15
    summ['found_n_B'] = int(len(fd15))
    summ['found_beyond_B'] = fd[fd['map_d'].apply(lambda v: v[0]) > D_NEAR]\
        .groupby(['set', 'row']).size().items()
    summ['found_beyond_B'] = {f'{k[0]}/{k[1]}': int(v) for k, v in summ['found_beyond_B']}
    lines = ['Thresholds (1 % of the pooled found sample): ' + ', '.join(f'{k} {v:.3f}' for k, v in thr.items())]
    lines.append(f'Threshold B (1 % of found with a map keyframe within 15 m of the answer, n {len(fd15)}): '
                 + ', '.join(f'{k} {v:.3f}' for k, v in thr15.items()))
    # per set
    lines.append('| Set | Row | Kind | n | fit median (1 % / 5 % / min) | fit_u median | fit_reg median | below pooled fit threshold |')
    lines.append('|---|---|---|---|---|---|---|---|')
    per = []
    for (s, row, kind), g in ok.groupby(['set', 'row', 'kind']):
        below = int((g['fit'] < thr['fit']).sum())
        per.append(dict(set=s, row=row, kind=kind, n=len(g), below=below, fit_med=float(g['fit'].median()),
                        fit_p1=float(g['fit'].quantile(0.01)), fit_p5=float(g['fit'].quantile(0.05)),
                        fit_min=float(g['fit'].min()), fitu_med=float(g['fit_u'].median()),
                        fitreg_med=float(g['fit_reg'].median()),
                        thr_set=float(g['fit'].quantile(0.01)) if kind == 'found' else None))
        lines.append(f"| {s} | {row} | {kind} | {len(g)} | {g['fit'].median():.3f} ({g['fit'].quantile(0.01):.3f} / "
                     f"{g['fit'].quantile(0.05):.3f} / {g['fit'].min():.3f}) | {g['fit_u'].median():.3f} | "
                     f"{g['fit_reg'].median():.3f} | {below} |")
    summ['per_set'] = per
    thr_set = {(p['set'], p['row']): p['thr_set'] for p in per if p['kind'] == 'found'}
    lines.append('')
    lines.append('| # | Set | Row | Query | Answer to truth (m) | F | map scan (dist m) | fit | fit_u | fit_reg | shift (m / deg) | '
                 'below threshold A / B / own set |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    wr = []
    order = list(F_VAL)
    for _, r in d[d['kind'] == 'wrong'].iterrows():
        k = (r['set'], r['row'], r['seq'], int(r['frame']))
        n = order.index(k) + 1 if k in order else 0
        wr.append((n, r))
    for n, r in sorted(wr, key=lambda x: x[0]):
        Fv = F_VAL.get((r['set'], r['row'], r['seq'], int(r['frame'])))
        if r['status'] != 'ok':
            lines.append(f"| {n} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | {r['te']:.1f} | {Fv} | not checked | | | | | |")
            continue
        ts = thr_set[(r['set'], r['row'])]
        lines.append(f"| {n} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | {r['te']:.1f} | {Fv:.2f} | "
                     f"{r['map'][0]} ({r['map_d'][0]:.1f}) | {r['fit']:.3f} | {r['fit_u']:.3f} | {r['fit_reg']:.3f} | "
                     f"{r['move']:.2f} / {r['move_deg']:.1f} | {'yes' if r['fit'] < thr['fit'] else 'no'} / "
                     f"{'yes' if r['fit'] < thr15['fit'] else 'no'} / {'yes' if r['fit'] < ts else 'no'} |")
    w = ok[ok['kind'] == 'wrong']
    for sc in ('fit', 'fit_u', 'fit_reg'):
        summ[f'wrong_rejected_{sc}'] = int((w[sc] < thr[sc]).sum())
        summ[f'found_cost_{sc}'] = int((fd[sc] < thr[sc]).sum())
        summ[f'B_wrong_rejected_{sc}'] = int((w[sc] < thr15[sc]).sum())
        summ[f'B_found_cost_{sc}'] = int((fd15[sc] < thr15[sc]).sum())
        summ[f'B_near_rejected_{sc}'] = int((ok[ok['kind'] == 'near'][sc] < thr15[sc]).sum())
    summ['near_n'] = int((ok['kind'] == 'near').sum())
    summ['wrong_rejected_own_set_fit'] = int(sum(r['fit'] < thr_set[(r['set'], r['row'])] for _, r in w.iterrows()))
    summ['found_n'] = int(len(fd))
    summ['wrong_checked'] = int(len(w))
    summ['time_s'] = {k: dict(median=float(ok[k].median()), p90=float(ok[k].quantile(0.9)))
                      for k in ('t_io', 't_score', 't_reg')}
    lines.append('')
    lines.append(json.dumps({k: v for k, v in summ.items() if k != 'per_set'}, indent=1, default=float))
    print('\n'.join(lines))
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    figure(ok, thr['fit'], thr15['fit'])


def figure(ok, t, t15):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    for kind, col, lab in (('found', 'tab:blue', 'found answers (sample)'), ('near', 'tab:orange', 'near answers (sample)')):
        x = ok[ok['kind'] == kind]['fit']
        ax.hist(x, bins=bins, color=col, alpha=0.6, density=True, label=f'{lab}, n = {len(x)}')
    w = ok[ok['kind'] == 'wrong']['fit']
    ax.plot(w, np.full(len(w), 0.2), 'v', color='tab:red', ms=7, ls='', label=f'false answers, n = {len(w)}')
    ax.axvline(t, color='k', ls='--', lw=1, label=f'threshold A {t:.2f} (1 % of all found)')
    ax.axvline(t15, color='k', ls=':', lw=1.2, label=f'threshold B {t15:.2f} (1 % of found with a map scan within 15 m)')
    ax.set_xlabel('fitness at the answered pose (share of query points with a map point within 0.5 m)')
    ax.set_ylabel('density')
    ax.set_title('Dense check at the answered pose')
    ax.legend(fontsize=7, loc='upper left')
    fig.savefig(FIG, dpi=90, bbox_inches='tight')


# ---- second run (2026-12-26): window query cloud, held-out sample, held-out false answers -------------------------
# Frozen rule of section 5 (threshold B on fit): an answer whose answered position has a map keyframe within D_NEAR is
# rejected when fit < THR_B; other answers are not checked (kept). Neither value is changed here.
THR_B = 0.475
SEED2 = 20261226                     # held-out sample: a new draw that excludes every query of the first sample
KITTI_RUNS = Path('/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/kitti_lc/runs/ours_ufa')
LC_ODO = ROOT / 'data' / 'work' / 'demos' / 'lc_odo'
HARD = Path('/media/leonard/T9/ellipse-recog/hard_city')
ODO_A_RT = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')


class Window:
    """The accumulated query window of the method (scripts/lidar_benchmarks/lc.py Accum.views and Accum.query): the
    query scan plus one earlier scan at every WINDOW_STEP m of odometry path back to WINDOW_LENGTH, moved into the
    query frame by the chained odometry. The method drops the oldest views when the landmark room is full; the
    stored row gives the number of views it used (``views``), so the first views - 1 earlier scans are taken."""

    def __init__(self):
        import lc as L
        self.L, self.cache = L, {}

    def acc(self, key, rel_file):
        if key not in self.cache:
            self.cache[key] = self.L.Accum(None, None, None, np.load(rel_file))
        return self.cache[key]

    def cloud(self, A, i, views, scan):
        js = A.views(int(i))
        if views is None or views < 1 or views - 1 > len(js):
            raise ValueError(f'views {views} against {len(js)} window scans')
        parts = [scan(int(i)).astype(np.float64)]
        for j in js[:views - 1]:
            T = np.linalg.inv(A.P[int(i)]) @ A.P[int(j)]
            parts.append(scan(int(j)).astype(np.float64) @ T[:3, :3].T + T[:3, 3])
        self.n0 = len(parts[0])                 # points of the query scan (the first part of the cloud)
        return np.concatenate(parts), [int(j) for j in js[:views - 1]]


def score(q, clouds, Ta):
    """fit and fit_u of the query cloud q (query frame) at the answered pose Ta; clouds = [(id, dist, pose, points)]."""
    import small_gicp
    import truth_check as TC
    from scipy.spatial import cKDTree
    srcd = small_gicp.voxelgrid_sampling(q, VOX).points()[:, :3]
    j0, d0, P0, m0 = clouds[0]
    tree = cKDTree(small_gicp.voxelgrid_sampling(m0, VOX).points()[:, :3])
    fit, _ = TC.fitness(tree, srcd, np.linalg.inv(P0) @ Ta)
    world = np.concatenate([m @ Pj[:3, :3].T + Pj[:3, 3] for _, _, Pj, m in clouds])
    tu = cKDTree(small_gicp.voxelgrid_sampling(world, VOX).points()[:, :3])
    fit_u, _ = TC.fitness(tu, srcd, Ta)
    return dict(fit=fit, fit_u=fit_u, n_q=int(len(srcd)), map=[j for j, _, _, _ in clouds],
                map_d=[d for _, d, _, _ in clouds])


def _jsonl(fn):
    return [json.loads(x) for x in fn.read_text().splitlines() if x.strip()] if fn.exists() else []


def _append(fh, rec):
    fh.write(json.dumps(rec, default=float) + '\n')
    fh.flush()


def stored_views(c, cache):
    """Number of views the stored accumulated row used: KITTI from runs/ours_ufa/<seq>_lc_main.jsonl, Road Trip from
    runs_acc/<map>__<drive>.jsonl (stored odometry; the stamp is checked)."""
    if c['set'] == 'klc':
        k = ('klc', c['seq'])
        if k not in cache:
            cache[k] = {int(r['frame']): r.get('views') for r in _jsonl(KITTI_RUNS / f"{c['seq']}_lc_main.jsonl")}
        return cache[k][int(c['frame'])], None
    k = (c['mkey'], c['seq'])
    if k not in cache:
        fn = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc') / f"{c['mkey']}__{c['seq']}.jsonl"
        cache[k] = {int(r['i']): (r.get('views'), int(r['stamp'])) for r in _jsonl(fn)}
    v, st = cache[k][int(c['frame'])]
    if st != int(c['stamp']):
        raise ValueError(f'stamp {st} of the stored row against {c["stamp"]}')
    return v, st


def cmd_window(a):
    """Accumulated answers of the first sample (same cases, same seed): fit and fit_u with the newest scan (again,
    as a check against the stored values) and with the whole window as the query cloud, same map scans."""
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f'window_{a.part}.jsonl'
    done = {r['key'] for r in _jsonl(fn)}
    first = {r['key']: r for r in _jsonl(OUT / f'{a.part}.jsonl')}
    cs = [c for c in cases(a.part) if c['row'] == 'ours_ufa' and key(c) not in done]
    if a.limit:
        cs = cs[:a.limit]
    M = CarMaps() if a.part == 'car' else RtMaps()
    W, vc = Window(), {}
    print(f'window {a.part}: {len(cs)} cases to do, {len(done)} done', flush=True)
    with open(fn, 'a') as fh:
        for n, c in enumerate(cs):
            rec = dict(key=key(c), kind=c['kind'], set=c['set'], row=c['row'], seq=c['seq'], frame=c['frame'])
            t0 = time.time()
            try:
                if key(c) not in first:
                    raise KeyError('case not in the first run')
                views, _ = stored_views(c, vc)
                if a.part == 'car':
                    D = M.ds(c['set'])
                    A = W.acc(('kitti', c['seq']), Path(str(ROOT / 'data/work/demos/lidar_benchmarks/kitti_lc/kf'))
                              / c['seq'] / 'rel.npy')

                    def scan(j, D=D, s=c['seq']):
                        return D.scan(s, j)
                else:
                    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
                    import rt_night as N
                    if ('fd', c['seq']) not in vc:
                        vc[('fd', c['seq'])] = N.FullDrive(c['seq'])
                    D = vc[('fd', c['seq'])]
                    if int(D.stamps[int(c['frame'])]) != int(c['stamp']):
                        raise ValueError('scan index of the drive moved')
                    A = W.acc(('rt', c['seq']), N.FULL / 'odo' / f"rel_{c['seq']}.npy")

                    def scan(j, D=D):
                        return D.scan(None, j)
                qw, js = W.cloud(A, c['frame'], views, scan)
                ms = M.map_scans(c, c['est'][:2, 3])
                clouds = [(j, d, Pj, f().astype(np.float64)) for j, d, Pj, f in ms]
                s1 = score(qw[:W.n0], clouds, c['est'])
                sw = score(qw, clouds, c['est'])
                rec.update(status='ok', views=int(views), win=js, odo='stored', fit1=s1['fit'], fit_u1=s1['fit_u'],
                           fit_w=sw['fit'], fit_uw=sw['fit_u'], n_q1=s1['n_q'], n_qw=sw['n_q'], map=sw['map'],
                           map_d=sw['map_d'], fit_stored=first[key(c)].get('fit'),
                           fit_u_stored=first[key(c)].get('fit_u'), t=time.time() - t0)
            except (OSError, ValueError, KeyError, IndexError) as e:
                rec.update(status='not checked', error=f'{type(e).__name__}: {e}')
            _append(fh, rec)
            if n % 20 == 0 or c['kind'] == 'wrong':
                print(n, rec['kind'], rec['set'], rec['seq'], rec['frame'], rec['status'],
                      'fit1 %.3f fit_w %.3f' % (rec.get('fit1', np.nan), rec.get('fit_w', np.nan)), flush=True)


def heldout_cases(part):
    """New sample: same sets, rows and strata as cases(); found up to N_HELD per (set, row) and every near answer;
    every query of the first sample (any kind, either row of the set) is excluded before the draw."""
    import fp_frames as F
    f = F.load()
    used = set()
    for p in ('car', 'rt'):
        for c in cases(p):
            used.add((c['set'], c['seq'], c['stamp'] if c['stamp'] is not None else c['frame']))
    rng = np.random.default_rng(SEED2)
    out = []
    for s, row in SETS[part]:
        g = f[(f['set'] == s) & (f['row'] == row)]
        for lab, n in (('found', N_FOUND), ('near', None)):
            x = g[g['lab'] == lab]
            if s.startswith('rt_'):
                u = np.array([(s, str(q), int(t)) in used for q, t in zip(x['seq'], x['stamp'])], bool)
            else:
                u = np.array([(s, str(q), int(fr)) in used for q, fr in zip(x['seq'], x['frame'])], bool)
            x = x[~u]
            if n is not None:
                x = x.iloc[np.sort(rng.choice(len(x), min(n, len(x)), replace=False))]
            for _, r in x.iterrows():
                st = r['stamp']
                out.append(dict(kind=lab, set=s, row=row, seq=str(r['seq']), frame=int(r['frame']), mkey=r['mkey'],
                                stamp=None if st is None or (isinstance(st, float) and np.isnan(st)) else int(st),
                                te=float(r['te']), re=float(r['re']), est=np.asarray(r['est'], float).reshape(4, 4)))
    return out


def cmd_heldout(a):
    """Held-out sample scored with the frozen rule (newest scan, nearest map keyframe; fit and fit_u, no GICP)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f'held_{a.part}.jsonl'
    done = {r['key'] for r in _jsonl(fn)}
    cs = [c for c in heldout_cases(a.part) if key(c) not in done]
    if a.limit:
        cs = cs[:a.limit]
    M = CarMaps() if a.part == 'car' else RtMaps()
    print(f'held-out {a.part}: {len(cs)} cases to do, {len(done)} done', flush=True)
    with open(fn, 'a') as fh:
        for n, c in enumerate(cs):
            rec = {k: v for k, v in c.items() if k != 'est'}
            rec['key'] = key(c)
            t0 = time.time()
            try:
                q = M.query(c).astype(np.float64)
                ms = M.map_scans(c, c['est'][:2, 3])
                clouds = [(j, d, Pj, f().astype(np.float64)) for j, d, Pj, f in ms]
                rec.update(status='ok', **score(q, clouds, c['est']), t=time.time() - t0)
            except (OSError, ValueError, KeyError, IndexError) as e:
                rec.update(status='not checked', error=f'{type(e).__name__}: {e}')
            _append(fh, rec)
            if n % 50 == 0:
                print(n, rec['kind'], rec['set'], rec['row'], rec['seq'], rec['frame'], rec['status'],
                      'fit %.3f' % rec.get('fit', np.nan), flush=True)


# held-out false answers 1: loop closure with maps from odometry poses (docs/proof/lc_odometry_maps.md), every answer
# more than 15 m from the truth with two tests (l2 == 'wrong'). The map side is the odometry block map (keyframes and
# poses from the chained odometry: KITTI repair A, MulRan stored), as the method had it.
def odo_cases():
    import pandas as pd
    out = []
    for data, meth in (('kitti', 'ours_uf'), ('kitti', 'ours_ufa'), ('mulran', 'ours_uf'), ('mulran', 'ours_ufa')):
        d = pd.read_parquet(LC_ODO / f'rows_{data}_{meth}.parquet')
        w = d[(d['l2'] == 'wrong') & d['own']]
        for _, r in w.iterrows():
            q = None
            for fq in sorted((LC_ODO / 'odo' / 'q').glob(f"{data}_{r['seq']}_b*.jsonl")):
                for x in _jsonl(fq):
                    if x['method'] == meth and int(x['frame']) == int(r['frame']) and x.get('own', True):
                        q = x
                if q is not None:
                    break
            out.append(dict(src='odo_map', data=data, row=meth, seq=str(r['seq']), frame=int(r['frame']),
                            block=int(r['block']), te=float(r['te']), re=float(r['re']), F=float(r['F']),
                            three=bool(r['acc3']), d_kf=float(r['d_kf']), views=None if q is None else q.get('views'),
                            est=None if q is None or q.get('est') is None else np.asarray(q['est'], float).reshape(4, 4)))
    return out


def cmd_odo(a):
    import data as Dm
    import lc as L
    fn = OUT / 'held_false_odo.jsonl'
    done = {(r['data'], r['row'], r['seq'], r['frame']) for r in _jsonl(fn)}
    D = {n: Dm.dataset(n) for n in ('kitti', 'mulran')}
    W = Window()
    with open(fn, 'a') as fh:
        for c in odo_cases():
            if (c['data'], c['row'], c['seq'], c['frame']) in done:
                continue
            rec = {k: v for k, v in c.items() if k != 'est'}
            try:
                if c['est'] is None:
                    raise KeyError('no stored pose')
                Dd, s = D[c['data']], c['seq']
                relf = L.out_root(c['data']) / 'kf' / s / ('rel_a.npy' if c['data'] == 'kitti' else 'rel.npy')
                A = W.acc((c['data'], s, relf.name), relf)
                P = A.P                                      # odometry poses T_{0 <- j} (no ground truth)
                kf = np.asarray(Dm.keyframes(P, np.arange(L.block_limit(Dd, s, c['block']))), int)
                Ta = c['est']
                dd = np.hypot(*(P[kf, :2, 3] - Ta[:2, 3]).T)
                o = np.argsort(dd)[:K_MAP]
                clouds = [(int(kf[i]), float(dd[i]), P[kf[i]], Dd.scan(s, int(kf[i])).astype(np.float64)) for i in o]
                q = Dd.scan(s, c['frame']).astype(np.float64)
                rec.update(status='ok', odo='A' if c['data'] == 'kitti' else 'stored', **score(q, clouds, Ta))
                if c['row'] == 'ours_ufa':
                    qw, js = W.cloud(A, c['frame'], c['views'], lambda j: Dd.scan(s, j))
                    sw = score(qw, clouds, Ta)
                    rec.update(fit_w=sw['fit'], fit_uw=sw['fit_u'], win=js)
            except (OSError, ValueError, KeyError, IndexError) as e:
                rec.update(status='not checked', error=f'{type(e).__name__}: {e}')
            _append(fh, rec)
            print('odo', rec['data'], rec['row'], rec['seq'], rec['frame'], rec['status'],
                  'fit %.3f d %.1f' % (rec.get('fit', np.nan), (rec.get('map_d') or [np.nan])[0]), flush=True)


# held-out false answers 2: hard out-of-map queries of the city route (docs/proof/hard_city_route.md), every
# two-test false answer. The rows store the 50 hypotheses with position and heading only; the answered pose is
# rebuilt as (position, heading) of the picked hypothesis with the tilt (roll, pitch) of the method's deployed
# answer of the same query. The deployed answer itself is scored beside it.
def cmd_hard(a):
    sys.path.insert(0, str(HERE_PROOF))
    import hard_city as HC
    tab = json.loads((ROOT / 'data/work/demos/proof/hard_city/table.json').read_text())
    fn = OUT / 'held_false_hard.jsonl'
    done = {(r['mode'], r['uid']) for r in _jsonl(fn)}
    M = RtMaps()
    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
    import rt_night as N
    W = Window()
    rows = {}
    for sub in ('single_all', 'acc_all'):
        for f in sorted((HARD / sub).glob('*.jsonl')):
            for x in _jsonl(f):
                rows[(sub, x['uid'])] = x
    with open(fn, 'a') as fh:
        for fa in tab['false']:
            if (fa['mode'], fa['uid']) in done:
                continue
            r = rows[(fa['mode'], fa['uid'])]
            rec = dict(src='hard_city', mode=fa['mode'], uid=fa['uid'], seq=r['seq'], te=fa['te'], F=fa['F'],
                       three=fa['three'], direction=fa['direction'])
            try:
                pos = np.asarray(r['T']).reshape(4, 4)[:3, 3]         # truth: only for the 30 m removal (evaluator)
                _, _, pk = HC.rule(r['h'], pos)
                E = np.asarray(r['est'], float).reshape(4, 4)
                ye, yh = math.atan2(E[1, 0], E[0, 0]), float(r['h']['yaw'][pk])
                Ta = np.eye(4)
                Ta[:3, :3] = _rz(yh) @ _rz(-ye) @ E[:3, :3]
                Ta[:3, 3] = np.asarray(r['h']['t'][pk], float)
                stamp = int(r['uid'].rsplit('_', 1)[1])
                if ('fd', r['seq']) not in rows:
                    rows[('fd', r['seq'])] = N.FullDrive(r['seq'])
                D = rows[('fd', r['seq'])]
                i = D.pos[stamp]
                c = dict(mkey='rt_glen_map')
                q = D.scan(None, i).astype(np.float64)
                for tag, T in (('', Ta), ('_dep', E)):
                    ms = M.map_scans(c, T[:2, 3])
                    clouds = [(j, d, Pj, f().astype(np.float64)) for j, d, Pj, f in ms]
                    s1 = score(q, clouds, T)
                    rec.update({f'fit{tag}': s1['fit'], f'fit_u{tag}': s1['fit_u'], f'map{tag}': s1['map'],
                                f'map_d{tag}': s1['map_d']})
                    if fa['mode'] == 'acc_all':
                        A = W.acc(('rtA', r['seq']), ODO_A_RT / f"rel_{r['seq']}.npy")
                        qw, js = W.cloud(A, i, r.get('views'), lambda j: D.scan(None, j))
                        sw = score(qw, clouds, T)
                        rec.update({f'fit_w{tag}': sw['fit'], f'fit_uw{tag}': sw['fit_u']}, odo='A', win=js)
                rec.update(status='ok', pick=int(pk), ans_t=Ta[:3, 3].tolist(), dyaw_deg=math.degrees(yh - ye))
            except (OSError, ValueError, KeyError, IndexError) as e:
                rec.update(status='not checked', error=f'{type(e).__name__}: {e}')
            _append(fh, rec)
            print('hard', rec['mode'], rec['uid'], rec['status'], 'fit %.3f d %.1f' % (
                rec.get('fit', np.nan), (rec.get('map_d') or [np.nan])[0]), flush=True)


HERE_PROOF = Path(__file__).resolve().parent


def _rz(y):
    c, s = math.cos(y), math.sin(y)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cp(k, n):
    """Exact (Clopper-Pearson) 95 % interval of k of n, in %."""
    from scipy.stats import beta
    if n == 0:
        return (float('nan'), float('nan'))
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return (100 * lo, 100 * hi)


def cmd_table2(a):
    import pandas as pd
    summ = json.loads((OUT / 'summary.json').read_text())
    thrA, thrB = summ['threshold_pooled_1pct'], summ['threshold_B_1pct']
    assert abs(thrB['fit'] - THR_B) < 5e-4, thrB
    lines, res = [], {}
    # A: window
    w = pd.DataFrame(_jsonl(OUT / 'window_car.jsonl') + _jsonl(OUT / 'window_rt.jsonl'))
    res['window_n'] = len(w)
    res['window_not_checked'] = w[w['status'] != 'ok'].reindex(columns=['set', 'seq', 'frame', 'kind', 'error']).to_dict('records')
    w = w[w['status'] == 'ok'].copy()
    res['window_check_max_diff'] = float(np.nanmax(np.abs(w['fit1'] - w['fit_stored'])))
    w['d0'] = w['map_d'].apply(lambda v: v[0])
    w['gate'] = w['d0'] <= D_NEAR
    w['kind'] = w['kind'].replace({'wrong': 'false'})
    lines.append('A. window | set | kind | n | fit newest median (min / max) | fit window median (min / max) | '
                 'fit_u newest median | fit_u window median | views median')
    for (s, k), g in w.groupby(['set', 'kind']):
        lines.append(f"| {s} | {k} | {len(g)} | {g['fit1'].median():.3f} ({g['fit1'].min():.3f} / {g['fit1'].max():.3f}) | "
                     f"{g['fit_w'].median():.3f} ({g['fit_w'].min():.3f} / {g['fit_w'].max():.3f}) | "
                     f"{g['fit_u1'].median():.3f} | {g['fit_uw'].median():.3f} | {g['views'].median():.0f} |")
    for k, g in w.groupby('kind'):
        lines.append(f"| all | {k} | {len(g)} | {g['fit1'].median():.3f} ({g['fit1'].min():.3f} / {g['fit1'].max():.3f}) | "
                     f"{g['fit_w'].median():.3f} ({g['fit_w'].min():.3f} / {g['fit_w'].max():.3f}) | "
                     f"{g['fit_u1'].median():.3f} | {g['fit_uw'].median():.3f} | {g['views'].median():.0f} |")
    lines.append('A. rejection at the existing thresholds (accumulated answers) | score | thr | kind | n checked | '
                 'rejected newest | rejected window')
    rej = []
    for sc, s1, sw in (('fit', 'fit1', 'fit_w'), ('fit_u', 'fit_u1', 'fit_uw')):
        for nm, thr, gate in (('A', thrA[sc], False), ('B', thrB[sc], True)):
            for k in ('false', 'found', 'near'):
                g = w[w['kind'] == k]
                if gate:
                    g = g[g['gate']]
                r1, r2 = int((g[s1] < thr).sum()), int((g[sw] < thr).sum())
                rej.append(dict(score=sc, thr=nm, value=thr, kind=k, n=len(g), newest=r1, window=r2))
                lines.append(f'| {sc} | {nm} {thr:.3f} | {k} | {len(g)} | {r1} | {r2} |')
    res['window_rejection'] = rej
    wf = w[w['kind'] == 'false'][['set', 'seq', 'frame', 'views', 'd0', 'fit1', 'fit_w', 'fit_u1', 'fit_uw']]
    res['window_false'] = wf.to_dict('records')
    lines.append(wf.to_string())
    # 1 % values of the window fit among the accumulated found answers (reading only, no new threshold)
    fw = w[(w['kind'] == 'found')]
    res['window_found_p1'] = dict(all=float(fw['fit_w'].quantile(0.01)), gate=float(fw[fw['gate']]['fit_w'].quantile(0.01)))
    # B: held-out sample
    h = pd.DataFrame(_jsonl(OUT / 'held_car.jsonl') + _jsonl(OUT / 'held_rt.jsonl'))
    first = pd.DataFrame(load_all())
    res['held_n'] = len(h)
    res['held_not_checked'] = h[h['status'] != 'ok'].reindex(columns=['set', 'row', 'seq', 'frame', 'kind', 'error']).to_dict('records')
    ov = set(zip(h['set'], h['seq'], h['frame'], h['row'])) & set(zip(first['set'], first['seq'], first['frame'], first['row']))
    res['held_overlap_with_first'] = len(ov)
    lines.append('B. held-out | set | row | kind | drawn | checked under B | rejected')
    hb = []
    for nm, d in (('first', first), ('held', h)):
        ok = d[d['status'] == 'ok'].copy()
        ok['gate'] = ok['map_d'].apply(lambda v: v[0]) <= D_NEAR
        for (s, row, k), g in ok.groupby(['set', 'row', 'kind']):
            if k == 'wrong':
                continue
            gg = g[g['gate']]
            hb.append(dict(sample=nm, set=s, row=row, kind=k, n=len(g), checked=len(gg), rej=int((gg['fit'] < THR_B).sum()),
                           rej_u=int((gg['fit_u'] < thrB['fit_u']).sum())))
        for k in ('found', 'near'):
            g = ok[(ok['kind'] == k) & ok['gate']]
            r = int((g['fit'] < THR_B).sum())
            lo, hi = cp(r, len(g))
            res[f'{nm}_{k}'] = dict(n=int((ok['kind'] == k).sum()), checked=len(g), rej=r, pct=100 * r / max(len(g), 1),
                                    lo=lo, hi=hi, rej_u=int((g['fit_u'] < thrB['fit_u']).sum()))
            lines.append(f"{nm} {k}: drawn {(ok['kind'] == k).sum()}, checked {len(g)}, rejected {r} "
                         f"({100 * r / max(len(g), 1):.2f} % [{lo:.2f}, {hi:.2f}]), fit_u rejected {res[f'{nm}_{k}']['rej_u']}")
    res['held_per_set'] = hb
    for x in hb:
        lines.append(f"| {x['sample']} | {x['set']} | {x['row']} | {x['kind']} | {x['n']} | {x['checked']} | {x['rej']} |")
    # held-out false answers
    hf = []
    for r in _jsonl(OUT / 'held_false_odo.jsonl'):
        hf.append(dict(src='odometry map', set=f"{'klc' if r['data'] == 'kitti' else 'mlc'}", row=r['row'],
                       query=f"{r['seq']} / {r['frame']}", te=r['te'], F=r['F'], three=r['three'], status=r['status'],
                       d0=(r.get('map_d') or [np.nan])[0], fit=r.get('fit'), fit_u=r.get('fit_u'), fit_w=r.get('fit_w'),
                       odo=r.get('odo')))
    for r in _jsonl(OUT / 'held_false_hard.jsonl'):
        hf.append(dict(src='hard city', set='rt_glen', row='ours_uf' if r['mode'] == 'single_all' else 'ours_ufa',
                       query=f"{r['seq']} / {r['uid'].rsplit('_', 1)[1]}", te=r['te'], F=r['F'], three=r['three'],
                       status=r['status'], d0=(r.get('map_d') or [np.nan])[0], fit=r.get('fit'), fit_u=r.get('fit_u'),
                       fit_w=r.get('fit_w'), fit_dep=r.get('fit_dep'), d0_dep=(r.get('map_d_dep') or [np.nan])[0],
                       fit_w_dep=r.get('fit_w_dep'), dyaw=r.get('dyaw_deg')))
    for x in hf:
        x['checked'] = bool(x['status'] == 'ok' and x['d0'] <= D_NEAR)
        x['rejected'] = bool(x['checked'] and x['fit'] < THR_B)
    res['held_false'] = hf
    for src in ('odometry map', 'hard city'):
        g = [x for x in hf if x['src'] == src]
        lines.append(f"{src}: {len(g)} false answers, scored {sum(x['status'] == 'ok' for x in g)}, checked under B "
                     f"{sum(x['checked'] for x in g)}, rejected {sum(x['rejected'] for x in g)}; with F (three tests) "
                     f"{sum(x['three'] for x in g)}, of them rejected {sum(x['rejected'] for x in g if x['three'])}")
    lines.append(pd.DataFrame(hf).to_string())
    print('\n'.join(lines))
    (OUT / 'summary2.json').write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table', 'window', 'heldout', 'odo', 'hard', 'table2'])
    ap.add_argument('--part', choices=['car', 'rt'], default='car')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table, 'window': cmd_window, 'heldout': cmd_heldout, 'odo': cmd_odo,
     'hard': cmd_hard, 'table2': cmd_table2}[a.cmd](a)


if __name__ == '__main__':
    main()
