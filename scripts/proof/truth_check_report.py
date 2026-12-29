"""Tables and figures of the truth check (docs/proof/truth_check_nclt_rt.md) from the registrations of truth_check.py.
Evaluation only. Writes OUT/report/tables.md, OUT/report/summary.json, docs/proof/figs/truth_check_*.png and, with
--export, the corrected truth files of the Road Trip summer loops beside the MulRan ones (format of truth_fix.py).

  truth_check_report.py [--export]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'lidar_benchmarks'), str(ROOT / 'scripts' / 'proof')]
import truth_check as TC  # noqa: E402

OUT = TC.OUT
REP = OUT / 'report'
FIX = Path('/media/leonard/T9/ellipse-recog/truth_fix/truth')
FIG = ROOT / 'docs' / 'proof' / 'figs'
REASONS = ['starts disagree', 'low fitness', 'no map keyframe within 15 m', 'no map keyframe within 30 m']
NAMES = {'nclt': 'NCLT (sample)', 'rt_l0718': 'Road Trip loop 2025-07-18 (sample)',
         'rt_l0806': 'Road Trip loop 2025-08-06 (sample)', 'full_rt_l0718': 'Road Trip loop 2025-07-18 (all queries)',
         'full_rt_l0806': 'Road Trip loop 2025-08-06 (all queries)', 'mulran_DCC02': 'MulRan DCC02 (sample)',
         'mulran_Riverside02': 'MulRan Riverside02 (sample)', 'mulran_Sejong02': 'MulRan Sejong02 (sample)'}
NCLT_TEST = ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')
NAMES.update({f'full_nclt_{x}': f'NCLT {x} (all queries)' for x in NCLT_TEST})
NAMES['full_nclt'] = 'NCLT, six test sessions (all queries)'
GROUPS = {'ours_out': 'answers of ours outside tolerance', 'ours_in': 'answers of ours inside tolerance',
          'none': 'queries without answer of ours', 'bev_out': 'answers of BEVPlace++ outside tolerance'}
LINES = []


def out(s=''):
    LINES.append(s)
    print(s)


def q(v, p):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, p)) if len(v) else float('nan')


def f2(v, n=2):
    return '-' if not np.isfinite(v) else f'{v:,.{n}f}'


def table(head, rows):
    out('| ' + ' | '.join(head) + ' |')
    out('|' + '---|' * len(head))
    for r in rows:
        out('| ' + ' | '.join(str(x) for x in r) + ' |')
    out()


def load(name):
    f = OUT / 'res' / f'{name}.parquet'
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    if name.startswith('full_'):              # full run stopped early: only the registered queries
        d = d[d['status'].notna()].reset_index(drop=True)
    return d if len(d) else None


def ingroup(d, g):
    return d['groups'].fillna('').str.split(',').apply(lambda x: g in x)


# ---- path distance along the query drive (for the smoothness) -------------------------------------------------------
_PATH = {}


def path_of(name, d):
    """Distance along the query drive (m) of each row of d."""
    s = np.full(len(d), np.nan)
    if 'nclt' in name or name.startswith('mulran_'):
        import data as Dm
        D = Dm.dataset('nclt' if 'nclt' in name else 'mulran')
        for seq in d['seq'].unique():
            if seq not in _PATH:
                P = D.poses(seq)[:, :3, 3]
                _PATH[seq] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            m = (d['seq'] == seq).to_numpy()
            s[m] = _PATH[seq][d.loc[m, 'frame'].to_numpy(int)]
        return s
    full = pd.read_parquet(OUT / 'plan' / f"full_{name.replace('full_', '')}.parquet", columns=['seq', 'frame', 'Tq'])
    for seq, g in full.groupby('seq'):
        g = g.sort_values('frame')
        P = np.stack([np.asarray(v)[[3, 7, 11]] for v in g['Tq']])
        cum = pd.Series(np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))], index=g['frame'].to_numpy())
        m = (d['seq'] == seq).to_numpy()
        s[m] = cum.reindex(d.loc[m, 'frame'].to_numpy()).to_numpy()
    return s


def smooth(d, s, comps, L, rng):
    """Change of each offset component between neighbouring corrected queries (same drive, path distance <= L)
    against the change between random pairs of corrected queries of the same drive."""
    res = {}
    nb, rp = {c: [] for c in comps}, {c: [] for c in comps}
    npairs = 0
    for seq in d['seq'].unique():
        m = (d['seq'] == seq).to_numpy()
        g = d[m].assign(_s=s[m]).sort_values('_s')
        if len(g) < 2:
            continue
        ds = np.diff(g['_s'].to_numpy())
        k = np.flatnonzero(ds <= L)
        npairs += len(k)
        i = rng.integers(0, len(g), 4 * len(g))
        j = rng.integers(0, len(g), 4 * len(g))
        for c in comps:
            v = g[c].to_numpy()
            nb[c].append(np.abs(v[k + 1] - v[k]))
            rp[c].append(np.abs(v[i] - v[j])[i != j])
    for c in comps:
        a, b = np.concatenate(nb[c]) if nb[c] else np.array([]), np.concatenate(rp[c]) if rp[c] else np.array([])
        res[c] = dict(neigh=q(a, .5), neigh90=q(a, .9), rand=q(b, .5), ratio=q(a, .5) / q(b, .5) if len(b) else np.nan)
    res['pairs'] = int(npairs)
    return res


def smooth_pose(d, s, Tq, W, L, rng):
    """Smoothness of the whole offset: translation = |change of the offset vector|, rotation = angle between the
    offset rotations (Rq^T Rw) of the two queries; neighbours (same drive, <= L m along the path) against random
    pairs of the same drive. Returns medians and the ratios."""
    dv = W[:, :3, 3] - Tq[:, :3, 3]
    Ro = np.einsum('nji,njk->nik', Tq[:, :3, :3], W[:, :3, :3])
    seqs = d['seq'].to_numpy()
    nt, nr, rt, rr = [], [], [], []

    def ang(A, B):
        M = np.einsum('nji,njk->nik', A, B)
        return np.degrees(np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    for seq in np.unique(seqs):
        ix = np.flatnonzero(seqs == seq)
        ix = ix[np.argsort(s[ix])]
        if len(ix) < 2:
            continue
        k = np.flatnonzero(np.diff(s[ix]) <= L)
        a, b = ix[k], ix[k + 1]
        nt.append(np.linalg.norm(dv[a] - dv[b], axis=1))
        nr.append(ang(Ro[a], Ro[b]))
        i, j = rng.choice(ix, 4 * len(ix)), rng.choice(ix, 4 * len(ix))
        i, j = i[i != j], j[i != j]
        rt.append(np.linalg.norm(dv[i] - dv[j], axis=1))
        rr.append(ang(Ro[i], Ro[j]))
    c = lambda x: np.concatenate(x) if x else np.array([])     # noqa: E731
    nt, nr, rt, rr = c(nt), c(nr), c(rt), c(rr)
    return dict(pairs=int(len(nt)), t_neigh=q(nt, .5), t_rand=q(rt, .5), t_ratio=q(nt, .5) / q(rt, .5),
                r_neigh=q(nr, .5), r_rand=q(rr, .5), r_ratio=q(nr, .5) / q(rr, .5))


def poses_of(d):
    return (np.stack([np.asarray(v, float).reshape(4, 4) for v in d['Tq']]),
            np.stack([np.asarray(v, float).reshape(4, 4) for v in d['W']]))


# ---- sections -------------------------------------------------------------------------------------------------------
def quality(sets):
    out('### Quality test\n')
    rows = []
    for name, d in sets.items():
        vc = d['status'].value_counts()
        rows.append([NAMES[name], f'{len(d):,}', f"{vc.get('ok', 0):,} ({100 * vc.get('ok', 0) / len(d):.1f}%)"]
                    + [f'{vc.get(r, 0):,}' for r in REASONS]
                    + [f"{int(d['status'].fillna('error').str.startswith('error').sum())}"])
        if name == 'nclt':
            for g in GROUPS:
                x = d[ingroup(d, g)]
                vc = x['status'].value_counts()
                rows.append([f'NCLT: {GROUPS[g]}', f'{len(x):,}', f"{vc.get('ok', 0):,} ({100 * vc.get('ok', 0) / len(x):.1f}%)"]
                            + [f'{vc.get(r, 0):,}' for r in REASONS] + ['0'])
    table(['Set', 'Queries', 'Corrected (quality test passed)'] + [r.capitalize() for r in REASONS] + ['Error'], rows)


def fitness(sets, S):
    out('### Fitness and inlier RMSE at the stored truth, at the registered pose and at the answer\n')
    out('Queries with a corrected truth only. Median over the queries; fitness = share of query points with a map point '
        'within 0.5 m; RMSE over those points (m).\n')
    rows = []
    for name, d in sets.items():
        d = d[d['status'] == 'ok']
        gl = [g for g in GROUPS if ingroup(d, g).any()] if 'groups' in d else []
        for g in gl:
            x = d[ingroup(d, g)]
            for m, lab in (('ours', 'ours'), ('bev', 'BEVPlace++')):
                if f'fit_{m}' not in x:
                    continue
                y = x[x[f'fit_{m}'].notna()]
                if not len(y):
                    continue
                r = [NAMES[name], GROUPS[g], lab, f'{len(y):,}', f2(y['fit_truth'].median(), 3), f2(y['fit'].median(), 3),
                     f2(y[f'fit_{m}'].median(), 3), f2(y['rmse_truth'].median(), 3), f2(y['rmse'].median(), 3),
                     f2(y[f'rmse_{m}'].median(), 3)]
                rows.append(r)
                S.setdefault('fitness', {}).setdefault(name, {})[f'{g}/{m}'] = dict(
                    n=len(y), fit_truth=float(y['fit_truth'].median()), fit_reg=float(y['fit'].median()),
                    fit_ans=float(y[f'fit_{m}'].median()), rmse_truth=float(y['rmse_truth'].median()),
                    rmse_reg=float(y['rmse'].median()), rmse_ans=float(y[f'rmse_{m}'].median()))
            if g == 'none':
                rows.append([NAMES[name], GROUPS[g], '-', f'{len(x):,}', f2(x['fit_truth'].median(), 3),
                             f2(x['fit'].median(), 3), '-', f2(x['rmse_truth'].median(), 3), f2(x['rmse'].median(), 3), '-'])
    table(['Set', 'Queries', 'Answer of', 'n', 'Fitness at stored truth', 'at registered pose', 'at answer',
           'RMSE at stored truth', 'at registered pose', 'at answer'], rows)


def offsets(sets, S, by=None):
    out('### Offset registered minus stored truth\n')
    out('Queries with a corrected truth. Translation in the world frame; rotation = stored^T registered, split into yaw '
        '(about the vertical of the stored truth), roll, pitch and tilt (angle between the two vertical axes).\n')
    rows = []
    for name, d in sets.items():
        d = d[d['status'] == 'ok']
        parts = [('all', d)]
        if 'groups' in d and name in ('nclt', 'rt_l0718', 'rt_l0806', 'full_nclt'):
            parts += [(GROUPS[g], d[ingroup(d, g)]) for g in GROUPS if ingroup(d, g).any()]
        if name in ('nclt', 'rt_l0718', 'rt_l0806', 'full_rt_l0718', 'full_rt_l0806', 'full_nclt'):
            parts += [(f'drive {s}', g) for s, g in d.groupby('seq')]
        for lab, x in parts:
            if not len(x):
                continue
            r = dict(n=len(x), dh50=q(x['off_dh'], .5), dh90=q(x['off_dh'], .9), dz50=q(x['off_dz'], .5),
                     adz50=q(x['off_dz'].abs(), .5), adz90=q(x['off_dz'].abs(), .9), yaw50=q(x['off_yaw'].abs(), .5),
                     tilt50=q(x['off_tilt'], .5), tilt90=q(x['off_tilt'], .9), roll50=q(x['off_roll'], .5),
                     pitch50=q(x['off_pitch'], .5), dt50=q(x['off_dt'], .5), dt90=q(x['off_dt'], .9),
                     rot50=q(x['off_rot'], .5), rot90=q(x['off_rot'], .9))
            S.setdefault('offsets', {}).setdefault(name, {})[lab] = r
            rows.append([NAMES[name], lab, f"{r['n']:,}", f"{f2(r['dh50'])} / {f2(r['dh90'])}", f2(r['dz50']),
                         f"{f2(r['adz50'])} / {f2(r['adz90'])}", f2(r['yaw50']), f"{f2(r['tilt50'])} / {f2(r['tilt90'])}",
                         f2(r['roll50']), f2(r['pitch50']), f"{f2(r['dt50'])} / {f2(r['dt90'])}"])
    table(['Set', 'Queries', 'n', 'Horizontal median / 90% (m)', 'Height median (m)', '|Height| median / 90% (m)',
           '|Yaw| median (deg)', 'Tilt median / 90% (deg)', 'Roll median (deg)', 'Pitch median (deg)',
           '3-D translation median / 90% (m)'], rows)


def tilts(d, S):
    out('### NCLT: tilt of the vertical axis against the world vertical\n')
    out('Angle between the z axis of the pose and the world z axis (deg), median / 90%. The query scan is levelled with '
        'the IMU roll and pitch, so a perfect pose of the levelled frame has tilt 0 when the IMU and the truth agree.\n')
    d = d[d['status'] == 'ok']
    rows = []
    for g in GROUPS:
        x = d[ingroup(d, g)]
        r = [GROUPS[g], f'{len(x):,}', f"{f2(q(x['tilt_stored'], .5))} / {f2(q(x['tilt_stored'], .9))}",
             f"{f2(q(x['tilt_reg'], .5))} / {f2(q(x['tilt_reg'], .9))}"]
        for m in ('ours', 'bev'):
            y = x[f'tilt_{m}'] if f'tilt_{m}' in x else pd.Series(dtype=float)
            r.append(f"{f2(q(y, .5))} / {f2(q(y, .9))}")
        rows.append(r)
    for s, x in d.groupby('seq'):
        rows.append([f'drive {s}', f'{len(x):,}', f"{f2(q(x['tilt_stored'], .5))} / {f2(q(x['tilt_stored'], .9))}",
                     f"{f2(q(x['tilt_reg'], .5))} / {f2(q(x['tilt_reg'], .9))}",
                     f"{f2(q(x['tilt_ours'], .5))} / {f2(q(x['tilt_ours'], .9))}",
                     f"{f2(q(x['tilt_bev'], .5))} / {f2(q(x['tilt_bev'], .9))}"])
    table(['Queries', 'n', 'Stored truth', 'Registered pose', 'Answer of ours', 'Answer of BEVPlace++'], rows)


def smoothness(sets, S, rng):
    out('### Smoothness of the offset along the path\n')
    out('Neighbours = consecutive corrected queries of the same drive at most L m apart along the path. Ratio = median '
        'change between neighbours / median change between random pairs of corrected queries of the same drive '
        '(0 = smooth along the path, a slowly varying truth error; about 1 = no relation to the place, registration '
        'noise).\n')
    rows = []
    comps = ['off_dx', 'off_dy', 'off_dz', 'off_yaw', 'off_roll', 'off_pitch', 'off_tilt']
    for name, d in sets.items():
        d = d[d['status'] == 'ok'].reset_index(drop=True)
        if len(d) < 3:
            continue
        s = path_of(name, d)
        for L in ((5.0,) if name.startswith('full_') else (10.0,)):
            r = smooth(d, s, comps, L, rng)
            S.setdefault('smooth', {}).setdefault(name, {})[str(L)] = r
            rows.append([NAMES[name], f'{L:.0f}', f"{r['pairs']:,}"]
                        + [f"{f2(r[c]['neigh'], 3)} / {f2(r[c]['rand'], 3)} ({f2(r[c]['ratio'])})" for c in comps])
    table(['Set', 'L (m)', 'Pairs', 'x (m)', 'y (m)', 'height (m)', 'yaw (deg)', 'roll (deg)', 'pitch (deg)',
           'tilt (deg)'], rows)
    out('Cells: median change between neighbours / between random pairs (ratio).\n')


def moves(sets, S):
    out('### Answers inside tolerance (2 m, 5 deg) of the stored truth and of the registered pose\n')
    rows = []
    for name, d in sets.items():
        for m, lab in (('ours', 'ours'), ('bev', 'BEVPlace++')):
            if f'{m}_te_reg' not in d:
                continue
            a = d[d[m].notna()] if m in d else d.iloc[:0]
            a = a[a[f'{m}_te'].notna()]
            if not len(a):
                continue
            ok = a['status'] == 'ok'
            ins = TC.inside(a[f'{m}_te'], a[f'{m}_re'])
            insr = TC.inside(a[f'{m}_te_reg'], a[f'{m}_re_reg'])
            for part, sel in (('outside tolerance (stored)', ~ins), ('inside tolerance (stored)', ins)):
                x = sel & ok
                r = dict(answers=int(sel.sum()), corrected=int(x.sum()), inside_reg=int((x & insr).sum()),
                         wrong_reg=int((x & (a[f'{m}_te_reg'] > 15)).sum()))
                if name == 'nclt' and m == 'ours':
                    f3 = (a['ours_lab3'] != 'none')
                    r['with_F'] = dict(answers=int((sel & f3).sum()), corrected=int((x & f3).sum()),
                                       inside_reg=int((x & insr & f3).sum()))
                S.setdefault('moves', {}).setdefault(name, {})[f'{m}/{part}'] = r
                rows.append([NAMES[name], lab, part, f"{r['answers']:,}", f"{r['corrected']:,}",
                             f"{r['inside_reg']:,}", f"{r['corrected'] - r['inside_reg']:,}"])
    table(['Set', 'Answer of', 'Sample', 'Answers', 'With corrected truth', 'Inside tolerance of the registered pose',
           'Outside'], rows)


def nclt_detail(d, S):
    out('### NCLT: answers of ours outside tolerance, error parts against stored truth and registered pose\n')
    x = d[ingroup(d, 'ours_out') & (d['status'] == 'ok')]
    rows = []
    for lab, te, tilt, yaw, rot in (('stored truth', 'ours_te', 'ours_tilt_st', 'ours_yaw_st', 'ours_re'),
                                    ('registered pose', 'ours_te_reg', 'ours_tilt_reg', 'ours_yaw_reg', 'ours_re_reg')):
        rows.append([lab, f'{len(x):,}', f"{f2(q(x[te], .5))} / {f2(q(x[te], .9))}",
                     f"{f2(q(x[rot], .5))} / {f2(q(x[rot], .9))}", f"{f2(q(x[tilt], .5))} / {f2(q(x[tilt], .9))}",
                     f"{f2(q(x[yaw].abs(), .5))} / {f2(q(x[yaw].abs(), .9))}"])
    table(['Against', 'n', 'Position error median / 90% (m)', '3-D angle median / 90% (deg)', 'Tilt part (deg)',
           '|Yaw| part (deg)'], rows)


def nclt_timing(d, S):
    """Yaw offset against the turn rate of the stored truth, per drive. A slope b (s) means the registered heading
    equals the stored heading at time t + b: a time offset between the scan and its stored pose."""
    import data as Dm
    D = Dm.dataset('nclt')
    out('### NCLT: rotation offset against the turn rate (time offset between scan and stored pose)\n')
    out('Turn rate and speed from the stored truth (frames i-2 and i+2). Fit: yaw offset = b x turn rate + c; '
        'along-track offset = b x speed + c. b is a time offset (s).\n')
    d = d[d['status'] == 'ok']
    rows, parts = [], []
    for seq, g in d.groupby('seq'):
        T, t, f = D.poses(seq), D.times(seq), g['frame'].to_numpy(int)
        f0, f1 = np.clip(f - 2, 0, len(T) - 1), np.clip(f + 2, 0, len(T) - 1)
        yw = lambda R: np.arctan2(R[:, 1, 0], R[:, 0, 0])            # noqa: E731
        yr = np.degrees(np.angle(np.exp(1j * (yw(T[f1]) - yw(T[f0]))))) / (t[f1] - t[f0])
        fwd = T[f, :3, 0]
        sp = np.einsum('ij,ij->i', (T[f1, :3, 3] - T[f0, :3, 3]) / (t[f1] - t[f0])[:, None], fwd)
        al = np.einsum('ij,ij->i', g[['off_dx', 'off_dy', 'off_dz']].to_numpy(), fwd)
        b, c = np.polyfit(yr, g['off_yaw'], 1)
        r = float(np.corrcoef(yr, g['off_yaw'])[0, 1])
        ba, _ = np.polyfit(sp, al, 1)
        ra = float(np.corrcoef(sp, al)[0, 1])
        S.setdefault('nclt_timing', {})[seq] = dict(n=len(g), b_yaw=float(b), c_yaw=float(c), r_yaw=r, b_along=float(ba),
                                                    r_along=ra)
        rows.append([seq, f'{len(g):,}', f'{b:.3f}', f'{r:.2f}', f'{ba:.3f}', f'{ra:.2f}'])
        parts.append(g.assign(_yr=np.abs(yr)))
    table(['Drive', 'n', 'Yaw fit b (s)', 'Correlation', 'Along-track fit b (s)', 'Correlation'], rows)
    x = pd.concat(parts)
    bins = [0, 2, 5, 10, 20, 50, 1e9]
    rows = []
    for (lo, hi), lab in zip(zip(bins[:-1], bins[1:]), ['0-2', '2-5', '5-10', '10-20', '20-50', '> 50']):
        y = x[(x['_yr'] > lo) & (x['_yr'] <= hi)]
        y11 = y[y['seq'] == '2012-11-16']
        rows.append([lab, f'{len(y):,}', f2(q(y['off_yaw'].abs(), .5)), f2(q(y['off_tilt'], .5)), f'{len(y11):,}',
                     f2(q(y11['off_yaw'].abs(), .5)), f2(q(y11['off_tilt'], .5))])
    out('Rotation offset by turn rate (median):\n')
    table(['Turn rate (deg/s)', 'n (all drives)', '|Yaw| offset (deg)', 'Tilt offset (deg)', 'n (2012-11-16)',
           '|Yaw| offset (deg)', 'Tilt offset (deg)'], rows)


def witness(sets, S, binm=250.0, lim=1.0):
    """Road Trip: several query drives against one map drive. Per stretch of the map drive (250 m of its path,
    stretch of each corrected query = nearest map keyframe to its registered position), the median height offset of
    each query drive. Stretch with at least 3 drives: 'map drive off' if every drive is off by more than 1 m with the
    same sign; 'query drive(s) off' if some but not all are; 'agree' if none."""
    out('### Road Trip: which drive is off (several query drives as witnesses)\n')
    rows = []
    for loop in TC.RT_LOOPS:
        parts = [d for n in (loop, f'full_{loop}') if (d := sets.get(n)) is not None]
        if not parts:
            continue
        d = pd.concat(parts).drop_duplicates(['seq', 'frame'])
        d = d[d['status'] == 'ok']
        z = np.load(OUT / 'plan' / f'full_{loop}_map.npz')
        mp = z['poses'][:, :3, 3]
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mp, axis=0), axis=1))]
        from scipy.spatial import cKDTree
        W = np.stack([np.asarray(v)[[3, 7, 11]] for v in d['W']])
        _, j = cKDTree(mp[:, :2]).query(W[:, :2])
        d = d.assign(_bin=(cum[j] // binm).astype(int))
        res = {'stretches': 0, 'agree': 0, 'map drive off': 0, 'query drive(s) off': 0, 'drives off': {}}
        for b, g in d.groupby('_bin'):
            m = g.groupby('seq')['off_dz'].median()
            if len(m) < 3:
                continue
            res['stretches'] += 1
            off = m.abs() > lim
            if off.all() and (np.sign(m).nunique() == 1):
                res['map drive off'] += 1
            elif off.any():
                res['query drive(s) off'] += 1
                for sq in m.index[off]:
                    res['drives off'][sq] = res['drives off'].get(sq, 0) + 1
            else:
                res['agree'] += 1
        S.setdefault('witness', {})[loop] = res
        rows.append([loop, f"{res['stretches']}", f"{res['agree']}", f"{res['query drive(s) off']}",
                     f"{res['map drive off']}", ', '.join(f'{k} ({v})' for k, v in sorted(res['drives off'].items()))])
    table(['Loop', 'Stretches with >= 3 query drives', 'All agree with the map drive', 'Some query drives off',
           'Every query drive off the same way (map drive off)', 'Query drive (stretches off)'], rows)


def mulran_control(sets, S):
    out('### MulRan control: this code against the existing corrected truth (truth_fix.py)\n')
    rows = []
    for seq in ('DCC02', 'Riverside02', 'Sejong02'):
        d = sets.get(f'mulran_{seq}')
        if d is None:
            continue
        t = pd.read_parquet(FIX / f'{seq}.parquet').set_index('frame')
        m = d[(d['status'] == 'ok')]
        m = m[m['frame'].map(lambda f: t.at[f, 'status'] == 'ok' if f in t.index else False)]
        W1 = np.stack([np.asarray(v).reshape(4, 4) for v in m['W']])
        W0 = np.stack([np.asarray(t.at[f, 'W']).reshape(4, 4) for f in m['frame']])
        dt = np.linalg.norm(W1[:, :3, 3] - W0[:, :3, 3], axis=1)
        M = np.einsum('nji,njk->nik', W0[:, :3, :3], W1[:, :3, :3])
        dr = np.degrees(np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        st0 = d['frame'].map(lambda f: t.at[f, 'status'] if f in t.index else 'missing')
        agree = int(((d['status'] == 'ok') == (st0 == 'ok')).sum())
        ins = TC.inside(d['ours_te'], d['ours_re'])
        okd = d['status'] == 'ok'
        insr = TC.inside(d['ours_te_reg'], d['ours_re_reg'])
        r = dict(n=len(d), ok=int(okd.sum()), both_ok=len(m), status_agree=agree, dt50=q(dt, .5), dt90=q(dt, .9),
                 dtmax=float(dt.max()) if len(dt) else np.nan, dr50=q(dr, .5), out=int((~ins).sum()),
                 out_ok=int((~ins & okd).sum()), out_inside_reg=int((~ins & okd & insr).sum()),
                 in_ok=int((ins & okd).sum()), in_inside_reg=int((ins & okd & insr).sum()))
        S.setdefault('mulran_control', {})[seq] = r
        rows.append([seq, f"{r['n']}", f"{r['ok']}", f"{r['status_agree']}", f"{r['both_ok']}",
                     f"{f2(r['dt50'], 3)} / {f2(r['dt90'], 3)} / {f2(r['dtmax'], 3)}", f2(r['dr50'], 3),
                     f"{r['out_inside_reg']} of {r['out_ok']}", f"{r['in_inside_reg']} of {r['in_ok']}"])
    table(['Sequence', 'Answers sampled', 'Corrected here', 'Same quality-test outcome as truth_fix.py',
           'Corrected in both', 'Position difference median / 90% / max (m)', 'Rotation difference median (deg)',
           'Outside tolerance (stored) -> inside of the registered pose', 'Inside (stored) -> inside of the registered pose'],
          rows)


def fit3(d):
    """Median fitness at stored truth, registered pose and our answer: corrected queries with an answer of ours;
    all of them and those outside tolerance of the stored truth."""
    if d is None or 'fit_ours' not in d:
        return None, None
    a = d[(d['status'] == 'ok') & d['fit_ours'].notna()]
    o = a[~TC.inside(a['ours_te'], a['ours_re'])]
    f = lambda x: dict(n=len(x), truth=float(x['fit_truth'].median()), reg=float(x['fit'].median()),   # noqa: E731
                       ans=float(x['fit_ours'].median()))
    return f(a), f(o)


def fmt3(r):
    return '-' if not r else f"{r['truth']:.2f} / {r['reg']:.2f} / {r['ans']:.2f} ({r['n']:,})"


def nclt_pitch(d, S):
    """Common pitch offset: constant in the sensor frame, or a tilt of one world frame against the other? A tilt of
    the map frame by angle a about a horizontal world axis at azimuth t shows in the query frame as
    pitch = a cos(h - t), roll = -a sin(h - t) (h = heading): it turns with the heading. An offset fixed in the
    sensor frame (calibration, levelling) does not. Fit per drive: pitch = c + p cos h + q sin h (same for roll)."""
    out('### NCLT: common pitch offset, fixed in the sensor frame or a world tilt?\n')
    out('Fit per drive over the corrected queries: offset = c + p cos(heading) + q sin(heading). c = part fixed in the '
        'sensor frame; amplitude sqrt(p^2 + q^2) = part that turns with the heading (a tilt between the world frames).\n')
    d = d[d['status'] == 'ok']
    rows = []
    for seq, g in d.groupby('seq'):
        T = np.stack([np.asarray(v).reshape(4, 4) for v in g['Tq']])
        h = np.arctan2(T[:, 1, 0], T[:, 0, 0])
        A = np.c_[np.ones(len(h)), np.cos(h), np.sin(h)]
        r = {}
        for c in ('off_pitch', 'off_roll'):
            x, *_ = np.linalg.lstsq(A, g[c].to_numpy(), rcond=None)
            res = g[c].to_numpy() - A @ x
            r[c] = dict(c=float(x[0]), amp=float(np.hypot(x[1], x[2])), az=float(np.degrees(np.arctan2(x[2], x[1]))),
                        sd=float(np.std(res)), se_c=float(np.std(res) / np.sqrt(len(h))))
        S.setdefault('nclt_pitch', {})[seq] = dict(n=len(g), **r)
        rows.append([seq, f'{len(g):,}', f"{r['off_pitch']['c']:.2f} +- {r['off_pitch']['se_c']:.2f}",
                     f"{r['off_pitch']['amp']:.2f}", f"{r['off_roll']['c']:.2f} +- {r['off_roll']['se_c']:.2f}",
                     f"{r['off_roll']['amp']:.2f}", f"{r['off_pitch']['sd']:.2f} / {r['off_roll']['sd']:.2f}"])
    table(['Drive', 'n', 'Pitch: fixed part c (deg, +- standard error)', 'Pitch: part turning with heading (deg)',
           'Roll: fixed part c (deg)', 'Roll: part turning with heading (deg)', 'Residual sd pitch / roll (deg)'], rows)


def per_drive(sets, S):
    out('### Full corrections: coverage and offset per drive\n')
    rows = []
    for name in ('full_rt_l0718', 'full_rt_l0806', 'full_nclt'):
        d = sets.get(name)
        if d is None:
            continue
        for seq, g in d.groupby('seq'):
            ok = g[g['status'] == 'ok']
            vc = g['status'].value_counts()
            r = dict(n=len(g), ok=len(ok), cov=len(ok) / len(g), dh50=q(ok['off_dh'], .5), dh90=q(ok['off_dh'], .9),
                     dz50=q(ok['off_dz'], .5), adz90=q(ok['off_dz'].abs(), .9), rot50=q(ok['off_rot'], .5),
                     rot90=q(ok['off_rot'], .9), above2=float((ok['off_dt'] > 2).mean()) if len(ok) else np.nan,
                     reasons={k: int(v) for k, v in vc.items() if k != 'ok'})
            S.setdefault('per_drive', {})[f'{name}/{seq}'] = r
            rows.append([NAMES[name].split(' (')[0], seq, f'{len(g):,}', f"{len(ok):,} ({100 * r['cov']:.1f}%)",
                         f"{f2(r['dh50'])} / {f2(r['dh90'])}", f2(r['dz50']), f2(r['adz90']),
                         f"{f2(r['rot50'])} / {f2(r['rot90'])}", f"{100 * r['above2']:.1f}%",
                         ', '.join(f'{k}: {v}' for k, v in r['reasons'].items())])
    table(['Set', 'Drive', 'Queries', 'Corrected', 'Horizontal offset median / 90% (m)', 'Height offset median (m)',
           'abs(height) 90% (m)', 'Rotation offset median / 90% (deg)', 'Offset above 2 m', 'Not corrected: reason'],
          rows)


def table_c(sets, S, rng):
    out('### Table for the paper: every corrected set\n')
    rows = []
    comps = ['off_dx', 'off_dy', 'off_dz', 'off_yaw', 'off_roll', 'off_pitch']
    import data as Dm
    D = Dm.dataset('mulran')
    for seq in ('DCC02', 'Riverside02', 'Sejong02'):
        t = pd.read_parquet(FIX / f'{seq}.parquet')
        ok = t[t['status'] == 'ok'].reset_index(drop=True)
        W = np.stack([np.asarray(v).reshape(4, 4) for v in ok['W']])
        P = D.poses(seq)[ok['frame'].to_numpy(int)]
        R = np.einsum('nji,njk->nik', P[:, :3, :3], W[:, :3, :3])
        ok['off_dz'] = ok['off_z']
        ok['off_dx'], ok['off_dy'] = ok['off_x'], ok['off_y']
        ok['off_roll'] = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
        ok['off_pitch'] = np.degrees(np.arcsin(np.clip(-R[:, 2, 0], -1, 1)))
        dt = np.sqrt(ok['off_x'] ** 2 + ok['off_y'] ** 2 + ok['off_z'] ** 2)
        s = path_of(f'mulran_{seq}', ok)
        sm = smooth_pose(ok, s, P, W, 5.0, rng)
        sam = sets.get(f'mulran_{seq}')
        f_all, f_out = fit3(sam)
        rec = dict(fit_all=f_all, fit_out=f_out, coverage=float((t['status'] == 'ok').mean()), queries=len(t),
                   dt50=q(dt, .5), dt90=q(dt, .9), rot50=q(ok['off_rot'], .5), rot90=q(ok['off_rot'], .9), smooth=sm)
        S.setdefault('table_c', {})[seq] = rec
        rows.append([f'MulRan {seq} (all queries; fitness: sample of 300 answers)', f'{len(t):,}', fmt3(f_all),
                     fmt3(f_out), f"{100 * rec['coverage']:.1f}%",
                     f"{f2(rec['dt50'])} / {f2(rec['dt90'])}", f"{f2(rec['rot50'])} / {f2(rec['rot90'])}",
                     f"{f2(sm['t_ratio'])} / {f2(sm['r_ratio'])}", f"{sm['pairs']:,} (5 m)"])
    for name in ('nclt', 'full_nclt', 'full_rt_l0718', 'full_rt_l0806', 'rt_l0718', 'rt_l0806'):
        d = sets.get(name)
        if d is None:
            continue
        ok = d[d['status'] == 'ok'].reset_index(drop=True)
        s = path_of(name, ok)
        L = 5.0 if name.startswith('full_') else 10.0
        Tq, W = poses_of(ok)
        sm = smooth_pose(ok, s, Tq, W, L, rng)
        f_all, f_out = fit3(d)
        rec = dict(fit_all=f_all, fit_out=f_out, coverage=float((d['status'] == 'ok').mean()), queries=len(d),
                   dt50=q(ok['off_dt'], .5), dt90=q(ok['off_dt'], .9), rot50=q(ok['off_rot'], .5),
                   rot90=q(ok['off_rot'], .9), smooth=sm, L=L)
        S.setdefault('table_c', {})[name] = rec
        rows.append([NAMES[name], f'{len(d):,}', fmt3(f_all), fmt3(f_out),
                     f"{100 * rec['coverage']:.1f}%", f"{f2(rec['dt50'])} / {f2(rec['dt90'])}",
                     f"{f2(rec['rot50'])} / {f2(rec['rot90'])}", f"{f2(sm['t_ratio'])} / {f2(sm['r_ratio'])}",
                     f"{sm['pairs']:,} ({L:.0f} m)"])
    table(['Set', 'Queries', 'Fitness stored / corrected / our answer, all answers (n)',
           'Same, answers outside tolerance of the stored truth (n)', 'Coverage of the quality test', '3-D offset median / 90% (m)', 'Rotation offset median / 90% (deg)',
           'Smoothness ratio, translation / rotation', 'Neighbour pairs (L)'], rows)
    out('Smoothness ratio = median change of the offset between neighbouring corrected queries / median change '
        'between random pairs of corrected queries of the same drive (translation: length of the change of the '
        'offset vector; rotation: angle between the two offset rotations). Near 0: the offset is a smooth field '
        'along the path; near 1: unrelated to the place.\n')


def figures(sets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    d = sets.get('nclt')
    if d is not None:
        import data as Dm
        D = Dm.dataset('nclt')
        ok = d[d['status'] == 'ok']
        fig, ax = plt.subplots(figsize=(6, 4))
        for lab, sel in (('other five drives', ok['seq'] != '2012-11-16'), ('2012-11-16', ok['seq'] == '2012-11-16')):
            yr, yo = [], []
            for seq, g in ok[sel].groupby('seq'):
                T, t, f = D.poses(seq), D.times(seq), g['frame'].to_numpy(int)
                f0, f1 = np.clip(f - 2, 0, len(T) - 1), np.clip(f + 2, 0, len(T) - 1)
                yw = lambda R: np.arctan2(R[:, 1, 0], R[:, 0, 0])            # noqa: E731
                yr.append(np.degrees(np.angle(np.exp(1j * (yw(T[f1]) - yw(T[f0]))))) / (t[f1] - t[f0]))
                yo.append(g['off_yaw'].to_numpy())
            yr, yo = np.concatenate(yr), np.concatenate(yo)
            b, c = np.polyfit(yr, yo, 1)
            ax.plot(yr, yo, '.', ms=3, label=f'{lab} (fit: {b:.2f} s)')
            xx = np.array([yr.min(), yr.max()])
            ax.plot(xx, b * xx + c, '-', lw=1, color=ax.lines[-1].get_color())
        ax.set_xlabel('turn rate of the stored truth (deg/s)')
        ax.set_ylabel('yaw offset, registered - stored (deg)')
        ax.set_title('NCLT: yaw offset against turn rate')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / 'truth_check_nclt_yaw.png', dpi=130)
        plt.close(fig)
    for name in ('rt_l0718', 'rt_l0806'):                 # the samples cover the whole loop
        d = sets.get(name)
        if d is None:
            continue
        ok = d[d['status'] == 'ok'].reset_index(drop=True)
        ok['_s'] = path_of(name, ok)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        for seq, g in ok.groupby('seq'):
            g = g.sort_values('_s')
            ax.plot(g['_s'] / 1000, g['off_dz'], '.', ms=2, label=seq)
        ax.set_xlabel('distance along the query drive (km)')
        ax.set_ylabel('height offset, registered - stored (m)')
        ax.set_title(f"{NAMES[name].split(' (')[0]}: height of the registered pose against the stored truth")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(FIG / f"truth_check_{name.replace('full_', '')}_height.png", dpi=130)
        plt.close(fig)


def export():
    """Corrected truth of the summer loops beside the MulRan files, in their format (README of that folder)."""
    for loop in TC.RT_LOOPS:
        d = load(f'full_{loop}')
        if d is None:
            continue
        cols = ['seq', 'frame', 'key', 'direction', 'n_keys', 'status', 'grid_x', 'grid_y', 'grid_yaw', 'grid_score',
                'grid_second', 'grid_at_truth', 'fit_truth', 'rmse_truth', 'a_fit', 'a_move', 'b_fit', 'b_move',
                'ab_dt', 'ab_dr', 'fit', 'rmse', 'W', 'd_map']
        e = d[cols].rename(columns={'key': 'stamp'}).copy()
        e['off_x'], e['off_y'], e['off_z'] = d['off_dx'], d['off_dy'], d['off_dz']
        e['off_yaw'], e['off_rot'] = d['off_yaw'], d['off_rot']
        e['off_roll'], e['off_pitch'], e['off_tilt'] = d['off_roll'], d['off_pitch'], d['off_tilt']
        e.to_parquet(FIX / f'{loop}.parquet')
        print('wrote', FIX / f'{loop}.parquet', len(e), int((e['status'] == 'ok').sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(TC.SEED)
    sets = {n: d for n in NAMES if (d := load(n)) is not None}
    fn = [sets.pop(f'full_nclt_{x}') for x in NCLT_TEST if f'full_nclt_{x}' in sets]
    if fn:                                     # the six full NCLT sessions as one set (per-drive rows inside)
        sets['full_nclt'] = pd.concat(fn, ignore_index=True)
    S = {}
    REP.mkdir(parents=True, exist_ok=True)
    quality(sets)
    fitness(sets, S)
    offsets(sets, S)
    nk = 'full_nclt' if 'full_nclt' in sets else 'nclt'
    if nk in sets:
        tilts(sets[nk], S)
        nclt_detail(sets[nk], S)
        nclt_timing(sets[nk], S)
        nclt_pitch(sets[nk], S)
    smoothness(sets, S, rng)
    moves(sets, S)
    per_drive(sets, S)
    witness(sets, S)
    mulran_control(sets, S)
    table_c(sets, S, rng)
    figures(sets)
    (REP / 'tables.md').write_text('\n'.join(LINES) + '\n')
    (REP / 'summary.json').write_text(json.dumps(S, indent=1, default=float))
    if a.export:
        export()


if __name__ == '__main__':
    main()
