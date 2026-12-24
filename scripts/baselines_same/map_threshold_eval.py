"""Tables of experiment 2 (docs/baselines_same_and_mapthreshold.md): each baseline's own score with the threshold from
its map (map_threshold.py), beside the same baseline at its development threshold and beside ours. Evaluation: reads
the ground truth. Called by ``map_threshold.py eval``; output data/work/demos/baselines_same/mapthreshold.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import map_threshold as MT

sys.path.insert(0, str(MT.REPO / 'scripts' / 'unilgl'))
import eval_unilgl as EU  # noqa: E402
import map_null as MN  # noqa: E402
import u_test_eval as UT  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402

Dm = MT.Dm
UT.BASE = tuple(UT.BASE) + ('bevplace_same', 'egonn_same', 'sc_same')
VARIANTS = {'bevplace': ('inl', 'sim'), 'egonn': ('inl', 'sim'), 'sc': ('sim',)}
PLAIN = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context'}
VNAME = {'inl': 'inlier count', 'sim': 'similarity'}


def tail(pool, counts):
    """map_null.tail_model with the 0.25 scale floor for counts only."""
    smp = np.sort(pool[np.isfinite(pool)])
    u = float(np.quantile(smp, MT.Q_TAIL))
    ex = smp[smp > u] - u
    sg = float(ex.mean()) if len(ex) else 1.0
    if counts:
        sg = max(sg, MT.SIG_MIN)
    elif not len(ex) or sg <= 0:
        sg = 1e-6
    return dict(u=u, sigma=sg, m=max(len(ex), 1), q=MT.Q_TAIL, smp=smp)


def frames(bench, m):
    """Scored rows (own and control) of a bench; columns of u_test_eval.frames plus acc0 (the method answered) and
    the map of each row."""
    if bench == 'sejong':
        D = Dm.dataset('mulran')
        root = X.out_root('mulran')
        parts = []
        d = XE.load(root, m, 'Sejong02', 'own')
        if d is not None:
            d = XE.score_rows(D, d)
            d['pos'], d['R'], d['own'] = d['pos5'], 5.0, True
            parts.append(d)
        for s, kind, tag in (('Sejong02', 'control', ''), ('DCC02', 'own', '_ctlSejong01')):
            c = XE.load(root, m, s, kind, tag)
            if c is not None:
                c = XE.score_rows(D, c).assign(own=False, pos=False, R=5.0)
                parts.append(c)
        if not parts:
            return None
        d = pd.concat(parts, ignore_index=True)
        d['sc'] = pd.to_numeric(d['score'], errors='coerce').fillna(-np.inf)
        thr = json.loads((root / 'thresholds.json').read_text()).get(m, {}).get('threshold')   # MulRan across sessions
        if thr is not None:
            d['acc'] = d['acc'] & (d['sc'] > thr)
    else:
        fs = UT.frames(bench, m)
        if not fs:
            return None
        d = pd.concat(fs, ignore_index=True)
    d['seq'] = d['seq'].astype(str)
    d['acc0'] = d['est'].notna().to_numpy() & np.isfinite(pd.to_numeric(d['sc'], errors='coerce').to_numpy(float))
    keys = []
    for r in d.to_dict('records'):
        own = bool(r['own'])
        if bench == 'kgl':
            keys.append(('kgl', str(r['map']), False))
        elif bench in ('klc', 'mlc') and own:
            keys.append((bench, r['seq'], True))
        elif bench == 'klc':
            keys.append(('klc', str(r['map']), False))
        elif bench == 'nclt' and not own:
            keys.append(('klc', str(r['map']), False))
        elif bench == 'nclt':
            keys.append(('nclt', str(r['map']), False))
        else:
            keys.append(('mxs', str(r['map']), False))
    d['mkey'] = keys
    return d


def sim_column(d, bench, m, form):
    """Query similarity of the first candidate: the rows' own field (same rows), Scan Context's score, or the native
    re-run (map_threshold.py simrerun), matched by (own, query sequence, frame)."""
    if m == 'sc':
        return pd.to_numeric(d['score'], errors='coerce').to_numpy(float)
    if form == 'same':
        return pd.to_numeric(d['sim'], errors='coerce').to_numpy(float)
    look = {}
    for f in MT.row_files(m, bench):
        p = MT.sim_path(m, f)
        if not p.exists():
            continue
        z = np.load(p)
        name = f.stem
        seq = name.split('_')[0]
        own = (name.endswith('_own') or name.endswith('_lc_main')) and 'ctl' not in name
        for fr, s in zip(z['frame'], z['sim']):
            look[(own, seq, int(fr))] = float(s)
    return np.array([look.get((bool(o), str(s), int(f)), np.nan) for o, s, f in zip(d['own'], d['seq'], d['frame'])])


def decide(d, m, form, var, x):
    """Acceptance by the tail of the map (P <= 1e-3) and by the rank form (share <= 1e-3); score for R100 = -log10 P."""
    n_map = pd.to_numeric(d['n_map'], errors='coerce').to_numpy(float) if 'n_map' in d else np.full(len(d), np.nan)
    acc_t, acc_r, S = np.zeros(len(d), bool), np.zeros(len(d), bool), np.full(len(d), -np.inf)
    by = {}
    for k, key in enumerate(d['mkey']):
        by.setdefault(key, []).append(k)
    for (kind, seq, lc), ks in by.items():
        f = MT.stat_path(form, m, kind, seq)
        if not f.exists():
            raise FileNotFoundError(f)
        z = np.load(f)
        vals = z[f"{'lc' if lc else 'full'}_{var}"]
        ks = np.asarray(ks)
        if lc:
            lim = z['lim']
            groups = {}
            for k in ks:
                groups.setdefault(int(n_map[k]) if np.isfinite(n_map[k]) else 0, []).append(k)
        else:
            groups = {None: list(ks)}
        for n, kk in groups.items():
            pool = vals if n is None else vals[lim <= n]
            pool = pool[np.isfinite(pool)]
            kk = np.asarray(kk)
            if len(pool) < MT.MIN_VIEWS:
                continue
            t = tail(pool, var == 'inl')
            xs = x[kk]
            p = MN.tail_p(xs, t)
            share = np.array([(pool >= v).sum() / len(pool) if np.isfinite(v) else 1.0 for v in xs])
            ok = d['acc0'].to_numpy(bool)[kk] & np.isfinite(xs)
            acc_t[kk] = ok & (p <= MT.EPS)
            acc_r[kk] = ok & (share <= MT.EPS)
            S[kk] = np.where(ok, -np.log10(np.maximum(p, 1e-300)), -np.inf)
    return acc_t, acc_r, S


def counts(d, acc, sc):
    r = MN.test_table(d, acc, sc)
    return dict(b=r['b'], r100_b=r['r100_b'], a=r['a'], r100_a=r['r100_a'])


def main(a):
    import os
    MT.MIN_VIEWS = int(os.environ.get('MT_MINVIEWS', MT.MIN_VIEWS))     # sensitivity runs only (default 20, frozen)
    tag = os.environ.get('MT_TAG', '')
    res = {}
    forms = [('native', m) for m in ('bevplace', 'egonn', 'sc')] + [('same', m) for m in ('bevplace', 'egonn', 'sc')]
    for bench in MT.SETS:
        for ours in ('ours_uf', 'ours_ufa'):
            try:
                d = EU.frame(bench, ours)
                res[f'{bench}/{ours}'] = counts(d, d['acc'].to_numpy(bool), d['sc'].to_numpy(float))
            except Exception as e:                                    # noqa: BLE001
                print(bench, ours, 'no rows', type(e).__name__, str(e)[:120], flush=True)
        for form, m in forms:
            name = m if form == 'native' else f'{m}_same'
            try:
                d = frames(bench, name)
            except Exception as e:                                    # noqa: BLE001
                print(bench, name, 'no rows', type(e).__name__, str(e)[:120], flush=True)
                continue
            if d is None:
                continue
            res[f'{bench}/{name}/dev'] = counts(d, d['acc'].to_numpy(bool), d['sc'].to_numpy(float))
            for var in VARIANTS[m]:
                x = pd.to_numeric(d['score'], errors='coerce').to_numpy(float) if var == 'inl' else \
                    sim_column(d, bench, m, form)
                try:
                    acc_t, acc_r, S = decide(d, m, form, var, x)
                except FileNotFoundError as e:
                    print(bench, name, var, 'no map statistics', e, flush=True)
                    continue
                res[f'{bench}/{name}/{var}_tail'] = counts(d, acc_t, S)
                res[f'{bench}/{name}/{var}_rank'] = counts(d, acc_r, np.where(acc_r, x, -np.inf))
                res[f'{bench}/{name}/{var}_tail']['missing_score'] = int((d['acc0'] & ~np.isfinite(x)).sum())
            print(bench, name, {k.split('/')[-1]: v['b'] for k, v in res.items() if k.startswith(f'{bench}/{name}/')},
                  flush=True)
    MT.OWN.mkdir(parents=True, exist_ok=True)
    (MT.OWN / f'mapthreshold{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    (MT.OWN / f'mapthreshold{tag}.md').write_text(markdown(res))
    print((MT.OWN / f'mapthreshold{tag}.md').read_text(), flush=True)


def cell(r):
    if r is None:
        return '-'
    b = r['b']
    return f"{b['found']:,} / {b['near']:,} / {b['wrong']:,}, c {b['control']:,}"


def markdown(res):
    head = '| Row | ' + ' | '.join(EU.PLAIN[b] for b in MT.SETS) + ' | False answers |'
    out = ['Form (b): found / near / wrong, c = control answers.', '', head, '|---' * (len(MT.SETS) + 2) + '|']

    def line(label, key):
        rs = [res.get(f'{b}/{key}') for b in MT.SETS]
        fa = sum(r['b']['wrong'] + r['b']['control'] for r in rs if r is not None)
        out.append(f'| {label} | ' + ' | '.join(cell(r) for r in rs) + f' | {fa} |')
    line('Ours, single scan (final design, map rule)', 'ours_uf')
    line('Ours, accumulation (ours_ufa, map rule)', 'ours_ufa')
    for form in ('native', 'same'):
        for m in ('bevplace', 'egonn', 'sc'):
            name = m if form == 'native' else f'{m}_same'
            lab = PLAIN[m] + ('' if form == 'native' else ', same scans')
            line(f'{lab}, development threshold', f'{name}/dev')
            for var in VARIANTS[m]:
                line(f'{lab}, map threshold, {VNAME[var]}, tail', f'{name}/{var}_tail')
                line(f'{lab}, map threshold, {VNAME[var]}, rank', f'{name}/{var}_rank')
    return '\n'.join(out) + '\n'
