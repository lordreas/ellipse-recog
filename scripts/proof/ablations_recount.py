"""Group A of docs/proof/ablations_final.md: recounts from stored development rows (processor only, no engine run).

  ablations_recount.py run     all recounts -> data/work/ablations_final/recount.json and printed markdown tables

Rows: the development row groups of scripts/proof/f_from_map.py (Road Trip city route and short road, single scan and
accumulated A; KITTI loop closure dev; MulRan Riverside03 loop closure and against Riverside01; NCLT 2012-05-26 and
2012-08-20 against 2012-01-15), read through its own functions (the same filters: development sets only). Every
variant recomputes S, G, O, F and Fc from the stored raw values (s, g, o) and the stored map views; the base variant
must give the counts of f_from_map.md 4.1, variant V3 (single scan 37,730 / 958 / 2 / 2 / 0; accumulated 26,556 / 12 /
0 / 0 / 0).

Variants (fixed before any count of this script was read):
  final          S >= 3, G >= 3, Fc >= 3 (the design)
  no_S, no_G, no_Fc   the decision with one test removed, the other two kept
  floor_off      tail scale without the lower limit 0.25 (every tail of every map)
  m0_off         a tail with no view above its 90 % value takes the floor 0.25 and m = 1 instead of sigma = 1, m = 1
  exp_tail       plug-in exponential tail in place of the predictive Lomax tail (all four tails)
  eps_1e-2, eps_3e-3, eps_3e-4   one level for all three tests other than 1e-3
  F_ge_3         third test F >= 3 without the calibration (f_from_map V1)
  pooled         one set of tails for all development maps (views of all maps pooled), not per map
  engine         the tails of the engine (map_statistics.tail_model; from 2026-12-31 without the floor, the case
                 m = 0 and the 20-view minimum: docs/proof/removals_final.md); must equal final on every row
Further: the 20-view minimum (loop-closure block maps with fewer than 20 views: queries and their answers with the
minimum switched off) and per-map activity of the small tail rules (floor binds, m = 0).
Evaluation side only; nothing here reaches a method's localize.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'proof'))
import f_from_map as FM  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402

OUT = Path(os.environ.get('ABLATIONS_OUT', ROOT / 'data' / 'work' / 'ablations_final'))
L3 = 3.0


# ---- tail model with switches -----------------------------------------------------------------------------------------
def tail(smp, floor=0.25, m0='design', q=0.9):
    """map_statistics.tail_model with switches: floor (lower limit of sigma; 0 = none), m0 ('design': sigma = 1, m = 1
    when no sample is above u; 'floor': sigma = floor (0.25), m = 1). Also returns the raw mean excess."""
    smp = np.sort(smp[np.isfinite(smp)])
    u = float(np.quantile(smp, q))
    ex = smp[smp > u] - u
    raw = float(ex.mean()) if len(ex) else np.nan
    if len(ex):
        sg = max(raw, floor) if floor else raw
    else:
        sg = 1.0 if m0 == 'design' else 0.25
    return dict(u=u, sigma=sg, m=max(len(ex), 1), q=q, smp=smp, raw=raw, m_raw=len(ex))


def tp(x, t, kind):
    return MS.tail_p(x, t, kind)


class Stat:
    """Tails of one map (count b, lead l, object count o, F of the views) under one option set."""

    def __init__(self, v, floor=0.25, m0='design', kind='lomax', engine=False):
        self.kind = kind
        f = dict(floor=floor, m0=m0)
        fit = (lambda x: MS.tail_model(x)) if engine else (lambda x: tail(x, **f))  # noqa: E731
        self.tb, self.tl, self.to = fit(v[:, 0]), fit(v[:, 1]), fit(v[:, 2])
        Sv = -np.log10(tp(v[:, 0], self.tb, kind))
        Ov = -np.log10(tp(v[:, 2], self.to, kind))
        self.tF = fit(MS.fisher(Sv, Ov))
        self.V = len(v)

    def all(self, s, g, o):
        k = self.kind
        S = -np.log10(tp(s, self.tb, k))
        G = -np.log10(tp(g, self.tl, k))
        O = -np.log10(tp(np.where(np.isfinite(o), o, -np.inf), self.to, k))
        F = MS.fisher(S, O)
        Fc = -np.log10(tp(F, self.tF, k))
        return S, G, O, F, Fc


OPTS = {'final': {}, 'floor_off': dict(floor=0.0), 'm0_off': dict(m0='floor'), 'exp_tail': dict(kind='exp'),
        'engine': dict(engine=True)}


def rows_values(g, opt, pooled=None):
    """S, G, O, F, Fc of every row of group g under the option set (maps from the row's MapStat views)."""
    n = len(g['acc2'])
    out = np.full((5, n), np.nan)
    cache = g.setdefault('_c', {})
    by = {}
    for i, m in enumerate(g['maps']):
        if m is not None:
            by.setdefault(m.name, (m, []))[1].append(i)
    for name, (m, idx) in by.items():
        key = (name, opt, pooled is not None)
        if key not in cache:
            cache[key] = pooled if pooled is not None else Stat(m.v, **OPTS[opt])
        idx = np.array(idx)
        r = g['raw'][idx]
        out[:, idx] = np.array(cache[key].all(r[:, 0], r[:, 1], r[:, 2]))
    return out


def tally(g, a):
    own, lab = g['own'], g['lab']
    return dict(found=int((a & own & (lab == 'found')).sum()), near=int((a & own & (lab == 'near')).sum()),
                wrong=int((a & own & (lab == 'wrong')).sum()), control=int((a & ~own).sum()),
                refused=int((own & ~a).sum()))


def decisions(g, vals):
    S, G, O, F, Fc = vals
    est = np.isfinite(g['raw'][:, 0]) & np.array([m is not None for m in g['maps']])
    p = lambda x, lv=L3: np.nan_to_num(x, nan=-np.inf) >= lv - 1e-12  # noqa: E731
    nostat = est & ~np.isfinite(g['raw'][:, 2])             # no object count stored for this row
    d = dict(final=est & p(S) & p(G) & p(Fc), no_S=est & p(G) & p(Fc), no_G=est & p(S) & p(Fc), no_Fc=est & p(S) & p(G),
             F_ge_3=est & p(S) & p(G) & p(F))
    for e in (1e-2, 3e-3, 3e-4):
        lv = -np.log10(e)
        d[f'eps_{e:.0e}'] = est & p(S, lv) & p(G, lv) & p(Fc, lv)
    # rows that a variant would answer but whose object count is not stored (O = 0 then): counted separately
    miss = {k: int((a & nostat).sum()) for k, a in d.items()}
    return d, miss


def pooled_stat(groups):
    """One Stat from the views of all development maps: every distinct single-scan map and, per loop-closure sequence,
    its last block map (which holds all views of the earlier blocks)."""
    seen, last = {}, {}
    for g in groups:
        if 'accumulated' in g['name']:
            continue
        for m in g['maps']:
            if m is None or m.name in seen:
                continue
            parts = m.name.split()
            if len(parts) == 3 and parts[2].startswith('b'):
                k = f'{parts[0]} {parts[1]}'
                if k not in last or m.name > last[k].name:
                    last[k] = m
            else:
                seen[m.name] = m
    maps = list(seen.values()) + list(last.values())
    return Stat(np.vstack([m.v for m in maps])), [m.name for m in maps]


def activity(groups):
    """Per map (single scan and accumulated maps of the rows): is the floor active (raw mean excess < 0.25) or m = 0,
    for each of the four tails."""
    out, done = [], set()
    for g in groups:
        for m in g['maps']:
            if m is None or m.name in done:
                continue
            done.add(m.name)
            s = Stat(m.v)
            rec = dict(map=m.name, V=m.V)
            for k, t in (('b', s.tb), ('l', s.tl), ('o', s.to), ('F', s.tF)):
                rec[f'{k}_raw_sigma'] = t['raw']
                rec[f'{k}_floor'] = bool(t['m_raw'] > 0 and t['raw'] < 0.25)
                rec[f'{k}_m0'] = bool(t['m_raw'] == 0)
            out.append(rec)
    return out


def min_views_rows():
    """Queries of the loop-closure block maps with fewer than 20 views (skipped by f_from_map, no answer by the design):
    decision with the minimum switched off."""
    d = pd.read_pickle(FM.AUD / 'dev.pkl')
    res = []
    for st, data, seqs in (('dev_kitti', 'kitti', FM.DEV_KITTI), ('dev_mulran_lc', 'mulran', FM.DEV_MULRAN_LC)):
        x = d[(d['set'] == st) & (d['row'] == 'ours_uf')].reset_index(drop=True)
        for seq in seqs:
            root = FM.OBJ / 'lc' / data / seq
            blk = {int(p.name.split('_b')[-1][:3]): p for p in sorted(root.glob('*_views.npz'))}
            for qf in sorted(root.glob('q_b*.npy')):
                b = int(qf.stem[3:])
                paths = [p for k, p in blk.items() if k <= b]
                v = FM.views_of(paths)
                if len(v) >= 20:          # the 20-view minimum of the design until 2026-12-31
                    continue
                q = np.load(qf)
                oo = dict(zip(q[:, 0].astype(int), q[:, 6]))
                sel = x[(x['seq'] == seq) & x['own'] & x['frame'].isin(list(oo))]
                rec = dict(set=st, seq=seq, block=b, views=len(v), queries=len(sel), answered=0, found=0, near=0,
                           wrong=0, est=int(np.isfinite(sel['s'].to_numpy(float)).sum()))
                if len(v) >= 1 and len(sel):
                    try:
                        s = Stat(v)
                    except Exception as e:            # noqa: BLE001  (a tail without finite samples)
                        rec['error'] = str(e)
                        res.append(rec)
                        continue
                    o = np.array([oo[int(f)] for f in sel['frame']])
                    S, G, O, F, Fc = s.all(sel['s'].to_numpy(float), sel['g'].to_numpy(float), o)
                    a = np.isfinite(sel['s'].to_numpy(float)) & (S >= L3) & (G >= L3) & (np.nan_to_num(Fc, nan=-9) >= L3)
                    lab = sel['lab_dev'].map({'true': 'found'}).fillna(sel['lab_dev']).to_numpy(object)
                    rec.update(answered=int(a.sum()), found=int((a & (lab == 'found')).sum()),
                               near=int((a & (lab == 'near')).sum()), wrong=int((a & (lab == 'wrong')).sum()))
                res.append(rec)
    return res


def cmd_run():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    groups = FM.rt_groups(checks) + FM.car_dev_groups(checks)
    pooled, pooled_maps = pooled_stat(groups)
    res = []
    for g in groups:
        rec = dict(name=g['name'], n_own=int(g['own'].sum()), n_control=int((~g['own']).sum()), variants={},
                   missing_o={})
        base = None
        for opt in OPTS:
            vals = rows_values(g, opt)
            dec, miss = decisions(g, vals)
            if opt == 'final':
                base = dec['final']
                for k, a in dec.items():
                    rec['variants'][k] = tally(g, a)
                    rec['missing_o'][k] = miss[k]
                    rec['variants'][k]['changed'] = int((a != base).sum())
            else:
                rec['variants'][opt] = tally(g, dec['final'])
                rec['variants'][opt]['changed'] = int((dec['final'] != base).sum())
        if 'accumulated' not in g['name']:
            dec, _ = decisions(g, rows_values(g, 'final', pooled=pooled))
            rec['variants']['pooled'] = tally(g, dec['final'])
            rec['variants']['pooled']['changed'] = int((dec['final'] != base).sum())
        # check against the stored V3 decision of f_from_map: S, G from the stored columns
        st = FM.decide(g['acc2'], g['S'], g['G'], g['O'], g['F'],
                       np.array([m.Fc(np.array([f]))[0] if m is not None else -np.inf for m, f in zip(g['maps'], g['F'])]))
        rec['check_v3_equal'] = bool(np.array_equal(st['V3'], base))
        rec['check_v3_differ'] = int((st['V3'] != base).sum())
        res.append(rec)
    act = activity(groups)
    mv = min_views_rows()
    out = dict(checks=checks, groups=res, activity=act, min_views=mv, pooled_maps=pooled_maps)
    (OUT / 'recount.json').write_text(json.dumps(out, indent=1, default=float))
    report(out)


def report(out):
    res = out['groups']
    print('## check: base variant equals f_from_map V3 per group\n')
    for r in res:
        print(f"- {r['name']}: equal {r['check_v3_equal']} (rows differ {r['check_v3_differ']})")
    keys = list(res[0]['variants'])
    for row in ('single', 'accumulated'):
        print(f'\n## totals, {row}: TP / FP within 15 m / W / control answers (changed rows against final)\n')
        print('| variant | TP | FP near | W | control | changed | TP change % | rows without o answered |')
        print('|---|---|---|---|---|---|---|---|')
        base = None
        for k in keys:
            gs = [r for r in res if row in r['name'] and k in r['variants']]
            if not gs:
                continue
            t = {c: sum(r['variants'][k][c] for r in gs) for c in ('found', 'near', 'wrong', 'control', 'changed')}
            mo = sum(r['missing_o'].get(k, 0) for r in gs)
            if base is None:
                base = t['found']
            print(f"| {k} | {t['found']} | {t['near']} | {t['wrong']} | {t['control']} | {t['changed']} | "
                  f"{100 * (t['found'] - base) / base:+.2f} | {mo} |")
    print('\n## per group: TP / FP near / W / control; TP change % against final\n')
    print('| group | ' + ' | '.join(keys) + ' |')
    print('|---|' + '---|' * len(keys))
    for r in res:
        b = r['variants']['final']['found']
        cells = []
        for k in keys:
            c = r['variants'].get(k)
            cells.append('-' if c is None else f"{c['found']} / {c['near']} / {c['wrong']} / {c['control']} "
                         f"({100 * (c['found'] - b) / max(b, 1):+.1f} %)")
        print(f"| {r['name']} | " + ' | '.join(cells) + ' |')
    act = out['activity']
    print(f'\n## activity of the tail rules over {len(act)} maps\n')
    for k in ('b', 'l', 'o', 'F'):
        fl = [a['map'] for a in act if a[f'{k}_floor']]
        m0 = [a['map'] for a in act if a[f'{k}_m0']]
        print(f'- tail {k}: floor active on {len(fl)} maps {fl[:6]}; m = 0 on {len(m0)} maps {m0[:6]}')
    print(f"- views per map: min {min(a['V'] for a in act)}")
    print('\n## 20-view minimum: block maps below it\n')
    for r in out['min_views']:
        print(r)


if __name__ == '__main__':
    {'run': cmd_run}[sys.argv[1]]()
