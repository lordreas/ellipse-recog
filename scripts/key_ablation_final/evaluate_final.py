"""Evaluation of the key ablation with the final design (docs/key_ablation_final.md). Ground truth is read here only.

Decision of every row (the final design with the calibrated third test; reference: ``MapStat`` / ``decide`` V3 of
scripts/proof/f_from_map.py on branch exp/f-from-map): answer iff S >= 3, G >= 3 and Fc >= 3, where S, G, O come from
the tail models of the count b, lead l and object count o of the own map's views at their wrong pick (map-only step of
the same key), F = fisher(S, O) and Fc = -log10 P_F(F) under the same tail model fitted to F of the views. Rule A:
the joint maps (100, x100) use the statistics of the own map. Applied offline to the stored rows (the engine branch
feat/f-calibrated was not ready).

  evaluate_final.py            -> <KA_BIG>/eval_final.json, printed tables
  evaluate_final.py --ref      -> reference check: engine rows against the key-3 rows of the ablation path
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'key_ablation'))
import common as C  # noqa: E402

from ellipse_recog.core import map_statistics as MS  # noqa: E402

L3 = -math.log10(MS.EPS)
STEPS = {'k13': ('own', '100', 'x100'), 'n0526': ('own', '100', 'x100'), 'r03': ('own',)}


class MapStat:
    """The three tail models of one map and the tail model of F over its views (f_from_map.MapStat, V3)."""

    def __init__(self, z):
        d = {k: z[k] for k in z.files}
        v = MS.view_statistics(d)
        ok = np.isfinite(v['best'])
        b, l, o = v['best'][ok], v['lead'][ok], v['obj'][ok]
        if not np.isfinite(o).all():
            raise ValueError('view without an object count')
        self.V = int(ok.sum())
        self.tb, self.tl, self.to = MS.tail_model(b), MS.tail_model(l), MS.tail_model(o)
        Sv = -np.log10(MS.tail_p(b, self.tb))
        Ov = -np.log10(MS.tail_p(o, self.to))
        self.Gv = -np.log10(MS.tail_p(l, self.tl))
        self.Sv, self.Ov = Sv, Ov
        self.Fv = MS.fisher(Sv, Ov)
        self.tF = MS.tail_model(self.Fv)
        self.levelF = float(MS.level(self.tF, MS.EPS))
        self.theta, self.delta = float(MS.level(self.tb)), float(MS.level(self.tl))

    def scores(self, s, g, o):
        S = -np.log10(MS.tail_p(s, self.tb))
        G = -np.log10(MS.tail_p(g, self.tl))
        O = -np.log10(MS.tail_p(np.where(np.isfinite(o), o, -np.inf), self.to))
        F = MS.fisher(S, O)
        Fc = -np.log10(MS.tail_p(F, self.tF))
        return S, G, O, F, Fc

    def views_pass(self):
        Fcv = -np.log10(MS.tail_p(self.Fv, self.tF))
        b = (self.Sv >= L3) & (self.Gv >= L3)
        return int(b.sum()), int((b & (Fcv >= L3)).sum())


def sgo(rows):
    s, g, o, has = [], [], [], []
    for r in rows:
        ok = r.get('est') is not None and r.get('lm_pick') is not None
        has.append(ok)
        if ok:
            p = int(r['lm_pick'])
            s.append(float(r['lm_score'][p]))
            g.append(float(r['lm_margin']))
            o.append(float(r['lm_obj'][p]) if r.get('lm_obj') is not None else np.nan)
        else:
            s.append(-np.inf), g.append(-np.inf), o.append(np.nan)
    return np.array(s), np.array(g), np.array(o), np.array(has)


def labels(qs, rows):
    """found (2 m, 5 deg) / near / wrong (> 15 m) of every row with a pose (evaluation)."""
    T, _ = C.truth(qs)
    out, terr = [], []
    for k, r in enumerate(rows):
        if r.get('est') is None:
            out.append(None), terr.append(np.nan)
            continue
        E = np.asarray(r['est']).reshape(4, 4)
        te = float(np.linalg.norm(E[:3, 3] - T[k][:3, 3]))
        re = math.degrees(math.acos(np.clip((np.trace(E[:3, :3].T @ T[k][:3, :3]) - 1) / 2, -1, 1)))
        out.append('found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near')
        terr.append(te)
    return np.array(out, object), np.array(terr)


def read_rows(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]


def evaluate(qs, variant, oracle=None):
    nf = C.BIG / 'null' / f'{qs}_{variant}.npz'
    if not nf.exists():
        return []
    ms = MapStat(np.load(nf))
    pv2, pv3 = ms.views_pass()
    out = []
    for step in STEPS[qs]:
        f = C.BIG / 'runs' / qs / step / f'{variant}.jsonl'
        if not f.exists():
            continue
        rows = read_rows(f)
        meta = json.loads(f.with_suffix('.meta.json').read_text())
        s, g, o, has = sgo(rows)
        S, G, O, F, Fc = ms.scores(s, g, o)
        a2 = has & (S >= L3 - 1e-12) & (G >= L3 - 1e-12)
        if np.any(a2 & ~np.isfinite(o)):
            raise ValueError(f'{qs} {step} {variant}: answer without object count')
        a3 = a2 & (Fc >= L3 - 1e-12)
        cand = np.array([r['counts'].get('candidates', 0) for r in rows], float)
        prob = np.array([r['counts'].get('probes', 0) for r in rows], float)
        per = np.where(prob > 0, cand / np.maximum(prob, 1), np.nan)
        bits = math.log2(meta['map_tuples'] / np.nanmedian(per)) if np.nanmedian(per) > 0 else float('nan')
        rec = dict(qset=qs, step=step, variant=variant, key=variant.split('_')[0], n=len(rows),
                   ms_med=1e3 * float(np.median([r['wall_s'] for r in rows])),
                   cand_med=float(np.median(cand)), bits=bits, table_mb=meta['table_bytes'] / 1e6,
                   map_tuples=meta['map_tuples'], gpu_peak_gb=meta.get('gpu_peak_gb'),
                   theta=ms.theta, delta=ms.delta, levelF=ms.levelF, views=ms.V, views_pass2=pv2, views_pass3=pv3,
                   right_cand_med=float(np.median([r['right']['cand'] for r in rows])) if 'right' in rows[0] else None,
                   oracle_in_table=oracle)
        if step.startswith('x'):
            rec.update(control2=int(a2.sum()), control3=int(a3.sum()))
        else:
            lab, terr = labels(qs, rows)
            for nm, acc in (('2', a2), ('3', a3)):
                rec[f'found{nm}'] = int((acc & (lab == 'found')).sum())
                rec[f'near{nm}'] = int((acc & (lab == 'near')).sum())
                rec[f'wrong{nm}'] = int((acc & (lab == 'wrong')).sum())
                rec[f'fp{nm}'] = rec[f'near{nm}'] + rec[f'wrong{nm}']
        out.append(rec)
    return out


def oracle_of(qs, variant):
    for root in (C.SMALL / 'oracle', C.MAIN / 'data' / 'work' / 'key_ablation' / 'oracle'):
        f = root / f'{qs}_{variant}.json'
        if f.exists():
            return json.loads(f.read_text())['share_in_table']
    return None


def cmd_ref():
    """Engine rows (engine_ref.py) against the key-3 rows of the ablation path (tri5_t8_r0.8_c256), and the map-only
    statistics of both."""
    rep = []
    for qs, steps in STEPS.items():
        ne = C.BIG / 'engine' / f'null_{qs}.npz'
        na = C.BIG / 'null' / f'{qs}_tri5_t8_r0.8_c256.npz'
        me = ma = None
        if ne.exists() and na.exists():
            me, ma = MapStat(np.load(ne)), MapStat(np.load(na))
            ve, va = MS.view_statistics(dict(np.load(ne))), MS.view_statistics(dict(np.load(na)))
            same = len(ve['best']) == len(va['best'])
            rep.append(dict(qset=qs, what='map-only', views=(me.V, ma.V),
                            b_diff=float(np.nanmax(np.abs(ve['best'] - va['best']))) if same else None,
                            l_diff=float(np.nanmax(np.abs(ve['lead'] - va['lead']))) if same else None,
                            o_diff=float(np.nanmax(np.abs(ve['obj'] - va['obj']))) if same else None,
                            views_b_differ=int((np.abs(ve['best'] - va['best']) > 1e-9).sum()) if same else None,
                            theta=(me.theta, ma.theta), delta=(me.delta, ma.delta), levelF=(me.levelF, ma.levelF)))
        for step in steps:
            fe = C.BIG / 'engine' / f'{qs}_{step}.jsonl'
            fa = C.BIG / 'runs' / qs / step / 'tri5_t8_r0.8_c256.jsonl'
            if not (fe.exists() and fa.exists()):
                continue
            E = {r['frame']: r for r in read_rows(fe)}
            A = read_rows(fa)
            d = dict(qset=qs, step=step, n=0, pose_presence=0, pose_1mm=0, pose_max=0.0, score=0, score_max=0.0,
                     pick=0, lead_max=0.0, obj=0, obj_max=0.0, decision_same_stats=0, decision_own_stats=0)
            bad = []
            for r in A:
                e = E[r['frame']]
                d['n'] += 1
                if (e['est'] is None) != (r['est'] is None):
                    d['pose_presence'] += 1
                    bad.append(r['frame'])
                    continue
                if e['est'] is None:
                    continue
                pd_ = float(np.abs(np.asarray(e['est']) - np.asarray(r['est'])).max())
                d['pose_max'] = max(d['pose_max'], pd_)
                d['pose_1mm'] += int(pd_ > 1e-3)
                sd = float(np.abs(np.asarray(e['lm_score']) - np.asarray(r['lm_score'])).max()) \
                    if len(e['lm_score']) == len(r['lm_score']) else np.inf
                d['score'] += int(sd > 1e-9)
                d['score_max'] = max(d['score_max'], sd)
                d['pick'] += int(e['lm_pick'] != r['lm_pick'])
                d['lead_max'] = max(d['lead_max'], abs(e['lm_margin'] - r['lm_margin']))
                od = float(np.abs(np.asarray(e['lm_obj']) - np.asarray(r['lm_obj'])).max()) \
                    if len(e['lm_obj']) == len(r['lm_obj']) else np.inf
                d['obj'] += int(od > 1e-9)
                d['obj_max'] = max(d['obj_max'], od)
                if sd > 1e-9 or e['lm_pick'] != r['lm_pick'] or pd_ > 1e-3:
                    bad.append(r['frame'])
            if me is not None:
                ER = [E[r['frame']] for r in A]
                for nm, stat_e, stat_a in (('decision_same_stats', ma, ma), ('decision_own_stats', me, ma)):
                    se, ge, oe, he = sgo(ER)
                    sa, ga, oa, ha = sgo(A)
                    Se, Ge, _, _, Fce = stat_e.scores(se, ge, oe)
                    Sa, Ga, _, _, Fca = stat_a.scores(sa, ga, oa)
                    de = he & (Se >= L3) & (Ge >= L3) & (Fce >= L3)
                    da = ha & (Sa >= L3) & (Ga >= L3) & (Fca >= L3)
                    d[nm] = int((de != da).sum())
                    d[nm.replace('decision', 'answers')] = (int(de.sum()), int(da.sum()))
            d['bad'] = bad[:20]
            rep.append(d)
    return rep


NAMES = {'pair': '1 pair (L, dz)', 'tri3': '2 triple, 3 numbers', 'tri5': '3 triple, 5 numbers (design)',
         'sides': '4 sorted sides (STD)', 'quad': '5 quad, 8 numbers', 'astro4': '6a astrometry quad, 4 numbers',
         'astro5': '6b astrometry quad + span, 5 numbers'}
COLS = [('k13', 'own'), ('k13', '100'), ('k13', 'x100'), ('n0526', 'own'), ('n0526', '100'), ('n0526', 'x100'),
        ('r03', 'own')]


def tables_md(res):
    """Main table (TP / FP (wrong place) per set and map, control answers) and the table of the mechanics."""
    by = {(r['key'], r['qset'], r['step']): r for r in res}
    keys = [k for k in NAMES if any(kk == k for kk, _, _ in by)]
    L = ['| key | ' + ' | '.join(f'{q} {s}' for q, s in COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for k in keys:
        cells = []
        for q, s in COLS:
            r = by.get((k, q, s))
            if r is None:
                cells.append('-')
            elif s.startswith('x'):
                cells.append(f"{r['control3']}")
            else:
                cells.append(f"{r['found3']} / {r['fp3']} ({r['wrong3']})")
        L.append(f'| {NAMES[k]} | ' + ' | '.join(cells) + ' |')
    L += ['', '| key | set | map | candidates per query (median) | bits per lookup | true tuples in the table | '
          'right candidates (median) | ms per query (median) | table MB | map tuples (M) | two tests: TP / FP / control |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for k in keys:
        for q, s in COLS:
            r = by.get((k, q, s))
            if r is None:
                continue
            o = r['oracle_in_table']
            rc = '-' if r['right_cand_med'] is None else f"{r['right_cand_med']:.0f}"
            two = f"{r['control2']}" if s.startswith('x') else f"{r['found2']} / {r['fp2']}"
            L.append(f"| {NAMES[k]} | {q} | {s} | {r['cand_med']:.0f} | {r['bits']:.1f} | "
                     f"{'-' if o is None or s != 'own' else f'{o:.3f}'} | "
                     f"{rc} | {r['ms_med']:.0f} | "
                     f"{r['table_mb']:.0f} | {r['map_tuples'] / 1e6:.2f} | {two} |")
    L += ['', '| key | set | views | theta | delta | level of F | views passing S, G / and Fc |', '|---|---|---|---|---|---|---|']
    for k in keys:
        for q in ('k13', 'n0526', 'r03'):
            r = by.get((k, q, 'own'))
            if r is not None:
                L.append(f"| {NAMES[k]} | {q} | {r['views']} | {r['theta']:.1f} | {r['delta']:.1f} | {r['levelF']:.2f} | "
                         f"{r['views_pass2']} / {r['views_pass3']} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='store_true')
    ap.add_argument('--variants', default='pair_t8_r0.8_c256,tri3_t8_r0.8_c256,tri5_t8_r0.8_c256,sides_t8_r0.8_c256,'
                                          'quad_t8_r0.8_c256,astro4_t8_r0.8_c256,astro5_t8_r0.8_c256')
    a = ap.parse_args()
    if a.ref:
        rep = cmd_ref()
        (C.BIG / 'ref_check.json').write_text(json.dumps(rep, indent=1))
        for r in rep:
            print(json.dumps(r))
        return
    res = []
    for v in a.variants.split(','):
        for qs in STEPS:
            res += evaluate(qs, v, oracle_of(qs, v))
    (C.BIG / 'eval_final.json').write_text(json.dumps(res, indent=1))
    (C.BIG / 'tables_final.md').write_text(tables_md(res))
    print(tables_md(res))
    print('| set | map | key | found | FP (near / wrong) | control | 2 tests: found / FP / control | cand med | bits | '
          'ms | MB | in table | views pass |')
    print('|' + '---|' * 13)
    for r in res:
        if r['step'].startswith('x'):
            c = f"- | - | {r['control3']} | {r['control2']} control"
        else:
            c = f"{r['found3']} | {r['fp3']} ({r['near3']} / {r['wrong3']}) | - | {r['found2']} / {r['fp2']}"
        print(f"| {r['qset']} | {r['step']} | {r['key']} | {c} | {r['cand_med']:.0f} | {r['bits']:.1f} | "
              f"{r['ms_med']:.0f} | {r['table_mb']:.0f} | {r['oracle_in_table']} | {r['views_pass2']}/{r['views_pass3']} |")


if __name__ == '__main__':
    main()
