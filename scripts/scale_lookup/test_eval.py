"""Evaluation of the one run of design D1 on the TEST query sets of the map-size study (docs/scale_lookup.md section 10).

Two decisions on the same runs: (a) the frozen threshold pair of U for the data set (unified_frozen.json, as the study);
(b) rule A of docs/map_null.md section 10 (frozen tail model, level 1e-3 on the count and on the lead, statistics of
the OWN map computed with D1 by the map-only step; never refitted on a joint map). Beside them, copied by code from the
stored result files of the study: U as configured (`ours_u`) and BEVPlace++ (found, ms) at the same steps.
Ground truth: here only. Output: data/work/demos/scale_lookup/test_rerun.json and a markdown table on stdout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402

sys.path.insert(0, str(B.REPO / 'scripts' / 'spires'))
import map_null as MN  # noqa: E402
import mapsize as MZ  # noqa: E402

V = 'member=65536+ccap=4096'
STEPS = ('own', '10', '30', '100', 'x10', 'x30', 'x100')
NULL = {'t_kitti00': B.OUT / 'null' / 't_kitti00_D1.npz', 't_dcc02': B.OUT / 'null' / 't_dcc02_D1.npz',
        't_nclt0204': MN.SRC / 'scale' / 'n0526_ccap4096.npz'}      # NCLT 2012-01-15 own map with D1 (section 10)
N_TIME = 400


def rule_a(qs):
    r = MN.file_rule(np.load(NULL[qs]))
    best, lead = r['best'], r['lead']
    ok = np.isfinite(best)
    tb, tl = MN.tail_model(best[ok]), MN.tail_model(lead[ok])
    return tb, tl, int(ok.sum())


def classify(qs, rows, acc, out_map):
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    lo, hi = z['box'][0] - 500, z['box'][1] + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, answers=int(acc.sum()), positives=int((z['dist'] < 5).sum()),
             pos_answers=0, pos_place=0, pos_pose=0, pos_wrong=0)
    if out_map:
        return c
    for r, ok in zip(rows, acc):
        if not ok:
            continue
        k = idx[r['frame']]
        Tg, pos = z['T'][k], z['dist'][k] < 5
        T = np.asarray(r['est']).reshape(4, 4)
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            if pos:
                c['pos_answers'] += 1
                c['pos_wrong'] += 1
            continue
        te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
        re = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1))))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
        if pos:
            c['pos_answers'] += 1
            c['pos_place'] += int(te <= 5)
            c['pos_pose'] += int(te <= 2 and re <= 5)
            c['pos_wrong'] += int(te > 5)
    return c


def study_rows(qs, step):
    """U as configured and BEVPlace++ of the study at this step: found (or out-of-map answers) and median ms, with the
    study's own decisions (mapsize.cmd_report)."""
    q = B.QSETS[qs]
    study = q['study']
    plan = json.loads((MZ.OUT / 'plan.json').read_text())[f'{study}/all']
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    thr = MZ.thresholds()
    out = {}
    for m in ('ours_u', 'bevplace'):
        f = MZ.OUT / 'runs' / f'{study}_all' / step / f'{m}.jsonl'
        if not f.exists():
            out[m] = None
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        if m == 'ours_u':
            pr = frozen[MZ.U_PAIR[study]]
            for x in rows:
                sc, pk, g = x.get('lm_score'), x.get('lm_pick'), x.get('lm_margin')
                if not (isinstance(sc, list) and pk is not None and g is not None and sc[int(pk)] >= pr['theta']
                        and g >= pr['delta']):
                    x['est'] = None
        else:
            t = thr[study].get(m, {}).get('threshold')
            for x in rows:
                s = x.get('score')
                if t is None or s is None or s <= t:
                    x['est'] = None
        c = MZ.classify(study, rows, plan['own_box'])
        ms = 1e3 * float(np.median([x['wall_s'] for x in rows]))
        if step.startswith('x'):
            out[m] = dict(out_of_map=int(sum(x['est'] is not None for x in rows)), ms=ms)
        else:
            out[m] = dict(found=c['found'], near=c['near'], wrong=c['wrong'], distractor=c['distractor'], ms=ms)
    return out


def main():
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    recs = []
    for qs in ('t_kitti00', 't_dcc02', 't_nclt0204'):
        q = B.QSETS[qs]
        D = B.source(qs)
        own_km = MZ.path_km(D.poses(q['mseq'])[MZ.own_map_frames(q['study'])])
        pair = frozen[q['pair']]
        tb, tl, nviews = rule_a(qs)
        lev = dict(theta=float(MN.level(tb)), delta=float(MN.level(tl)), views=nviews)
        for st in STEPS:
            f = B.OUT / 'runs' / qs / st / f'{B.fname(V)}.jsonl'
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            meta = json.loads(f.with_suffix('.meta.json').read_text())
            s, g, has = MN.sg(rows)
            with np.errstate(all='ignore'):
                S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
            out_map = st.startswith('x')
            km = float(st[1:]) if out_map else own_km + (0.0 if st == 'own' else float(st))
            wall = np.array([r['wall_s'] for r in rows]) * 1e3
            fx = f.with_name(f'{B.fname(V)}_ex.jsonl')                       # timing run: 400 queries, exclusive lock
            lock = 'shared'
            if fx.exists() and not out_map:
                wt = np.array([json.loads(x)['wall_s'] for x in fx.read_text().splitlines() if x.strip()]) * 1e3
                lock = 'exclusive'
            else:
                wt = wall[np.linspace(0, len(rows) - 1, N_TIME).astype(int)]  # 400 queries evenly spread
            cnt = lambda k: float(np.median([r['counts'].get(k, 0) for r in rows]))  # noqa: E731
            ref = study_rows(qs, st)
            for rule, acc in (('pair', has & (s >= pair['theta']) & (g >= pair['delta'])),
                              ('ruleA', has & (S >= 3) & (G >= 3))):
                c = classify(qs, rows, acc, out_map)
                rec = dict(qset=q['study'], data=q['data'], step=st, rule=rule, design='D1', km=round(km, 1),
                           map_triples=int(meta['map']['triples']), queries=len(rows),
                           found=None if out_map else c['found'], near=None if out_map else c['near'],
                           wrong=None if out_map else c['wrong'], distractor=None if out_map else c['distractor'],
                           out_of_map=c['answers'] if out_map else None,
                           positives=c['positives'], pos_place=None if out_map else c['pos_place'],
                           pos_pose=None if out_map else c['pos_pose'], pos_wrong=None if out_map else c['pos_wrong'],
                           ms_median=float(np.median(wt)), ms_p90=float(np.percentile(wt, 90)),
                           ms_median_all=float(np.median(wall)), timing_lock=lock, timing_queries=len(wt),
                           map_tuples_read=cnt('examined'), candidates=cnt('candidates'),
                           levels=dict(theta=pair['theta'], delta=pair['delta']) if rule == 'pair' else lev,
                           U_study=ref['ours_u'], bevplace_study=ref['bevplace'])
                recs.append(rec)
    (B.OUT / 'test_rerun.json').write_text(json.dumps(recs, indent=1))
    print('| query set | step | km | map triples | rule | found / near / wrong / distractor | form 1: place / pose (W) of '
          'positives | out-of-map | ms median / p90 | map tuples read | U (study): found, ms | BEVPlace++ (study): '
          'found, ms |')
    print('|' + '---|' * 12)
    for r in recs:
        fm = '' if r['found'] is None else f"{r['found']} / {r['near']} / {r['wrong']} / {r['distractor']}"
        p1 = '' if r['found'] is None else f"{r['pos_place']} / {r['pos_pose']} ({r['pos_wrong']}) of {r['positives']}"
        u, b = r['U_study'], r['bevplace_study']

        def ref(x):
            if x is None:
                return '-'
            return f"{x['out_of_map']} answers, {x['ms']:.1f}" if 'out_of_map' in x else f"{x['found']}, {x['ms']:.1f}"
        print(f"| {r['qset']} | {r['step']} | {r['km']:.0f} | {r['map_triples'] / 1e6:.1f} M | {r['rule']} | {fm} | {p1} | "
              f"{'' if r['out_of_map'] is None else r['out_of_map']} | {r['ms_median']:.1f} / {r['ms_p90']:.1f} | "
              f"{r['map_tuples_read']:.2g} | {ref(u)} | {ref(b)} |")
    print('\nRule A levels (theta / delta in counts, own-map views):',
          {r['qset']: r['levels'] for r in recs if r['rule'] == 'ruleA' and r['step'] == 'own'})


if __name__ == '__main__':
    main()
