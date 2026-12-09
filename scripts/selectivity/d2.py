"""Design D2 with rule A (docs/tuple_selectivity.md section 4.4; request of the lead, 2026-12-07). Development only.

D2 = U + member room 65,536 + 1.0 m grid (hash radius 0.5) + cell cap 16,384 + shape code <= 24 (option attr_filter,
spread 1; no type test).

  d2.py nullstat --qset k13|n0526     map-only step of rule A on the OWN map with D2 (all views, the 30 m exclusion is
                                      in the rule): the loop of map_null.run_views, with the query codes of each view
                                      computed from the scan of its keyframe at the positions of its map landmarks
  d2.py table                         rule A (own-map statistics of D2, never refitted) and the frozen pair on the runs

Output of nullstat: OUT/null/<qset>_D2.npz (the place_bg format of map_null.run_views).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
sys.path.insert(0, str(C.REPO / 'scripts' / 'lidar_benchmarks'))
import bench as B  # noqa: E402
import map_null as MN  # noqa: E402

V = 'member=65536+ccap=16384+code=24'
ATTR = dict(type=False, code_sum=24, spread=1, banks=36)
# designs of section 4.6 (sub-cell index of scale-lookup, stored descriptors, hash radius 0.8): name -> (K_s, code test)
SUB = 'inplace:fmt=f32,sub=1'
DESIGNS = {'D2': (16384, True, 0.5, None), 'S0': (256, True, 0.8, SUB), 'S1': (256, False, 0.8, SUB), 'S2': (512, False, 0.8, SUB),
           'S3': (512, True, 0.8, SUB), 'S4': (1024, True, 0.8, SUB), 'S5': (2048, True, 0.8, SUB)}


LINK = C.OUT / 'maps' / 'link'
SUBN = 'inplace:fmt=none,sub=1'
DESIGNS.update({'T512': (512, False, 0.8, SUBN), 'T1024': (1024, False, 0.8, SUBN), 'T2048': (2048, False, 0.8, SUBN)})
ORDERS = ('even', 'stabmin', 'stabsum', 'spread', 'objfirst')
for _o in ORDERS:                                   # section 5.1: map-only orders of the sub-cell entries, no code
    for _k in (128, 256):
        DESIGNS[f'O_{_o}_{_k}'] = (_k, False, 0.8, SUB if _o == 'even' else f'{SUB},order={_o}')


def variant_of(design):
    ccap, code, _, _ = DESIGNS[design]
    return f'member=65536+ccap={ccap}' + ('+code=24+ck' if code else '')
NULL = C.OUT / 'null'
# design D1 under rule A, docs/map_null.md section 10 (found at own, 10, 30, 100 km; 0 false answers)
D1 = {'k13': (443, 426, 427, 416), 'n0526': (762, 749, 712, 639)}


def cmd_nullstat(a):
    import place_bg as PB
    from ellipse_recog.landmarks.base import Landmarks
    qs = a.qset
    q = B.QSETS[qs]
    ccap, code, radius, lookup = DESIGNS[a.design]
    out = NULL / f'{qs}_{a.design}.npz'
    if out.exists():
        print(f'{out} exists')
        return
    m = B.method(qs)
    m.m.lmrule['top'] = 50
    m.m.ecfg.hash_radius = radius
    if lookup:
        m.m.params['gpu']['lookup'] = lookup
    wd = B.own_dir(qs)
    if B.MS in wd.parents:
        wd = B.link_dir(wd, m.m.ecfg, m.m._map_select())
    if lookup and 'order=' in lookup:              # the ordered layouts live in the linked folders of this study
        wd = B.link_dir(wd, m.m.ecfg, m.m._map_select(), root=LINK)
    t0 = time.perf_counter()
    m.load(wd)
    be = m.m.backend
    be.member_cap = 65536
    be.opt.update(cell_cap=ccap)
    if code:
        mcode = np.load(C.OUT / 'bench_codes' / f'{qs}_own.npz')['code']
        mtag = m.m.lmap.tag if m.m.lmap.tag is not None else np.zeros(len(be.xm), np.int8)
        att = dict(ATTR, kernel=a.design != 'D2')
        be.set_attr(mtag, mcode, att)
        m.m.attr_filter = att
    else:
        be.attr, m.m.attr_filter = None, None
    D = B.source(qs)
    kf = C.Dm.keyframes(D.poses(q['mseq']), B.map_frames(qs), 2.0)
    z, views = PB.views(wd)
    assert len(views) == len(kf), (len(views), len(kf))
    rows = []
    t1 = time.perf_counter()
    for j, (idx, T) in enumerate(views):
        if len(idx) < 10:
            continue
        x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
        tg = z['tag'][idx].astype(np.int8) if 'tag' in z.files else None
        lm = Landmarks(x.astype(np.float32), z['saliency'][idx].astype(np.float32), z['size'][idx].astype(np.float32),
                       {}, 'objects_topview', 0.0, tg)
        m.m._frame_uid = f'mn_slD2_{wd.parent.name}_{j}'
        if code:
            m.m._set_query_attr(D.scan(q['mseq'], int(kf[j])), lm, {})
        d = m.m._localize_vote(x, lm, {}).debug
        if 'lm_score' not in d:
            continue
        sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
        rows.append(dict(view=j, n=len(idx), pos=T[:3, 3].copy(), score=sc, t=t))
        if j % 500 == 0:
            print(f'view {j}/{len(views)} {time.perf_counter() - t1:.0f} s', flush=True)
    k = 50
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_views=len(views), view=np.array([r['view'] for r in rows], int),
             n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
             score=np.array([np.pad(r['score'], (0, k - len(r['score'])), constant_values=np.nan)
                             for r in rows]).reshape(-1, k),
             t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                         for r in rows]).reshape(-1, k, 3),
             kf=z['keyframes'][:, :3, 3])
    print(f'{qs} {a.design} own map: {len(rows)} views in {time.perf_counter() - t1:.0f} s (load {t1 - t0:.0f} s)', flush=True)


def classify(qs, rows, acc):
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    lo, hi = z['box'][0] - 500, z['box'][1] + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, answers=int(acc.sum()))
    for r, ok in zip(rows, acc):
        if not ok:
            continue
        k = idx[r['frame']]
        Tg = z['T'][k]
        T = np.asarray(r['est']).reshape(4, 4)
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            continue
        te = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
        re = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1))))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
    return c


def cmd_table(a):
    frozen = json.loads((B.Dm.OUT / 'unified_frozen.json').read_text())
    print('| query set | step | decision | found / near / wrong / distractor | out-of-map answers | D1, rule A (map_null.md 10) |')
    print('|---|---|---|---|---|---|')
    recs = []
    for qs in ('k13', 'n0526'):
        nf = NULL / f'{qs}_{a.design}.npz'
        if not nf.exists():
            continue
        r = MN.file_rule(np.load(nf))
        ok = np.isfinite(r['best'])
        tb, tl = MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])
        lev = (float(MN.level(tb)), float(MN.level(tl)))
        pair = frozen[B.QSETS[qs]['pair']]
        print(f'| {qs} | levels | rule A theta / delta (counts) | {lev[0]:.1f} / {lev[1]:.1f} ({int(ok.sum())} views) | | |')
        for i, st in enumerate(('own', '10', '30', '100', 'x100')):
            vv, tg = (V, '_g05') if a.design == 'D2' else (variant_of(a.design), '_s')
            f = C.OUT / 'sl_runs' / qs / st / f'{B.fname(vv)}{tg}.jsonl'
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            s, g, has = MN.sg(rows)
            with np.errstate(all='ignore'):
                S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
            for rule, acc in (('frozen pair', has & (s >= pair['theta']) & (g >= pair['delta'])),
                              ('rule A', has & (S >= 3) & (G >= 3))):
                out_map = st.startswith('x')
                c = classify(qs, rows, acc) if not out_map else dict(answers=int(acc.sum()))
                d1 = D1[qs][i] if (rule == 'rule A' and i < 4) else ''
                cells = '- | ' + str(c['answers']) if out_map else \
                    f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']} | -"
                print(f'| {qs} | {st} | {rule} | {cells} | {d1} |')
                recs.append(dict(qset=qs, step=st, rule=rule, **c))
    (C.OUT / f'{a.design.lower()}_table.json').write_text(json.dumps(recs, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('nullstat')
    p.add_argument('--qset', required=True)
    p.add_argument('--design', default='D2')
    p = sp.add_parser('table')
    p.add_argument('--design', default='D2')
    a = ap.parse_args()
    {'nullstat': cmd_nullstat, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
