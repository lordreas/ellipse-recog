"""Task 4 of docs/tuple_selectivity.md: the option ``attr_filter`` on a development size bench.

  bench4.py maps                                   joint maps: own KITTI 13 map + distractor parts of 10 / 30 / 100 km
  bench4.py run --step own|10|30|100 --variant base|type|code|typecode [--every 2]
  bench4.py table

Queries: KITTI 13 frames 1000 and later with a map keyframe within 5 m (every ``every``-th), against the U map of KITTI
13 frames 0-899 (development; docs/tuple_selectivity.md section 2) and the distractor parts of the map-size study
(``ours_u_kitti00_all_x<km>``: map content only, KITTI values, no KITTI sequence). The own map is moved by G (40 km
from the distractor parts) and the true poses with it. Method: U (``ours_u_car``), decision test2 with the frozen KITTI
pair (theta 41.75, delta 25; data/work/demos/lidar_benchmarks/unified_frozen.json) applied to the stored score and
lead. Found = within 2 m and 5 deg; wrong = beyond 15 m; near = the rest of the answers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BD = C.OUT / 'bench'
G = np.eye(4)
G[:3, 3] = [-40000.0, -40000.0, 0.0]
THETA, DELTA = 41.75, 25.0
VARIANTS = {
    'base': None,
    'type': dict(type=True, code_sum=-1),
    'code': dict(type=False, code_sum=18),
    'typecode': dict(type=True, code_sum=18),
}


def step_dir(step):
    return BD / f'k13_{step}' / 'map'


def cmd_maps(a):
    sys.path.insert(0, str(C.REPO / 'scripts' / 'mapsize'))
    import mapsize as Ms
    import lc as L
    from ellipse_recog.landmarks.map import LandmarkMap
    m = L.unified('ours_u', 'kitti')
    ecfg, sel = m.m.ecfg, m.m._map_select()
    own = C.map_dir('kitti13')
    own_codes = np.load(C.OUT / 'pairs' / 'kitti13_map.npz')
    plan = json.loads((C.MAPSIZE / 'plan.json').read_text())['kitti00/all']
    for step in ('own', '10', '30', '100'):
        sw = step_dir(step)
        blocks = [(own, G)]
        codes = [own_codes['code']]
        tags = [own_codes['tag']]
        if step != 'own':
            xwd = C.MAPSIZE / 'maps' / 'ours_u' / f'ours_u_kitti00_all_x{step}' / 'map'
            blocks.append((xwd, np.eye(4)))
            for p in plan['steps'][step]:
                kf = Ms.part_frames(p)
                folder = Ms.uname('ours_u_kitti', Ms.part_name(p, kf))
                z = np.load(C.OUT / 'map_attrs' / f'{folder}.npz')
                codes.append(z['code'])
                tags.append(z['tag'])
        if not (sw / '.built').exists():
            sw.mkdir(parents=True, exist_ok=True)
            Ms.union(blocks, sw, ecfg, sel)
            (sw / '.built').write_text('ok')
        lm = LandmarkMap.load(sw / 'landmarks.npz')
        code, tag = np.concatenate(codes), np.concatenate(tags)
        assert len(code) == len(lm.xyz), (len(code), len(lm.xyz))
        assert np.array_equal(tag, lm.tag), 'part order differs from the joint map'
        np.savez(sw.parent / 'map_codes.npz', code=code)
        print(step, len(lm.xyz), f'codes non-zero {np.mean(code > 0):.2f}', flush=True)


def method(variant):
    from ellipse_recog.api import make_method
    p = dict(tomllib.loads((C.REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml').read_text())['methods']['ours_u_car'])
    return p, make_method


def cmd_run(a):
    import torch
    from ellipse_recog.api import make_method
    out = BD / 'runs' / f'{a.step}_{a.variant}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    p = dict(tomllib.loads((C.REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml').read_text())['methods']['ours_u_car'])
    v = VARIANTS[a.variant]
    sw = step_dir(a.step)
    if v is not None:
        p['attr_filter'] = dict(v, banks=36, map_codes=str(sw.parent / 'map_codes.npz'))
    m = make_method(p.pop('method'), p)
    t0 = time.perf_counter()
    m.load_map(sw)
    load_s = time.perf_counter() - t0
    D = C.Dm.dataset('kitti')
    q = C.query_frames('kitti13', 10_000)[::a.every]
    P = D.poses('13')
    rows = []
    for i in q:
        pts = D.scan('13', int(i))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        est = m.localize(C.frame(D.uid('13', i), pts), None)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t1
        d = est.debug
        txt = d.get('text', '')
        kv = dict(t.split('=') for t in txt.split() if '=' in t)
        sc, pk, mg = d.get('lm_score'), d.get('lm_pick'), d.get('lm_margin')
        s = float(np.asarray(sc)[int(pk)]) if sc is not None and pk is not None else -np.inf
        g = float(mg) if mg is not None else -np.inf
        T = est.T_map_lidar
        Tt = G @ P[i]
        te = ra = None
        if T is not None:
            te = float(np.linalg.norm(T[:3, 3] - Tt[:3, 3]))
            dR = T[:3, :3].T @ Tt[:3, :3]
            ra = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        rows.append(dict(frame=int(i), s=s, g=g, te=te, re=ra, wall=wall,
                         cand=int(kv.get('candidates', 0)), kept=int(kv.get('candidates_kept', -1)),
                         timing={k: float(v) for k, v in est.timing.items() if np.isscalar(v)}))
    with open(out, 'w') as f:
        f.write(json.dumps(dict(step=a.step, variant=a.variant, load_s=load_s, queries=len(q))) + '\n')
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(summary(rows))


def summary(rows):
    acc = [r for r in rows if r['te'] is not None and r['s'] >= THETA and r['g'] >= DELTA]
    found = sum(1 for r in acc if r['te'] <= 2.0 and r['re'] <= 5.0)
    wrong = sum(1 for r in acc if r['te'] > 15.0)
    top_ok = sum(1 for r in rows if r['te'] is not None and r['te'] <= 2.0 and r['re'] <= 5.0)
    return dict(queries=len(rows), found=found, near=len(acc) - found - wrong, wrong=wrong, first_hyp_right=top_ok,
                ms=float(np.median([r['wall'] for r in rows]) * 1e3),
                ms_p90=float(np.percentile([r['wall'] for r in rows], 90) * 1e3),
                cand=float(np.median([r['cand'] for r in rows])),
                kept=float(np.median([r['kept'] for r in rows])),
                attr_ms=float(np.median([r['timing'].get('attr_codes_s', 0.0) for r in rows]) * 1e3),
                lookup_ms=float(np.median([r['timing'].get('lookup_s', np.nan) for r in rows]) * 1e3))


def cmd_table(a):
    print('| step | variant | queries | found / near / wrong | first hypothesis right | candidates (median) | kept after the test | '
          'ms per query (median / p90) | query codes ms |')
    print('|---|---|---|---|---|---|---|---|---|')
    for step in ('own', '10', '30', '100'):
        for v in VARIANTS:
            f = BD / 'runs' / f'{step}_{v}.jsonl'
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines()[1:]]
            s = summary(rows)
            print(f"| {step} | {v} | {s['queries']} | {s['found']} / {s['near']} / {s['wrong']} | {s['first_hyp_right']} | "
                  f"{s['cand']:,.0f} | {s['kept'] if s['kept'] >= 0 else '-'} | {s['ms']:.1f} / {s['ms_p90']:.1f} | "
                  f"{s['attr_ms']:.1f} |")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('maps')
    p = sp.add_parser('run')
    p.add_argument('--step', required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--every', type=int, default=2)
    sp.add_parser('table')
    a = ap.parse_args()
    {'maps': cmd_maps, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
