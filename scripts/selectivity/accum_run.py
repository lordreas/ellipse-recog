"""Robustness, candidate (c): the accumulated query of the final design (docs/map_null.md section 15, frozen form:
the scan plus earlier scans at every 10 m back to 60 m, moved by the scan-to-scan odometry of the query drive) at map
size, n0526 (development). Decision: rule A with the statistics of accumulated map views of the final engine on the own
map (map_null bg_final_accrw/nclt/lm_test2; window exclusion; 1e-3 on count and lead).

  accum_run.py run --step own|100|1000|x100 [--limit N]
  accum_run.py table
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
import lc as L  # noqa: E402
import map_null as MN  # noqa: E402
import xs as X  # noqa: E402

OUTD = C.OUT / 'robust'
SEQ = '2012-05-26'
J1000 = B.OUT / 'maps' / 'joint' / 'ours_u_t_nclt0204_j1000' / 'map'
XJ1000 = B.OUT / 'maps' / 'joint' / 'ours_u_t_nclt0204_xj1000' / 'map'   # the same parts without the own map
ACCSTAT = B.Dm.OUT / 'map_null' / 'bg_final_accrw' / 'nclt' / 'lm_test2_d30_t5.npz'


def map_of(step):
    """(map folder, lookup) of a step: quota table where it exists, else the plain sub-cell layout with the cap of 256
    at the read (the same entries, docs/scale_lookup.md section 12)."""
    if step == '1000':
        return J1000, 'inplace:fmt=none,sub=1,quota=256'
    if step == 'x1000':
        return XJ1000, 'inplace:fmt=none,sub=1,quota=256'
    if step == 'x100':
        return C.OUT / 'maps' / 'link' / 'ours_u_nclt0204_all_x100' / 'map', 'inplace:fmt=none,sub=1'
    wd = B.step_dir('n0526', step)
    return wd, 'inplace:fmt=none,sub=1,quota=256'


def cmd_run(a):
    import torch
    out = OUTD / f'{"single" if a.single else "acc"}_{a.step}.jsonl'
    OUTD.mkdir(parents=True, exist_ok=True)
    D = B.source('n0526')
    frames = np.load(B.OUT / 'queries' / 'n0526_frames.npy')
    if a.limit:
        frames = frames[np.linspace(0, len(frames) - 1, a.limit).astype(int)]
    m = L.unified('ours_ufa', 'nclt')
    wd, lookup = map_of(a.step)
    m.m.params['gpu']['lookup'] = lookup
    m.m.params['gpu']['gpu_memory_gb'] = a.gpu_gb
    if B.MS in wd.parents:
        wd = B.link_dir(wd, m.m.ecfg, m.m._map_select())
    t0 = time.perf_counter()
    m.load(wd)
    load_s = time.perf_counter() - t0
    rel = X.odometry_at(D, X.out_root('nclt'), SEQ, L.Accum.need(D, SEQ, frames, D.n(SEQ)))
    acc = L.Accum(m, D, SEQ, rel)
    with open(out, 'w') as f:
        f.write(json.dumps(dict(step=a.step, wd=str(wd), lookup=lookup, load_s=load_s,
                                gpu_resident_gb=torch.cuda.memory_allocated() / 1e9)) + '\n')
        for i in frames:
            p = D.scan(SEQ, int(i))
            t1 = time.perf_counter()
            r = m.query(p, D.uid(SEQ, i)) if a.single else acc.query(int(i), p, D.uid(SEQ, i))
            wall = time.perf_counter() - t1
            T = r.get('T')
            f.write(json.dumps(dict(frame=int(i), est=None if T is None else np.asarray(T).ravel().tolist(),
                                    lm_score=r.get('lm_score'), lm_pick=r.get('lm_pick'), lm_margin=r.get('lm_margin'),
                                    views=r.get('views', 1), wall_s=wall, timing=r.get('timing', {}))) + '\n')
    print(out, flush=True)


def cmd_table(a):
    import d2
    z = np.load(ACCSTAT)                               # the rule already applied to every accumulated map view
    ok = np.isfinite(z['best'])
    tb, tl = MN.tail_model(z['best'][ok]), MN.tail_model(z['lead'][ok])
    print(f'accumulated statistics: {int(ok.sum())} views, levels {MN.level(tb):.1f} / {MN.level(tl):.1f}')
    print('| step | found / near / wrong / distractor (rule A) | out-of-map answers | ms median (p90) | GPU resident GB |')
    print('|---|---|---|---|---|')
    for st in ('own', '100', '1000', 'x100', 'x1000'):
        f = OUTD / f'acc_{st}.jsonl'
        if not f.exists():
            continue
        lines = f.read_text().splitlines()
        meta = json.loads(lines[0])
        rows = [json.loads(x) for x in lines[1:] if x.strip()]
        s, g, has = MN.sg(rows)
        with np.errstate(all='ignore'):
            S, G = -np.log10(MN.tail_p(s, tb)), -np.log10(MN.tail_p(g, tl))
        accd = has & (S >= 3) & (G >= 3)
        w = np.array([r['wall_s'] for r in rows]) * 1e3
        if st.startswith('x'):
            cell, oom = '-', str(int(accd.sum()))
        else:
            c = d2.classify('n0526', rows, accd)
            cell, oom = f"{c['found']} / {c['near']} / {c['wrong']} / {c['distractor']}", '-'
        print(f'| {st} | {cell} | {oom} | {np.median(w):.1f} ({np.percentile(w, 90):.1f}) | '
              f'{meta.get("gpu_resident_gb", float("nan")):.2f} |')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('run')
    p.add_argument('--step', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--gpu-gb', type=float, default=10.0)
    p.add_argument('--single', action='store_true', help='the single scan (no accumulation), same harness')
    sp.add_parser('table')
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
