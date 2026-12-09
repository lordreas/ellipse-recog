"""Full chain of the final design at map size (docs/runtime_cuda.md section 11): scan in host memory to answer, on the
maps of the size bench (docs/scale_lookup.md section 13), with the GPU front-end (A) and the speed options of section
10 on. A timing run of queries that ran before with the same design: the answers are checked against the stored rows.

  scale_chain.py --qset Q --step S --form none|f32 [--n 400] [--reps 3] [--out DIR] [--tag T]

Ours = U of the query set (configs/lidar_benchmarks/unified.toml; NCLT: the scanner values) with:
- front-end (A): frontend_cuda with the object sensor values, the OpenCV corner step on the host (the landmarks of the
  stored extractor, bit for bit), options fast_nms and overlap;
- engine: finer index (edge 0.8 m, 32 sub-cells per cell), quota table of 256 per sub-cell (lookup option quota=256),
  member room 65,536; form 'none' = no stored descriptors, 'f32' = float32 descriptors stored on the GPU;
- options lmrule_only, lm_counts, regroup_f32, fit_once, views_one_wait (same answers);
- decision: count check (test 2) and rule A (tail model of the best count and of the lead from the map-only runs of
  the own map, level 1e-3 on both; bench.py nullstat --design q256).
Per query: the scan is read from disk before the clock; one warm-up run, then R timed runs; per run the clock covers
localize (upload, front-end, triples, lookup, fits and vote, groups, count check) and the rule-A decision. The median
per query; the summary gives median and 90% value over the queries. Map load is not timed.
Checks (outside the clock): the live landmarks equal the stored landmark cache of the query (positions and types); the
answer, scores, pick, lead and top groups equal the stored run of the step (member=65536+ccap=256_fin).
Output: <out>/<qset>/<step>/<form><tag>.jsonl and .meta.json. Run it under the exclusive GPU lock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('scale_lookup', 'runtime', 'lidar_benchmarks'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import bench as B  # noqa: E402
import chain as C  # noqa: E402
import map_null as MN  # noqa: E402

OPTS = ('fast_nms', 'lmrule_only', 'lm_counts', 'regroup_f32', 'fit_once', 'overlap', 'views_one_wait')
STORED = 'member=65536+ccap=256_fin.jsonl'
FIELDS = ('est', 'lm_score', 'lm_pick', 'lm_margin', 'top_t', 'g_t', 'g_votes', 'g_count')


def params(qs, form):
    """U of the query set with front-end (A), the finer index with the quota table and the speed options."""
    q = B.QSETS[qs]
    C.SETS[qs] = dict(cfg='ours_u_nclt' if q['data'] == 'nclt' else 'ours_u_car')   # lc.unified
    p = C.ours_params(qs, 'gpuh', 'subf', OPTS)
    p['gpu']['lookup'] = f'inplace:fmt={form},sub=1,quota=256'
    p['gpu']['gpu_memory_gb'] = 10.0                                      # as the stored runs (bench --gpu-gb 10)
    return p


def rule_a(qs):
    r = MN.file_rule(np.load(B.OUT / 'null' / f'{qs}_q256.npz'))
    ok = np.isfinite(r['best'])
    return MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])


def accept(est, tb, tl):
    """Rule A on the answer of the count check (bench and final_eval: score of the pick and lead, level 1e-3)."""
    d = est.debug
    if est.T_map_lidar is None or 'lm_score' not in d or d.get('lm_pick') is None or d.get('lm_margin') is None:
        return False
    s = float(np.asarray(d['lm_score'])[int(d['lm_pick'])])
    g = float(d['lm_margin'])
    with np.errstate(all='ignore'):
        return bool(-np.log10(MN.tail_p(s, tb)) >= 3 and -np.log10(MN.tail_p(g, tl)) >= 3)


def row_of(i, est, ok):
    d = est.debug
    return dict(frame=int(i), est=None if est.T_map_lidar is None else
                [float(z) for z in np.asarray(est.T_map_lidar).ravel()],
                lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                top_t=[float(z) for z in np.asarray(d['group_t'])[0]] if 'group_t' in d and len(d['group_t']) else None,
                g_t=np.round(np.asarray(d['group_t'])[:10], 2).tolist() if 'group_t' in d else None,
                g_votes=np.asarray(d['group_votes'])[:10].astype(int).tolist() if 'group_votes' in d else None,
                g_count=np.asarray(d['group_count'])[:10].astype(int).tolist() if 'group_count' in d else None,
                rule_a=ok)


def main():
    import torch
    from lc import _frame
    from ellipse_recog.api import make_method
    ap = argparse.ArgumentParser()
    ap.add_argument('--qset', required=True)
    ap.add_argument('--step', required=True)
    ap.add_argument('--form', required=True, choices=('none', 'f32', 'x16', 'f16', 'x8'))
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--out', default=str(B.Dm.MAIN / 'data' / 'work' / 'demos' / 'runtime' / 'scale_chain'))
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    qs, q = a.qset, B.QSETS[a.qset]
    D = B.source(qs)
    out = Path(a.out) / qs / a.step / f'{a.form}{a.tag}.jsonl'
    if out.exists():
        print(f'{out} exists')
        return
    wd = B.step_dir(qs, a.step)
    stored_f = B.OUT / 'runs' / qs / a.step / STORED
    if not (wd / '.built').exists() and not (wd / 'landmarks.npz').exists():
        print(f'{qs} {a.step}: map {wd} missing, skipped', flush=True)
        return
    if not stored_f.exists():
        print(f'{qs} {a.step}: stored run {stored_f} missing, skipped', flush=True)
        return
    stored = {r['frame']: r for r in map(json.loads, stored_f.read_text().splitlines())}
    frames = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    frames = frames[np.linspace(0, len(frames) - 1, a.n).astype(int)]
    ref = B.method(qs).m.extract                                          # the stored landmark cache of the queries
    p = params(qs, a.form)
    m = make_method(p.pop('method'), p)
    if B.MS in wd.parents:                                                # the study's own maps: the bench's link folder
        wd = B.link_dir(wd, m.ecfg, m._map_select())
    tb, tl = rule_a(qs)
    g0, load0 = C.gpu_note(), os.getloadavg()
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    map_gb = (torch.cuda.memory_allocated() - a0) / 1e9
    torch.cuda.reset_peak_memory_stats()
    rows, n_lm_eq, n_eq, first = [], 0, 0, None
    t_run = time.perf_counter()
    for k, i in enumerate(frames):
        pts = D.scan(q['qseq'], int(i))
        f = C.frame(str(int(i)), pts)
        cached = ref(_frame(D.uid(q['qseq'], int(i)), np.zeros((0, 3), np.float32)))
        live = m.live.extract(f)                                          # check of the front-end (outside the clock)
        n_lm_eq += bool(np.array_equal(np.asarray(live.xyz), np.asarray(cached.xyz)) and
                        np.array_equal(np.asarray(live.tag), np.asarray(cached.tag)))
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            est = m.localize(f)
            ok = accept(est, tb, tl)
            t2 = time.perf_counter()
            if rep or not a.reps:
                fe = float(est.timing['frontend_s'])
                ts.append(dict(frontend=fe, engine=t2 - t1 - fe, total=t2 - t1))
        r = row_of(i, est, ok)
        r['t'] = {x: float(np.median([t[x] for t in ts])) for x in ts[0]}
        rows.append(r)
        s = stored.get(int(i))
        same = s is not None and all(r[x] == s.get(x) for x in FIELDS)
        n_eq += same
        if not same and first is None:
            first = dict(frame=int(i), field=None if s is None else next(x for x in FIELDS if r[x] != s.get(x)))
            print(f'first difference to the stored run: {first}', flush=True)
        if (k + 1) % 100 == 0:
            print(f'{k + 1} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    st = {x: (1e3 * float(np.median([r['t'][x] for r in rows])), 1e3 * float(np.quantile([r['t'][x] for r in rows], .9)))
          for x in ('frontend', 'engine', 'total')}
    meta = dict(qset=qs, step=a.step, form=a.form, queries=len(rows), reps=a.reps, opts=OPTS, wd=str(wd),
                map_gpu_gb=map_gb, gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, load_s=load_s,
                landmarks_equal=n_lm_eq, answers_equal=n_eq, first_difference=first, rule_a_answers=sum(r['rule_a'] for r in rows),
                ms=st, run_s=time.perf_counter() - t_run, load_before=load0, load_after=os.getloadavg(), gpu_before=g0,
                gpu_after=C.gpu_note())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k not in ('gpu_before', 'gpu_after')}), flush=True)


if __name__ == '__main__':
    main()
