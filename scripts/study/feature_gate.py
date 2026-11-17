"""Scale plan S5, step 1: the test of 2026-11-12 again, on the freeway map and on Glen Shields.

Question: does the object feature ``geom`` (log extents, normalised eigenvalues, base height; the feature of
the stored maps and landmark caches) separate the candidates at the true pose from the others? Measure as on
2026-11-12 (``scripts/bench/vote_first.py features``): per candidate the ``geom`` cosine of its object pairs,
mean over the pairs; the threshold that keeps 99 / 95 / 90 / 80% of the candidates at the true pose
(2 m, 5 deg heading) and the share of the other candidates it keeps. Here for the frozen triples
(``ours_engine_tri``; the 2026-11-12 number was for the quads of ``ours_vote``), for both the lookup rows
(before the fit, what a lookup key acts on) and the candidates after the fit (``fit_radius``, what the
2026-11-12 test used).

``run``: one engine process (``feature_lookup.lookup``, the engine's lookup and fits), all lookup rows of
every query; stored per query: the counts, every row at the true pose and a fixed random sample of
``--sample`` other rows (object indices, fit flag), so that later steps can test other features on the same
rows. Ground truth only here, in the evaluation.
``report``: the tables.

Query subsamples (fixed before any result):
- ``gs-val``: Glen Shields validation, every query of A, B, B2, C, D, E (523);
- ``fw``: freeway, every query of the three feature stretches (``feature_extract.py``: FA, FB, FC whose
  nearest map keyframe lies in route km 0-2, 30-32, 47-49), plus every 20th FA, every 4th FB and every
  20th FC query of the rest of the route (by row order of the split).

  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/feature_gate.py run --name gs-val
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive \\
      env -u PYTHONPATH uv run python scripts/study/feature_gate.py run --name fw
  env -u PYTHONPATH uv run python scripts/study/feature_gate.py report --name gs-val fw
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_lookup import REPO, W, at_true_pose, load_engine, lookup, map_landmarks, query_objects  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.sequence import frame_uid  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = W / 'demos' / 'scale' / 'features' / 'gate'
FEAT = W / 'demos' / 'scale' / 'features'
RUNS = {'gs-val': ('outbound', ['engine-tri-val']), 'fw': ('freeway', ['freeway-tri', 'freeway-tri-fc'])}


def queries(name: str) -> pd.DataFrame:
    split, runs = RUNS[name]
    q = pd.read_csv(REPO / 'configs' / 'splits' / split / 'queries.csv')
    q['uid'] = [frame_uid(s, t) for s, t in zip(q['sequence'], q['lidar_stamp'])]
    if name == 'gs-val':
        q = q[q['set'].isin(['A', 'B', 'B2', 'C', 'D', 'E']) & (q['split'] == 'validation')]
    else:
        fr = pd.read_csv(FEAT / 'frames_freeway.csv')
        inside = set(fr.loc[fr['role'] == 'query', 'uid'])
        q = q[q['set'].isin(['FA', 'FB', 'FC'])].copy()
        q['stretch'] = q['uid'].isin(inside)
        rest = q[~q['stretch']]
        every = {'FA': 20, 'FB': 4, 'FC': 20}
        pick = pd.concat([g.iloc[::every[s]] for s, g in rest.groupby('set')])
        q = pd.concat([q[q['stretch']], pick])
    gt = pd.concat([load_results(W / 'runs' / r)[['uid', 'gt']] for r in runs]).drop_duplicates('uid')
    q = q.merge(gt, on='uid', how='left', validate='one_to_one')
    assert q['gt'].notna().all()
    return q.reset_index(drop=True)


def cmd_run(a):
    import torch
    split = RUNS[a.name][0]
    q = queries(a.name)
    if a.limit:
        q = q.iloc[np.linspace(0, len(q) - 1, a.limit).astype(int)].reset_index(drop=True)
    eng = load_engine(split, a.method, gpu_gb=a.gpu_gb, chunk=a.chunk)
    lm = map_landmarks(split)
    fm = torch.as_tensor(np.nan_to_num(lm.features['geom'].astype(np.float32)), device='cuda')
    rng = np.random.default_rng(0)
    per, rows = [], {k: [] for k in ('query', 'true', 'fit', 'qv', 'mv', 'cos', 'w')}
    t0 = time.time()
    for i, r in enumerate(q.itertuples()):
        obj = query_objects(r.uid)
        x = obj.xyz.astype(np.float64)
        res = lookup(eng, x)
        rec = dict(uid=r.uid, set=r.set, objects=len(x), near_map_m=r.near_map_m,
                   stretch=bool(getattr(r, 'stretch', False)))
        if res is None:
            per.append(rec)
            continue
        gt = np.asarray(r.gt, float).reshape(4, 4)
        tr = at_true_pose(res['R'], res['t'], gt)
        fq = torch.as_tensor(np.nan_to_num(obj.features['geom'].astype(np.float32)), device='cuda')
        cos = (fq[res['qv']] * fm[res['mv']]).sum(-1)                     # (n, pairs)
        fit = res['fit']
        n = len(tr)
        rec.update(n_look=res['n_look'], n_exam=res['n_exam'], n_cap=n, probes=res['probes'], tuples=res['tuples'],
                   n_fit=int(fit.sum()), n_true=int(tr.sum()), n_true_fit=int((tr & fit).sum()))
        per.append(rec)
        tru = torch.nonzero(tr).squeeze(1).cpu().numpy()
        oth = torch.nonzero(~tr).squeeze(1).cpu().numpy()
        w_oth = 1.0
        if len(oth) > a.sample:
            w_oth = len(oth) / a.sample
            oth = np.sort(rng.choice(oth, a.sample, replace=False))
        sel = np.r_[tru, oth]
        st = torch.as_tensor(sel, device='cuda')
        rows['query'].append(np.full(len(sel), i, np.int32))
        rows['true'].append(np.r_[np.ones(len(tru), bool), np.zeros(len(oth), bool)])
        rows['fit'].append(fit[st].cpu().numpy())
        rows['qv'].append(res['qv'][st].cpu().numpy().astype(np.int32))
        rows['mv'].append(res['mv'][st].cpu().numpy().astype(np.int32))
        rows['cos'].append(cos[st].cpu().numpy().astype(np.float16))
        rows['w'].append(np.r_[np.ones(len(tru)), np.full(len(oth), w_oth)].astype(np.float32))
        del res, cos, tr, fit
        if (i + 1) % 100 == 0:
            print(f'  {i + 1} / {len(q)}  {time.time() - t0:.0f} s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per).to_csv(OUT / f'{a.name}{a.tag}_{a.method}_queries.csv', index=False)
    np.savez_compressed(OUT / f'{a.name}{a.tag}_{a.method}_rows.npz', **{k: np.concatenate(v) for k, v in rows.items()})
    print(f'done {len(q)} queries in {time.time() - t0:.0f} s; GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')


def keep_cells(t, f, wf, keeps=(0.99, 0.95, 0.9, 0.8)):
    out = []
    for k in keeps:
        thr = np.quantile(t, 1 - k)
        out.append((k, thr, float((wf * (f >= thr)).sum() / wf.sum())))
    return out


def groups_of(per, R):
    sets = per['set'].to_numpy()[R['query']]
    near = per['near_map_m'].to_numpy()[R['query']]
    return np.where(sets == 'FC', np.where(near < 30, 'FC 15-30 m', 'FC 30-50 m'), sets)


def cmd_report(a):
    """Per set: the 2026-11-12 cells (thresholds from the set's own true rows), then the thresholds fixed on the
    first name's 'all' row (Glen Shields validation) at 90% and 95% of its true rows, applied unchanged."""
    lines, fixed = [], None
    order = ['A', 'B', 'B2', 'C', 'D', 'E', 'FA', 'FB', 'FC 15-30 m', 'FC 30-50 m']
    for name in a.name:
        per = pd.read_csv(OUT / f'{name}_{a.method}_queries.csv')
        R = np.load(OUT / f'{name}_{a.method}_rows.npz')
        group = groups_of(per, R)
        cos = R['cos'].astype(np.float32)
        stages = [('lookup', np.ones(len(group), bool))]
        if (per['n_fit'] != per['n_cap']).any():
            stages.append(('after fit', R['fit']))
        lines.append(f'### {name}, {a.method}: {len(per)} queries; lookup rows per query median '
                     f'{per.n_look.median():,.0f}, examined map tuples median {per.n_exam.median():,.0f}, rows at '
                     f'the true pose median {per.n_true.median():,.0f}; fits = lookup rows: '
                     f'{bool((per["n_fit"] == per["n_cap"]).all())}')
        lines.append('')
        for agg in ('mean', 'min'):
            if fixed is None and agg == 'mean':
                s = np.ones(len(group), bool)
                mt = cos[s & R['true']].mean(1)
                mt_min = cos[s & R['true']].min(1)
                fixed = {'mean': [np.quantile(mt, 0.10), np.quantile(mt, 0.05)],
                         'min': [np.quantile(mt_min, 0.10), np.quantile(mt_min, 0.05)]}
            lines.append(f'Cosine of the object pairs of a row, {agg} over the pairs. Fixed thresholds (from '
                         f'{a.name[0]}, all): {fixed[agg][0]:.3f} (90%) and {fixed[agg][1]:.3f} (95%).')
            lines.append('')
            lines.append('| set | queries | rows at the true pose (sum) | other rows (sum) | stage | median, true / other | '
                         'other rows kept at 99 / 95 / 90 / 80% of the true rows (own thresholds) | fixed 90%: true / '
                         'other kept | fixed 95%: true / other kept |')
            lines.append('|---|---|---|---|---|---|---|---|---|')
            groups = [g for g in order if g in set(group)] + ['all']
            for g in groups:
                s = np.ones(len(group), bool) if g == 'all' else group == g
                nq = int(per['uid'].nunique()) if g == 'all' else (
                    int((per['set'] == g).sum()) if g in per['set'].values else int(len(np.unique(R['query'][s]))))
                for stage, m in stages:
                    t = s & m & R['true']
                    f = s & m & ~R['true']
                    red = (lambda c: c.mean(1)) if agg == 'mean' else (lambda c: c.min(1))
                    mt, mf, wf = red(cos[t]), red(cos[f]), R['w'][f]
                    if t.sum() < 20 or f.sum() < 20:
                        lines.append(f'| {g} | {nq} | {int(t.sum())} | {wf.sum():,.0f} | {stage} | | too few true rows | '
                                     + ' | '.join(f'- / {100 * (wf * (mf >= x)).sum() / wf.sum():.0f}%' for x in fixed[agg])
                                     + ' |')
                        continue
                    cells = keep_cells(mt, mf, wf)
                    fx = ' | '.join(f'{100 * (mt >= x).mean():.0f}% / {100 * (wf * (mf >= x)).sum() / wf.sum():.0f}%'
                                    for x in fixed[agg])
                    lines.append(f'| {g} | {nq} | {int(t.sum()):,} | {wf.sum():,.0f} | {stage} | '
                                 f'{np.median(mt):.3f} / {np.median(mf):.3f} | '
                                 + ' / '.join(f'{100 * v:.0f}%' for _, _, v in cells)
                                 + f' ({" / ".join(f"{thr:.3f}" for _, thr, _ in cells)}) | {fx} |')
            lines.append('')
    text = '\n'.join(lines)
    print(text)
    (OUT / f'report_{"_".join(a.name)}_{a.method}.md').write_text(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--name', choices=list(RUNS), required=True)
    r.add_argument('--method', default='ours_engine_tri')
    r.add_argument('--sample', type=int, default=4000)
    r.add_argument('--limit', type=int, default=0, help='test only: this many queries, evenly spaced')
    r.add_argument('--tag', default='')
    r.add_argument('--chunk', type=int, default=None, help='probes per lookup chunk (same rows, less GPU memory)')
    r.add_argument('--gpu-gb', type=float, default=26.0)
    p = sub.add_parser('report')
    p.add_argument('--name', nargs='+', required=True)
    p.add_argument('--method', default='ours_engine_tri')
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
