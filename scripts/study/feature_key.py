"""Scale plan S5, step 3: what a class key would save, measured on the engine's own lookup (evaluation side).

A key design gives every object a class per feature (borders = quantiles of the map objects, chosen on Glen
Shields validation by ``feature_study.py``); a map triple is stored under the class triple of its objects, and a
query triple probes every class triple its objects allow (a query value within ``margin`` of a border probes
both classes; NaN = every class). A lookup row (query triple, map triple) survives the key if every one of its
object pairs agrees. Per query and design this script counts, with the engine's lookup of
``feature_lookup.lookup`` (same rows, same cap):

- examined map triples (all triples of the probed grid cells) and those the key keeps;
- lookup rows (candidates) and those the key keeps; rows at the true pose (2 m, 5 deg) and those kept.

Only rows whose objects all have features are measured (freeway: map objects outside the three stretches have
none; their share is reported). The factor on examined triples and on candidates is total / kept. The key acts
before the cap, so with the key a capped query would reach later query triples; this is not simulated here
(the measured factor is that of the same rows).

Variants of the borders on the freeway: ``abs`` (the Glen Shields borders) and ``rel`` (the same quantile levels
of the map's own objects: a relative quantity, computable from any map without ground truth).

  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/feature_key.py --region gs_validation
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive \\
      env -u PYTHONPATH uv run python scripts/study/feature_key.py --region freeway
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_lookup import REPO, W, at_true_pose, load_engine, lookup  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.eval.runner import load_results  # noqa: E402

FEAT = W / 'demos' / 'scale' / 'features'
OUT = FEAT / 'key'
REG = {'gs_validation': ('outbound', ['engine-tri-val']), 'gs_test': ('outbound', ['engine-tri-test-ab',
       'engine-tri-test-c', 'engine-tri-test-de']), 'freeway': ('freeway', ['freeway-tri', 'freeway-tri-fc'])}
SINGLE = ('hmean', 'top', 'slice3', 'base', 'slice0', 'density')
TARGETS = ('d90', 'd95', 'd97', 'd98', 'd99')


def designs(choose: str) -> list[dict]:
    D = json.loads((FEAT / f'designs_{choose}.json').read_text())
    out = []
    for f in SINGLE:
        for t in TARGETS:
            c = D[f].get(t)
            if c:
                out.append(dict(name=f'{f} {t[1:]}%', features=[f], k=[c['k']], margin=[c['margin']],
                                borders=[c['borders']], levels=[list(np.arange(1, c['k']) / c['k'])]))
    for t, c in D['_pairs'].items():
        out.append(dict(name=f'{"+".join(c["features"])} {t[1:]}%', features=c['features'], k=c['k'],
                        margin=c['margin'], borders=c['borders'], levels=[list(np.arange(1, k) / k) for k in c['k']]))
    return out


def map_tables(des, names, Fm, pop_mask, rel: bool):
    """Per design and feature: the borders and the map class of every map object (-1 = NaN)."""
    import torch
    out = []
    for d in des:
        parts = []
        for f, b, m, lev in zip(d['features'], d['borders'], d['margin'], d['levels']):
            j = names.index(f)
            if rel:
                v = Fm[pop_mask, j]
                b = np.quantile(v[np.isfinite(v)], lev)
            b = np.asarray(b)
            cm = np.where(np.isfinite(Fm[:, j]), np.searchsorted(b, Fm[:, j], 'right'), -1)
            parts.append((j, b, m, torch.as_tensor(cm, device='cuda')))
        out.append(parts)
    return out


def query_tables(mt, Fq):
    """Per design and feature: (map class, lowest and highest probed class of every query object)."""
    import torch
    out = []
    for parts in mt:
        qp = []
        for j, b, m, cm in parts:
            fq = Fq[:, j]
            lo = np.where(np.isfinite(fq), np.searchsorted(b, fq - m, 'right'), 0)
            hi = np.where(np.isfinite(fq), np.searchsorted(b, fq + m, 'right'), len(b))
            qp.append((cm, torch.as_tensor(lo, device='cuda'), torch.as_tensor(hi, device='cuda')))
        out.append(qp)
    return out


def kept(parts, qv, mv):
    import torch
    ok = torch.ones(len(qv), dtype=torch.bool, device=qv.device)
    for cm, lo, hi in parts:
        c = cm[mv]
        ok &= ((c < 0) | ((c >= lo[qv]) & (c <= hi[qv]))).all(1)
    return ok


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', choices=list(REG), required=True)
    ap.add_argument('--choose', default='gs_validation')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--report', action='store_true', help='only the tables of a finished run')
    ap.add_argument('--designs', nargs='*', default=None, help='only these design names (default: all)')
    ap.add_argument('--chunk', type=int, default=None, help='probes per lookup chunk (same rows, less GPU memory)')
    ap.add_argument('--gpu-gb', type=float, default=26.0)
    ap.add_argument('--exam-every', type=int, default=1, help='count the examined triples of every n-th query only')
    a = ap.parse_args()
    if a.report:
        return report(a.region)
    split, runs = REG[a.region]
    P = np.load(FEAT / f'pairs_{a.region}.npz')
    names = [str(x) for x in P['names']]
    Fm, complete, pop_mask = P['Fm'], P['complete'], P['region']
    des = designs(a.choose)
    if a.designs:
        des = [d for d in des if d['name'] in a.designs]
    variants = [('abs', False)] + ([('rel', True)] if a.region == 'freeway' else [])
    fr = pd.read_csv(FEAT / f'frames_{a.region}.csv')
    q = fr[(fr['role'] == 'query') & fr['set'].isin(['A', 'B', 'B2', 'C', 'D', 'E', 'FA', 'FB', 'FC'])].copy()
    gt = pd.concat([load_results(W / 'runs' / r)[['uid', 'gt']] for r in runs]).drop_duplicates('uid')
    q = q.merge(gt, on='uid', how='left', validate='many_to_one').reset_index(drop=True)
    meta = pd.read_csv(REPO / 'configs' / 'splits' / split / 'queries.csv')[['sequence', 'lidar_stamp', 'near_map_m']]
    q = q.drop(columns=[c for c in ('near_map_m',) if c in q]).merge(meta, on=['sequence', 'lidar_stamp'], how='left')
    if a.limit:
        q = q.iloc[np.linspace(0, len(q) - 1, a.limit).astype(int)].reset_index(drop=True)
    eng = load_engine(split, gpu_gb=a.gpu_gb, chunk=a.chunk)
    mtabs = {v: map_tables(des, names, Fm, pop_mask, rel) for v, rel in variants}
    comp_m = torch.as_tensor(complete, device='cuda')
    rows = []
    t0 = time.time()
    for i, r in enumerate(q.itertuples()):
        z = np.load(FEAT / 'frames' / r.uid[:2] / f'{r.uid}.npz')
        x, Fq = z['xyz'].astype(np.float64), z['F'].astype(np.float64)
        tabs = {v: query_tables(mtabs[v], Fq) for v, _ in variants}
        acc = {(v, k): [0, 0] for v, _ in variants for k in range(len(des))}
        tot = {'exam': 0, 'exam_meas': 0}

        do_exam = i % a.exam_every == 0

        def examined(qv, mv):
            if not do_exam:
                return
            meas = comp_m[mv].all(1)
            tot['exam'] += len(mv)
            tot['exam_meas'] += int(meas.sum())
            qv, mv = qv[meas], mv[meas]
            for v, _ in variants:
                for k, parts in enumerate(tabs[v]):
                    acc[(v, k)][0] += int(kept(parts, qv, mv).sum())

        res = lookup(eng, x, examined)
        rec = dict(uid=r.uid, set=r.set, near_map_m=r.near_map_m, objects=len(x), exam_counted=do_exam)
        if res is None:
            rows.append(rec)
            continue
        gtm = np.asarray(r.gt, float).reshape(4, 4)
        tr = at_true_pose(res['R'], res['t'], gtm)
        meas = comp_m[res['mv']].all(1)
        rec.update(n_exam=tot['exam'], n_exam_meas=tot['exam_meas'], n_rows=len(tr), n_rows_meas=int(meas.sum()),
                   n_true=int(tr.sum()), n_true_meas=int((tr & meas).sum()), n_look=res['n_look'])
        qv, mv = res['qv'], res['mv']
        for v, _ in variants:
            for k, parts in enumerate(tabs[v]):
                kk = kept(parts, qv, mv)
                rec[f'{v}|{k}|exam'] = acc[(v, k)][0]
                rec[f'{v}|{k}|rows'] = int((kk & meas).sum())
                rec[f'{v}|{k}|true'] = int((kk & meas & tr).sum())
                rec[f'{v}|{k}|true_all'] = int((kk & tr).sum())
        rows.append(rec)
        del res, tr, meas
        if (i + 1) % 100 == 0:
            print(f'  {i + 1} / {len(q)}  {time.time() - t0:.0f} s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'key_{a.region}.csv', index=False)
    (OUT / f'key_{a.region}_designs.json').write_text(json.dumps(des, indent=1))
    print(f'done {len(q)} queries in {time.time() - t0:.0f} s')



def report(region: str, sets_order=('A', 'B', 'B2', 'C', 'D', 'E', 'FA', 'FB', 'FC 15-30 m', 'FC 30-50 m')):
    """Tables of the counts: factor on examined triples and on candidates, share of true rows kept."""
    df = pd.read_csv(OUT / f'key_{region}.csv')
    des = json.loads((OUT / f'key_{region}_designs.json').read_text())
    df = df[df['n_rows'].notna()].copy()
    df['grp'] = np.where(df['set'] == 'FC', np.where(df['near_map_m'] < 30, 'FC 15-30 m', 'FC 30-50 m'), df['set'])
    variants = sorted({c.split('|')[0] for c in df.columns if '|' in c})
    lines = [f'#### {region}: {len(df)} queries; measured share of examined triples '
             f'{df.n_exam_meas.sum() / df.n_exam.sum() * 100:.0f}%, of candidates {df.n_rows_meas.sum() / df.n_rows.sum() * 100:.0f}%, '
             f'of rows at the true pose {df.n_true_meas.sum() / max(df.n_true.sum(), 1) * 100:.0f}%', '']
    for v in variants:
        lines.append(f'Borders: {v}. Cells: factor on examined triples / factor on candidates / true rows kept '
                     f'(pooled over the queries of the set).')
        lines.append('')
        groups = [g for g in sets_order if g in set(df['grp'])] + ['all in map']
        lines.append('| design | ' + ' | '.join(groups) + ' | queries losing every true row / with true rows |')
        lines.append('|---|' + '---|' * (len(groups) + 1))
        for k, d in enumerate(des):
            cells = []
            for g in groups:
                s = df[(df['grp'] == g)] if g != 'all in map' else df[df['set'] != 'E']
                fe = s.n_exam_meas.sum() / max(s[f'{v}|{k}|exam'].sum(), 1)
                fr = s.n_rows_meas.sum() / max(s[f'{v}|{k}|rows'].sum(), 1)
                tk = s[f'{v}|{k}|true'].sum() / s.n_true_meas.sum() if s.n_true_meas.sum() else np.nan
                cells.append(f'{fe:.2f} / {fr:.2f} / ' + (f'{100 * tk:.1f}%' if np.isfinite(tk) else '-'))
            s = df[(df['set'] != 'E') & (df['n_true_meas'] > 0)]
            lost = int((s[f'{v}|{k}|true'] == 0).sum())
            lines.append(f'| {d["name"]} | ' + ' | '.join(cells) + f' | {lost} / {len(s)} |')
        lines.append('')
    text = '\n'.join(lines)
    (OUT / f'report_{region}.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
