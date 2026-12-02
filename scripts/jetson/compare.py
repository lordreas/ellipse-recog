"""Workstation side: answers of the Jetson against the workstation, times, memory, power, front-end (tables of
docs/jetson_runtime.md).

    scripts/jetson/ws_run.sh shared compare.py [--jetson jetson] [--ws ws]

Correctness: per query (run 0 of each side): the same accepted status, and for the answered queries the pose of the
accepted group (first group if none) within 1 mm and 1e-5 rad. Times: of the three runs the one with the median
total median. Spires: found / near / wrong place of the answers with the truth (evaluation only, tls_e2e rules).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from common import BENCH, REPO

STAGES = {   # stage groups of the back-end clocks (GPU: CUDA events; CPU: C++ timers), ms
    'lookup': ('s_pool_s', 's_desc_s', 's_lookup_s'),
    'vote': ('s_fit_s', 's_fit_vote_s', 's_vote_s', 's_members_s', 's_vgroup_s', 's_vtop_s', 's_vnb_s'),
    'verify+group': ('s_pool_pairs_s', 's_pooled_fit_s', 's_pooled_s', 's_regroup_s', 's_group_s', 's_transfer_s'),
}


def load_rows(tag, stem):
    p = BENCH / 'out' / tag / f'{stem}.jsonl'
    if not p.exists():
        return None, None
    d = pd.read_json(p, lines=True)
    meta = json.loads(p.with_suffix('.json').read_text())
    return d, meta


def median_run(d):
    med = d.groupby('run')['ms'].median()
    return int(med.sort_values().index[len(med) // 2])


def correctness(a, b):
    a, b = a[a['run'] == 0].set_index('uid'), b[b['run'] == 0].set_index('uid')
    b = b.loc[a.index]
    status = (a['accepted'] != b['accepted'])
    both = a['accepted'] & b['accepted']
    dt = np.array([np.linalg.norm(np.subtract(x, y)) for x, y in zip(a.loc[both, 't'], b.loc[both, 't'])])
    dR = np.array([np.abs(np.subtract(x, y)).max() for x, y in zip(a.loc[both, 'R'], b.loc[both, 'R'])])
    pose = (dt > 1e-3) | (dR > 1e-5)
    return dict(queries=len(a), status_differ=int(status.sum()), pose_differ=int(pose.sum()),
                max_dt_m=float(dt.max()) if len(dt) else 0.0, max_dR=float(dR.max()) if len(dR) else 0.0,
                answered=int(a['accepted'].sum()), cand_differ=int((a['candidates'] != b['candidates']).sum()))


def timing(d, by=None):
    r = d[d['run'] == median_run(d)]
    out = {}
    for g, x in ([('all', r)] + (list(r.groupby(by)) if by else [])):
        st = {k: float(sum(x[c].fillna(0) for c in cs if c in x).median()) for k, cs in STAGES.items()}
        out[g] = dict(n=len(x), med=float(x['ms'].median()), p90=float(x['ms'].quantile(0.9)),
                      p99=float(x['ms'].quantile(0.99)), decide=float(x['decide_ms'].median()), **st)
    return out


def power(tag='jetson'):
    """Mean VDD_IN (board input) and GR3D per window of marks.txt (idle 20 s before the row, the row)."""
    o = BENCH / 'out' / tag
    logs = sorted(o.glob('tegrastats*.log'))
    if not logs:
        return {}
    ts, pw, gr = [], [], []
    for line in (ln for p in logs for ln in open(p)):
        m = re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)', line)
        v = re.search(r'VDD_IN (\d+)mW', line)
        g = re.search(r'GR3D_FREQ (\d+)%', line)
        if m and v:
            ts.append(datetime.strptime(m.group(1), '%m-%d-%Y %H:%M:%S').timestamp())
            pw.append(int(v.group(1)))
            gr.append(int(g.group(1)) if g else np.nan)
    ts, pw, gr = map(np.asarray, (ts, pw, gr))
    marks = [l.split() for l in open(o / 'marks.txt')]
    out = {}
    for i, mk in enumerate(marks):
        if mk[1] != 'start':
            continue
        name = mk[2]
        idle = [float(x[0]) for x in marks if x[1] == 'idle_start' and x[2] == name][-1]
        t0, t1 = float(mk[0]), float([x for x in marks[i:] if x[1] == 'end' and x[2] == name][0][0])
        wi = (ts >= idle + 1) & (ts < t0)
        wr = (ts >= t0 + 1) & (ts <= t1)
        out[name] = dict(idle_w=float(pw[wi].mean() / 1e3), run_w=float(pw[wr].mean() / 1e3),
                         idle_gr3d=float(np.nanmean(gr[wi])), run_gr3d=float(np.nanmean(gr[wr])),
                         load_idle=' '.join(marks[[j for j, x in enumerate(marks) if x[1] == 'idle_start' and x[2] == name][-1]][3:6]),
                         seconds=t1 - t0)
    return out


def spires_classes(d, row):
    sys.path.insert(0, str(REPO / 'scripts' / 'spires'))
    import tls_bench as B
    T = B.truth()
    out = {'found': 0, 'near': 0, 'wrong': 0}
    for r in d[(d['run'] == 0) & d['accepted']].itertuples():
        R = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = np.reshape(r.R, (3, 3)), r.t
        L = np.eye(4)
        L[:3, :3] = R
        E = E @ L
        G = T[r.uid]
        te = np.linalg.norm(E[:3, 3] - G[:3, 3])
        re_ = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1)))
        out['found' if te <= 2 and re_ <= 5 else ('near' if te <= 15 else 'wrong')] += 1
    return out


def lm_compare(ds, a='jetson', b='ws'):
    pa, pb = BENCH / 'out' / a / f'fe_{ds}_lm.npz', BENCH / 'out' / b / f'fe_{ds}_lm.npz'
    if not (pa.exists() and pb.exists()):
        return None
    from scipy.spatial import cKDTree
    A, Bz = np.load(pa), np.load(pb)
    res = {}
    for k in sorted(A.files):
        det = k.rsplit('_', 1)[0]
        x, y = A[k], Bz[k]
        r = res.setdefault(det, dict(scans=0, count_differ=0, max_d=0.0, landmarks=0, landmarks_a=0, beyond_1cm=0))
        r['scans'] += 1
        r['landmarks'] += len(y)
        r['landmarks_a'] += len(x)
        if len(x) != len(y):
            r['count_differ'] += 1
        if len(x) and len(y):
            da, db = cKDTree(y).query(x)[0], cKDTree(x).query(y)[0]
            r['max_d'] = max(r['max_d'], float(max(da.max(), db.max())))
            r['beyond_1cm'] += int((da > 0.01).sum())
    return res


def fe_timing(tag, ds):
    p = BENCH / 'out' / tag / f'fe_{ds}.jsonl'
    if not p.exists():
        return None
    d = pd.read_json(p, lines=True)
    tot = 'objects_ms' if ds != 'sp' else 'ss_ms'
    med = d.groupby('run')[tot].median()
    r = d[d['run'] == int(med.sort_values().index[len(med) // 2])]
    return {c: (float(r[c].median()), float(r[c].quantile(0.9))) for c in r.columns if c.endswith('_ms')} | \
        {'points': float(r['n_points'].median())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jetson', default='jetson')
    ap.add_argument('--ws', default='ws')
    a = ap.parse_args()
    out = {'rows': {}, 'power': power(a.jetson), 'fe': {}}
    for p in sorted((BENCH / 'out' / a.jetson).glob('*.jsonl')):
        stem = p.stem
        if 'fe_' in stem:                     # front-end files (also the kept tf32_fe_sp run)
            continue
        dj, mj = load_rows(a.jetson, stem)
        row = re.sub(r'_t\d+$', '', stem)
        dw, mw = load_rows(a.ws, stem)
        if dw is None:
            dw, mw = load_rows(a.ws, f'{row}_t8')
        by = 'group' if row.startswith(('fw', 'gs')) else None
        rec = dict(jetson=timing(dj, by), loads=mj['runs'][0]['loads'], hwm=mj['hwm'],
                   files_bytes=mj['files_bytes'], loadavg=mj['runs'][0]['loadavg'])
        if dw is not None:
            rec.update(correct=correctness(dj, dw), ws=timing(dw, by), ws_loads=mw['runs'][0]['loads'])
        if row.startswith('sp_') and not row.endswith('_cpu'):
            rec['classes'] = spires_classes(dj, row)
        out['rows'][stem] = rec
    for ds in ('gs', 'fw', 'sp'):
        out['fe'][ds] = dict(jetson=fe_timing(a.jetson, ds), ws=fe_timing(a.ws, ds), lm=lm_compare(ds, a.jetson, a.ws))
    p = BENCH / 'out' / 'summary.json'
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
