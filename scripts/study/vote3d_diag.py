"""Diagnosis of the vote groups with the truth (read here only, never by the method): docs/scale_vote3d.md, steps A
and D.

Per query of Glen Shields validation (query objects from the object cache, the back-end of the configured method, every
candidate's pose, objects and group membership from ``run_vote_v3(..., diag=True)``):

- true candidate = all four object pairs lie within ``--pair-tol`` (1.0 m) of each other at the true pose;
- rotation spread: angle of each true candidate's rotation to the true rotation and to the pooled rotation of its group;
- step A: among the members of the top group (when it is at the true place: within 2 m and 5 deg), the wrong members
  (not true) and the true members, and the share of each that the gate removes at 5, 10, 15, 20 deg (the gate keeps a
  member within the angle of the group's pooled rotation of the first pass);
- step D: "the true group whole" = the share of the true candidates of a query that are members of the top group.

    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/vote3d_diag.py \
        --variants xyyaw quat_q quat_nb_q perm_q --out diag_val.csv
Output: data/work/demos/scale/vote3d/<out> (per query and variant) and a printed summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

SPECS = {
    'xyyaw': dict(bins='xyyaw'),
    'quat': dict(bins='quat'),
    'quat_q': dict(bins='quat', rot_frame='query'),
    'quat_nb': dict(bins='quat', border='nbsum'),
    'quat_nb_q': dict(bins='quat', border='nbsum', rot_frame='query'),
    'quat_q_z3': dict(bins='quat', rot_frame='query', vote_z=3.0),
    'quat_nb_q_z3': dict(bins='quat', border='nbsum', rot_frame='query', vote_z=3.0),
    'perm': dict(bins='perm'),
    'perm_q': dict(bins='perm', rot_frame='query'),
    'perm_q_z3': dict(bins='perm', rot_frame='query', vote_z=3.0),
}
GATES = (5.0, 10.0, 15.0, 20.0)


def angle(Ra, Rb):
    c = (np.einsum('...ij,...ij->...', Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/boreas/vote3d_gs.toml')
    ap.add_argument('--method', default='v3_xyyaw')
    ap.add_argument('--split', default='validation')
    ap.add_argument('--variants', nargs='+', default=['xyyaw'])
    ap.add_argument('--pair-tol', type=float, default=1.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, SequenceCache, map_workdir, select_queries
    from ellipse_recog.gpu.vote3d import parse_options, run_vote_v3
    from ellipse_recog.landmarks.base import Landmarks
    run = RunConfig.load(ROOT / a.config)
    run.split = a.split
    if a.limit:
        run.limit = a.limit
    q = select_queries(run)
    params = dict(run.methods[a.method])
    m = make_method(params.pop('method'), params)
    m.name = a.method
    m.load_map(map_workdir(m, run.map_split, work_root()))
    be, vote = m.backend, m.params['vote']
    xm = np.asarray(m.lmap.xyz, np.float64)
    seqs = SequenceCache(None)
    rows = []
    rot_rows = []
    for qi, r in enumerate(q.itertuples()):
        x = Landmarks.load(m.extract.path(r.uid)).xyz.astype(np.float64)
        if len(x) < m.desc.points + m.cfg.min_extra:
            continue
        T = seqs(r.sequence).gt_T_map_lidar(int(r.lidar_stamp))
        Rt, tt = T[:3, :3], T[:3, 3]
        for name in a.variants:
            opt = parse_options({**SPECS[name], 'rot_gate_deg': 180.0})
            res = run_vote_v3(be, x, vote, opt, diag=True)
            dg = res.get('diag')
            row = dict(uid=r.uid, set=r.set, variant=name, n=len(x), candidates=res['candidates'], fits=res['fits'])
            if not res.get('groups') or dg is None:
                rows.append(row)
                continue
            R = dg['Rt'][:, :9].reshape(-1, 3, 3)
            ok = dg['ok']
            # true candidates: the four pairs agree at the true pose
            e = np.linalg.norm(x[dg['qv']] @ Rt.T + tt - xm[dg['mv']], axis=2)
            true = ok & (e.max(1) <= a.pair_tol)
            top = int(np.lexsort((-np.asarray(res['votes'], float), -res['count']))[0])
            te = float(np.linalg.norm(res['t'][top] - tt))
            re = float(angle(res['R'][top], Rt))
            right = te <= 2 and re <= 5
            mem = dg['gid1'] == top
            row.update(true=int(true.sum()), right=right, top_count=int(res['count'][top]),
                       top_votes=float(res['votes'][top]), members=int(mem.sum()),
                       true_members=int((mem & true).sum()), wrong_members=int((mem & ~true).sum()),
                       whole=float((mem & true).sum() / max(true.sum(), 1)))
            # true candidates in any group, and in the largest group holding true candidates
            if true.any():
                gids = dg['gid1'][true]
                row['true_in_any_group'] = float((gids >= 0).mean())
                if (gids >= 0).any():
                    row['true_in_best_group'] = float(np.bincount(gids[gids >= 0]).max() / true.sum())
            if name == a.variants[0] and true.any():
                ang_true = angle(R[true], Rt)
                rot_rows.append(dict(uid=r.uid, n_true=int(true.sum()), med=float(np.median(ang_true)),
                                     p90=float(np.percentile(ang_true, 90)), max=float(ang_true.max())))
            if right and dg['R_pool1'] is not None:
                Rp = dg['R_pool1'][top]
                ang = angle(R[mem], Rp)
                tm = true[mem]
                for g in GATES:
                    row[f'gate{int(g)}_wrong_removed'] = float((ang[~tm] > g).mean()) if (~tm).any() else np.nan
                    row[f'gate{int(g)}_true_removed'] = float((ang[tm] > g).mean()) if tm.any() else np.nan
                row['true_to_pool_p90'] = float(np.percentile(ang[tm], 90)) if tm.any() else np.nan
                row['true_to_pool_max'] = float(ang[tm].max()) if tm.any() else np.nan
            rows.append(row)
        if qi % 50 == 0:
            print(f'{qi + 1}/{len(q)}', flush=True)
    df = pd.DataFrame(rows)
    rot = pd.DataFrame(rot_rows)
    out = work_root() / 'demos' / 'scale' / 'vote3d'
    out.mkdir(parents=True, exist_ok=True)
    if a.out:
        df.to_csv(out / a.out, index=False)
        rot.to_csv(out / a.out.replace('.csv', '_rot.csv'), index=False)
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 40)
    inm = df[df['set'] != 'E']
    print('rotation of true candidates to the truth, deg (per query: median, p90, max; then over queries):')
    if len(rot):
        print(rot[['med', 'p90', 'max']].describe(percentiles=[0.5, 0.9, 0.99]).to_string())
        print('true candidates per query: median', rot['n_true'].median())
    agg = {}
    for name, g in inm.groupby('variant'):
        rr = g[g['right'] == True]  # noqa: E712
        s = dict(queries=len(g), right_top=int(len(rr)), whole_med=rr['whole'].median(), whole_mean=rr['whole'].mean(),
                 whole_p10=rr['whole'].quantile(0.1), true_in_best_med=rr.get('true_in_best_group', pd.Series()).median(),
                 members_med=rr['members'].median(), wrong_member_share=float(rr['wrong_members'].sum() /
                                                                              max(rr['members'].sum(), 1)))
        for gt in GATES:
            k = f'gate{int(gt)}_wrong_removed'
            if k in rr:
                s[f'g{int(gt)}_wrong_rm'] = rr[k].mean()
                s[f'g{int(gt)}_true_rm'] = rr[f'gate{int(gt)}_true_removed'].mean()
        if 'true_to_pool_p90' in rr:
            s['true_to_pool_p90_med'] = rr['true_to_pool_p90'].median()
            s['true_to_pool_max_p90'] = rr['true_to_pool_max'].quantile(0.9)
        agg[name] = s
    print(pd.DataFrame(agg).T.to_string(float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
