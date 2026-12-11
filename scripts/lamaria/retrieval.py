"""Retrieval level of both methods (ORACLE diagnosis, reads the truth): how often is the true loop among what each
method proposes, before any decision?

  retrieval.py <ours variant> [unit ...]

Per positive query:
- ours: the first group of the engine's list (count, then votes) and the pick of the count check are found
  (0.5 m, 2 deg against the expected answers of the map keyframes within 5 m); a found group among the first 5 groups;
- OKVIS2-X: among the candidates verified at the log gates (stage 5: at least 6 RANSAC inliers, ratio 0.5) in the
  query's second, one is found (its relative pose within 0.5 m and 2 deg of the truth relative pose of its frames);
  the same among the candidates that pass the native gates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402
import units as U  # noqa: E402
from ours import rotz  # noqa: E402


def ours_rows(variant: str, name: str, ctx) -> dict:
    out = dict(first=0, pick=0, top5=0)
    for line in open(C.LAM / 'ours' / variant / f'{name}.jsonl'):
        r = json.loads(line)
        i = int(r['query'])
        if not ctx.u['positive'][i] or 'grp_t' not in r:
            continue
        r5 = ctx.refs5(i)
        E5 = ctx.expected(i, False, r5)
        T_lev_S = np.eye(4)
        T_lev_S[:3] = np.asarray(r['T_lev_S'])
        labs = []
        for t, yaw in list(zip(r['grp_t'], r['grp_yaw']))[:5]:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rotz(yaw), t
            labs.append(E.label_of(*E.best_error(T @ T_lev_S, E5)))
        out['first'] += labs[0] == 'found'
        out['top5'] += 'found' in labs
        out['pick'] += labs[int(r['pick'])] == 'found' if r.get('pick') is not None and r['pick'] < len(labs) else 0
    return out


def okvis_rows(name: str, ctx) -> dict:
    info = ctx.info
    lg, _ = E.okvis_log(info['query'])
    lg = lg[(lg['kind'] == 0) & (lg['stage'] == 5)].sort_values('t_ns').reset_index(drop=True)
    t = lg['t_ns'].to_numpy(np.int64)
    T_new, ok_new = U.truth_at(ctx.Q, t)
    T_old, ok_old = U.truth_at(ctx.M, lg['old_t_ns'].to_numpy(np.int64))
    rel = C.T_of(lg[['px', 'py', 'pz']].to_numpy(float), lg[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    good = np.zeros(len(lg), bool)
    for j in range(len(lg)):
        if ok_new[j] and ok_old[j]:
            Ex = C.inv(T_old[j][None])[0] @ T_new[j]
            good[j] = E.label_of(float(np.linalg.norm(rel[j][:3, 3] - Ex[:3, 3])),
                                 float(E.rot_deg(Ex[:3, :3].T @ rel[j][:3, :3]))) == 'found'
    fixed = lg['pass_fixed'].to_numpy() == 1
    out = dict(any_verified=0, native_gates=0)
    for i in np.flatnonzero(ctx.u['positive']):
        ti = int(ctx.u['t_ns'][i])
        a, b = np.searchsorted(t, ti - 1_000_000_000, side='right'), np.searchsorted(t, ti, side='right')
        out['any_verified'] += bool(good[a:b].any())
        out['native_gates'] += bool((good[a:b] & fixed[a:b]).any())
    return out


def main():
    variant = sys.argv[1]
    names = sys.argv[2:] or [p.stem for p in sorted(C.UNITS.glob('*.json'))
                             if json.loads(p.read_text())['kind'] == 'within']
    for name in names:
        if not (C.LAM / 'ours' / variant / f'{name}.jsonl').exists():
            continue
        ctx = E.Ctx(name)
        pos = int(ctx.u['positive'].sum())
        if not pos:
            continue
        o = ours_rows(variant, name, ctx)
        k = okvis_rows(name, ctx) if ctx.info['kind'] == 'within' else {}
        print(json.dumps(dict(unit=name, positives=pos, ours_first_group_found=o['first'], ours_pick_found=o['pick'],
                              ours_found_in_first5=o['top5'], okvis_true_candidate_verified=k.get('any_verified'),
                              okvis_true_candidate_native_gates=k.get('native_gates'))))


if __name__ == '__main__':
    main()
