"""Explain the wrong answers of the engine on the intra pairs (lead question of 2026-11-12).

For every answered intra query (variant tuned_intra_<seq>): at the ground-truth pose, the query trees that
have a map tree within 0.3 m in XY; the height differences (map minus query) of these pairs fitted by a plane
in the levelled query frame (tilt angle, residual). Then a truth corrected from the trees: one rigid fit of the
XY-matched pairs at the ground-truth pose (the same kind of correction as the session offset of the inter
pairs, now with rotation), and the engine's pose error against it (engine rerun on the query).

Usage: env -u PYTHONPATH uv run python scripts/forest/wrong_analysis.py
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3_treeloc import build_map, engine_config, make_engine  # noqa: E402
from treeloc_data import FOREST, REPO, load_session, relative_error  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.core.types import LandmarkSet  # noqa: E402


def rigid(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.linalg.det(Vt.T @ U.T)])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def main():
    cfg = tomllib.loads((REPO / 'configs/forest/d3_tuned.toml').read_text())
    ecfg = engine_config(cfg['engine'])
    ecfg.extra['keep_votes'] = False
    rows = []
    for seq in ('V03', 'V04'):
        S = load_session('intra', seq)
        o = pd.read_csv(FOREST / 'results' / f'tuned_intra_{seq.lower()}.csv')
        idx = {int(v): k for k, v in enumerate(S.index)}
        ans = o[o.answered & o.in_map]
        for c, grp in ans.groupby(((ans['query'] - 50) // 25) * 25):
            lm = build_map(S, np.arange(int(c)), cfg['map']['merge_radius'], cfg['map']['min_obs'])
            eng = make_engine(lm, ecfg, 'core')
            t2 = cKDTree(lm.x[:, :2])
            for _, r in grp.iterrows():
                qi = idx[int(r['query'])]
                P = S.pose_lev(qi)
                q = S.trees[qi]
                wq = q @ P[:3, :3].T + P[:3, 3]
                d2, j = t2.query(wq[:, :2])
                m = d2 < 0.3
                dz = lm.x[j[m], 2] - wq[m, 2]
                A = np.c_[q[m, 0], q[m, 1], np.ones(m.sum())]
                coef, *_ = np.linalg.lstsq(A, dz, rcond=None)
                res_std = float((dz - A @ coef).std())
                tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
                # truth corrected from the trees: rigid fit of the XY-matched pairs at the GT pose
                Rc, tc = rigid(wq[m], lm.x[j[m]])
                Pc = np.eye(4)
                Pc[:3, :3], Pc[:3, 3] = Rc @ P[:3, :3], Rc @ P[:3, 3] + tc
                res = eng.localize(LandmarkSet(x=q))
                row = dict(seq=seq, query=int(r['query']), map_frames=f'0..{int(c) - 1}', wrong=bool(r['wrong']),
                           te=r['te'], txy=r['txy'], re=r['re'], yaw_deg=r['yaw_deg'], count=r['count'], n=r['n'],
                           xy_match=float(m.mean()), dz_std=float(dz.std()), plane_tilt_deg=tilt,
                           plane_res_std=res_std, truth_corr_angle_deg=float(np.degrees(np.arccos(np.clip(
                               (np.trace(Rc) - 1) / 2, -1, 1)))))
                if res.accepted:
                    Pe = np.eye(4)
                    Pe[:3, :3], Pe[:3, 3] = res.R, res.t
                    e = relative_error(Pe, Pc)
                    row.update(te_corr=e['txyz'], re_corr=e['angle_deg'], same_answer=bool(abs(
                        relative_error(Pe, P)['txyz'] - r['te']) < 1e-6))
                rows.append(row)
            del eng
    d = pd.DataFrame(rows)
    d['wrong_corr'] = (d.te_corr > 1.0) | (d.re_corr > 5.0)
    d['wrong_2d'] = (d.txy > 1.0) | (d.yaw_deg > 5.0)
    d.to_csv(FOREST / 'results' / 'tuned_intra_wrong_analysis.csv', index=False)
    pd.set_option('display.width', 220)
    for seq, g in d.groupby('seq'):
        w = g[g.wrong]
        ok = g[~g.wrong]
        print(f'{seq}: answered in map {len(g)}, wrong {len(w)}; wrong: te {w.te.min():.2f}-{w.te.max():.2f} m, '
              f'txy {w.txy.min():.2f}-{w.txy.max():.2f} m, yaw {w.yaw_deg.max():.2f} deg max, re {w.re.min():.2f}-{w.re.max():.2f} deg')
        for name, s in (('wrong', w), ('correct', ok)):
            print(f'  {name:7s} at GT: XY match {s.xy_match.median():.2f}, height-difference plane tilt median '
                  f'{s.plane_tilt_deg.median():.1f} deg (q10 {s.plane_tilt_deg.quantile(.1):.1f}, q90 '
                  f'{s.plane_tilt_deg.quantile(.9):.1f}), residual {s.plane_res_std.median():.2f} m; '
                  f'truth correction angle median {s.truth_corr_angle_deg.median():.1f} deg')
        print(f'  against the tree-corrected truth: wrong {int(g.wrong_corr.sum())} of {len(g)} '
              f'(re_corr of the former wrong: median {w.re_corr.median():.2f}, max {w.re_corr.max():.2f} deg; '
              f'te_corr max {w.te_corr.max():.2f} m); with the 2D error (1 m, 5 deg): wrong {int(g.wrong_2d.sum())}; '
              f'rerun gives the same answers: {bool(g.same_answer.all())}')


if __name__ == '__main__':
    main()
