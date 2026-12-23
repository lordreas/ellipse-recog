"""False-answer audit, section 10.2 (docs/fp_audit.md): MulRan DCC03 frame 2795 (single scan, loop closure). Evaluation
only. GICP of the query scan against the map scans at the answered place (start: the answer) and against its
neighbour scan 2794 (start: the truth), with the schedule and fitness of scripts/paper_tables/truth_check.py;
top view of the map scans and the landmarks at the answered pose."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
import fp_frames as F  # noqa: E402
import truth_check as TC  # noqa: E402
import data as Dm  # noqa: E402

SEQ, FRAME = 'DCC03', 2795


def reg(D, j, X0, frame=FRAME):
    import small_gicp
    from scipy.spatial import cKDTree
    tgt = D.scan(SEQ, j).astype(np.float64)
    src = D.scan(SEQ, frame).astype(np.float64)
    srcd = small_gicp.voxelgrid_sampling(src, 0.25).points()[:, :3]
    tree = cKDTree(small_gicp.voxelgrid_sampling(tgt, 0.25).points()[:, :3])
    X, conv, inl = TC.register(tgt, src, X0)
    return dict(map_frame=int(j), fit_start=TC.fitness(tree, srcd, X0)[0], fit=TC.fitness(tree, srcd, X)[0],
                move=float(np.linalg.norm(X[:3, 3] - X0[:3, 3])), move_deg=TC.rot_deg(X0[:3, :3].T @ X[:3, :3]),
                converged=conv), X


def main():
    D = Dm.dataset('mulran')
    P = D.poses(SEQ)
    f = F.load()
    r = f[(f['set'] == 'mlc') & (f['row'] == 'ours_uf') & (f['seq'] == SEQ) & (f['frame'] == FRAME)].iloc[0]
    Ta, Tq = np.asarray(r['est'], float).reshape(4, 4), P[FRAME]
    out = dict(truth=Tq[:3, 3].tolist(), answer=Ta[:3, 3].tolist())
    d = np.linalg.norm(P[:FRAME, :2, 3] - Ta[:2, 3], axis=1)
    near = np.argsort(d)[:40]
    visits = sorted({int(j) for j in near if d[j] < 3.0})
    out['map_frames_within_3m_of_answer'] = visits
    dt = np.linalg.norm(P[:FRAME - 300, :2, 3] - Tq[:2, 3], axis=1)
    out['nearest_earlier_frame_to_truth'] = [int(dt.argmin()), float(dt.min())]
    rows = []
    for j in (int(near[0]), int(min(visits, key=lambda k: abs(k - 2608))) if visits else None):
        if j is None:
            continue
        rec, X = reg(D, j, np.linalg.inv(P[j]) @ Ta)
        rec['start'] = 'answer'
        rows.append(rec)
    rec, _ = reg(D, FRAME - 1, np.linalg.inv(P[FRAME - 1]) @ Tq)
    rec['start'] = 'truth (neighbour scan)'
    rows.append(rec)
    out['registrations'] = rows
    print(json.dumps(out, indent=1))
    (F.OUT / 'dcc03_check.json').write_text(json.dumps(out, indent=1))
    figure(D, P, Ta, Tq, int(near[0]))


def figure(D, P, Ta, Tq, j):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import lc as L
    from ellipse_recog.landmarks.base import Landmarks
    ex = L.unified('ours_uf', 'mulran').m.extract

    def lms(k):
        p = ex.path(D.uid(SEQ, k))
        return Landmarks.load(p) if p.exists() else ex(L._frame(D.uid(SEQ, k), D.scan(SEQ, k)))

    def world(T, x):
        return x @ T[:3, :3].T + T[:3, 3]

    fig, ax = plt.subplots(figsize=(7, 7))
    pm = world(P[j], D.scan(SEQ, j))
    ax.scatter(pm[::3, 0], pm[::3, 1], s=0.2, c='0.75', label=f'map scan {j} (points)')
    lm = lms(j)
    x = world(P[j], np.asarray(lm.xyz))
    t = np.asarray(lm.tag)
    ax.scatter(x[t == 0, 0], x[t == 0, 1], s=30, facecolors='none', edgecolors='k', label='map objects')
    ax.scatter(x[t == 1, 0], x[t == 1, 1], s=8, marker='s', facecolors='none', edgecolors='0.3', label='map corners')
    lq = lms(FRAME)
    y = world(Ta, np.asarray(lq.xyz))
    tq = np.asarray(lq.tag)
    ax.scatter(y[tq == 0, 0], y[tq == 0, 1], s=30, c='tab:red', marker='x', label='query objects at the answered pose')
    ax.scatter(y[tq == 1, 0], y[tq == 1, 1], s=8, c='tab:orange', marker='+', label='query corners at the answered pose')
    c = Ta[:2, 3]
    ax.set_xlim(c[0] - 60, c[0] + 60)
    ax.set_ylim(c[1] - 60, c[1] + 60)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('MulRan DCC03 frame 2795: query at the answered pose on the map')
    ax.legend(loc='lower left', fontsize=7, markerscale=1.5)
    fig.savefig(ROOT / 'docs' / 'figures' / 'fp_audit' / 'mlc_DCC03_2795.png', dpi=80, bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(7, 7))
    pq = world(Tq, D.scan(SEQ, FRAME))
    ax.scatter(pq[::3, 0], pq[::3, 1], s=0.2, c='tab:blue', label='query scan at its true pose')
    ax.scatter(pm[::3, 0] - c[0] + Tq[0, 3], pm[::3, 1] - c[1] + Tq[1, 3], s=0.2, c='0.6',
               label=f'map scan {j}, moved by (truth - answer)')
    ax.set_xlim(Tq[0, 3] - 60, Tq[0, 3] + 60)
    ax.set_ylim(Tq[1, 3] - 60, Tq[1, 3] + 60)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('MulRan DCC03 frame 2795: true place and answered place side by side')
    ax.legend(loc='lower left', fontsize=7, markerscale=20)
    fig.savefig(ROOT / 'docs' / 'figures' / 'fp_audit' / 'mlc_DCC03_2795_places.png', dpi=80, bbox_inches='tight')


if __name__ == '__main__':
    main()
