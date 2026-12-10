"""Query-against-map matrices of KITTI 00 (global-localisation split) for the Notion page "LiDAR place recognition
ablations": ground truth, ours in the final design (vote of the engine) and the baselines with a stored global
descriptor (BEVPlace++, EgoNN, Scan Context). Same rows and columns as scripts/lidar_benchmarks/plots_matrix.py:
rows = the queries (frames 3200 to the end), columns = the 2 m map keyframes of frames 0-2999. Ours: the votes of a
pose group are drawn at every map keyframe within 5 m of the group's position (the rule of the ground-truth panel;
the nearest keyframe when none is within 5 m), the largest value where groups overlap. Every panel: linear grey scale
from the smallest to the largest value of the matrix; ours also with a logarithmic scale (matrix_ours_log), which shows
the chance votes at other places (20-80 votes against 500-1,200 at the true place).

  ablations_matrix.py groups   the frozen final design (method ours_uf, config ours_uf_car, stored map of the test run,
                               no value changed) run once more on the queries to store the list of 50 pose groups
                               (position, votes, count); GPU (take the GPU lock); a figure input, no new result
  ablations_matrix.py plot     the figures (reads the ground truth)

Run with KITTI_POSES=semantic (the pose file of the test runs).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

S = Path(__file__).resolve().parents[1]
for p in ('spires_baselines', 'kitti_baselines', 'lidar_benchmarks'):
    sys.path.insert(0, str(S / p))
import kitti as K  # noqa: E402
import data as Dm  # noqa: E402
import plots_matrix as PM  # noqa: E402

SEQ = '00'
OUT = Dm.OUT.parent / '_viz' / 'ablations'
GROUPS = OUT / 'matrix' / 'groups_uf_00.jsonl'


def cmd_groups():
    import run_kitti as R
    m = R.make('ours_uf')
    wd = K.OUT / 'maps' / 'ours_u' / f'u_{SEQ}' / 'map'
    m.load(wd, K.poses(SEQ)[K.map_frames(SEQ)])
    GROUPS.parent.mkdir(parents=True, exist_ok=True)
    first = True
    with open(GROUPS, 'w') as f:
        for i in K.query_frames(SEQ):
            m.query_frame(SEQ, int(i), K.scan(SEQ, int(i)), f'kitti{SEQ}_{int(i)}')
            d = m._last
            if first:
                print('debug keys:', sorted(d.keys()), flush=True)
                first = False
            gt = d.get('group_t')
            row = dict(frame=int(i), t=[] if gt is None else np.asarray(gt, float).round(3).tolist())
            for k in ('group_votes', 'group_count'):
                row[k.split('_')[1]] = [] if gt is None or k not in d else np.asarray(d[k], float).tolist()
            f.write(json.dumps(row) + '\n')
    print('wrote', GROUPS)


def panel(M, name, title, label, vmin=None, vmax=None, cmap='Greys', log=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    if log:                                   # cells without a pose group (0) stay white
        from matplotlib.colors import LogNorm
        im = ax.imshow(np.where(M > 0, M, np.nan), aspect='auto', interpolation='nearest', cmap=cmap,
                       norm=LogNorm(vmin=1, vmax=max(M.max(), 2)))
    else:
        im = ax.imshow(M, aspect='auto', interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlabel('map keyframe')
    ax.set_ylabel('query')
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=label)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png', flush=True)


def cmd_plot():
    from scipy.spatial import cKDTree
    P = K.poses(SEQ)
    kf = K.map_frames(SEQ)[K.keyframes_2m(SEQ)]
    q = K.query_frames(SEQ)
    X, Q = P[kf, :3, 3], P[q, :3, 3]
    gt = (np.linalg.norm(Q[:, None] - X[None], axis=2) < 5.0).astype(float)
    panel(gt, 'matrix_truth', 'Ground truth', 'query within 5 m of the keyframe')

    if GROUPS.exists():
        tree = cKDTree(X)
        V = np.zeros((len(q), len(kf)))
        rows = {r['frame']: r for r in map(json.loads, GROUPS.read_text().splitlines())}
        for a, i in enumerate(q):
            r = rows.get(int(i))
            if not r or not r['t'] or not r['votes']:
                continue
            for t, v in zip(np.asarray(r['t']), r['votes']):      # as the ground truth: every keyframe within 5 m
                j = tree.query_ball_point(t, 5.0) or [tree.query(t)[1]]
                V[a, j] = np.maximum(V[a, j], v)
        np.save(OUT / 'matrix' / 'votes_uf_00.npy', V)
        print('ours: nonzero share', float((V > 0).mean()), 'max', V.max(), 'quantiles of nonzero',
              np.quantile(V[V > 0], [0.5, 0.9, 0.99, 0.999]).round(1))
        panel(V, 'matrix_ours', 'Ours, single scan', 'votes of the pose group')
        panel(V, 'matrix_ours_log', 'Ours, single scan, logarithmic scale', 'votes of the pose group', log=True)

    root = Dm.OUT / 'kitti_lc' / 'desc'
    for m, lab in (('bevplace', 'BEVPlace++'), ('egonn', 'EgoNN'), ('imlpr', 'ImLPR')):
        if not (root / m / SEQ / f'{m}.npz').exists():
            continue
        G = np.load(root / m / SEQ / f'{m}.npz')['G'].astype(np.float32)
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        panel(G[q] @ G[kf].T, f'matrix_{m}', lab, 'cosine similarity of the descriptors')
    sc = np.load(root / 'sc' / SEQ / 'sc.npy')
    panel(1.0 - PM.sc_matrix(sc[q], sc[kf]), 'matrix_sc', 'Scan Context', '1 - Scan Context distance')
    # UniLGL (docs/baseline_unilgl.md): its descriptor table of every frame of the sequence, when it exists
    for f in sorted((Dm.OUT.parent / 'unilgl' / 'desc' / 'release').glob(f'kitti_{SEQ}_s*.npz'))[:1]:
        G = np.load(f)['G'].astype(np.float32)
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        panel(G[q] @ G[kf].T, 'matrix_unilgl', 'UniLGL', 'cosine similarity of the descriptors')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    {'groups': cmd_groups, 'plot': cmd_plot}[sys.argv[1]]()
