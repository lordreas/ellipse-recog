"""Query-against-map matrices of KITTI 00, stage-1 split (docs/benchmark_plots.md, part 2).

  plots_matrix.py groups   run the frozen stage-1 ours once more with engine.groups = 50 (no other value changed) and
                           store the group lists (position, votes, count) per query; GPU (take the GPU lock)
  plots_matrix.py plot     ground truth, our vote, BEVPlace++ and Scan Context descriptor distance (reads truth)

Rows: the stage-1 queries (frames 3200 to the end); columns: the 2 m map keyframes of frames 0-2999 (the map of ours).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / 'spires_baselines'))
sys.path.insert(0, str(S / 'kitti_baselines'))
sys.path.insert(0, str(S / 'lidar_benchmarks'))
import kitti as K  # noqa: E402
import data as Dm  # noqa: E402

SEQ = '00'
W = Dm.OUT / 'matrix_kitti00'
FIG = Dm.OUT / 'figures'
GROUPS = W / 'groups50.jsonl'


def cmd_groups():
    import tomllib
    import run_kitti as R
    from ellipse_recog.api import make_method
    W.mkdir(parents=True, exist_ok=True)
    wd = W / 'map'                                     # a copy: the stored stage-1 map stays untouched
    if not wd.exists():
        shutil.copytree(K.OUT / 'maps' / 'ours' / SEQ / 'map', wd)
    p = dict(tomllib.loads(R.CONFIG.read_text())['methods']['ours_gpu_tri_comb'])
    p['engine'] = dict(p['engine'], groups=50)
    m = make_method(p.pop('method'), p)
    m.load_map(wd)
    with open(GROUPS, 'w') as f:
        for i in K.query_frames(SEQ):
            t0 = time.perf_counter()
            est = m.localize(R._frame(f'kitti{SEQ}_{int(i)}', K.scan(SEQ, int(i))), None)
            d = est.debug
            gt = d.get('group_t')
            f.write(json.dumps(dict(frame=int(i), wall_s=time.perf_counter() - t0,
                                    t=[] if gt is None else np.asarray(gt, float).round(3).tolist(),
                                    votes=[] if gt is None else np.asarray(d['group_votes'], float).tolist(),
                                    count=[] if gt is None else np.asarray(d['group_count'], float).tolist())) + '\n')
    print('wrote', GROUPS)


def sc_matrix(A, B):
    """Scan Context distance (methods/scan_context.sc_distance) of every query against every entry, exact."""
    def norm(x):
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return np.where(n > 0, x / np.where(n > 0, n, 1), 0).astype(np.float32), (n[:, 0] > 0).astype(np.float32)
    a, am = norm(A)
    b, bm = norm(B)
    nq, R, C = a.shape
    best = np.full((nq, len(b)), -np.inf, np.float32)
    bf, bmf = b.reshape(len(b), -1), bm
    for s in range(C):
        ar = np.roll(a, s, axis=2).reshape(nq, -1)
        num = ar @ bf.T
        n = np.roll(am, s, axis=1) @ bmf.T
        best = np.maximum(best, np.where(n > 0, num / np.maximum(n, 1), 0))
    return 1.0 - best


def panel(M, name, title, cmap, label, log=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=1, vmax=max(M.max(), 2)) if log else None
    im = ax.imshow(np.where(M > 0, M, np.nan) if log else M, aspect='auto', interpolation='nearest', cmap=cmap, norm=norm)
    ax.set_xlabel('map keyframe')
    ax.set_ylabel('query')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=label)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', FIG / name)


def cmd_plot():
    from scipy.spatial import cKDTree
    P = K.poses(SEQ)
    kf = K.map_frames(SEQ)[K.keyframes_2m(SEQ)]
    q = K.query_frames(SEQ)
    X = P[kf, :3, 3]
    Q = P[q, :3, 3]
    gt = (np.linalg.norm(Q[:, None] - X[None], axis=2) < 5.0).astype(float)
    panel(gt, 'matrix_kitti00_truth', 'KITTI 00: ground truth (within 5 m)', 'Greys', 'revisit')

    tree = cKDTree(X)
    V = np.zeros((len(q), len(kf)))
    rows = {r['frame']: r for r in map(json.loads, GROUPS.read_text().splitlines())}
    for a, i in enumerate(q):
        r = rows[int(i)]
        if not r['t']:
            continue
        j = tree.query(np.asarray(r['t']))[1]
        np.maximum.at(V[a], j, np.asarray(r['votes']))
    panel(V, 'matrix_kitti00_ours', 'KITTI 00: our vote', 'Greys', 'votes (log scale)', log=True)

    root = Dm.OUT / 'kitti_lc' / 'desc'
    z = np.load(root / 'bevplace' / SEQ / 'bevplace.npz')
    G = z['G'].astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    panel(1.0 - G[q] @ G[kf].T, 'matrix_kitti00_bevplace', 'KITTI 00: BEVPlace++ descriptor distance',
          'Greys_r', 'cosine distance')
    sc = np.load(root / 'sc' / SEQ / 'sc.npy')
    panel(sc_matrix(sc[q], sc[kf]), 'matrix_kitti00_sc', 'KITTI 00: Scan Context distance', 'Greys_r',
          'Scan Context distance')


if __name__ == '__main__':
    {'groups': cmd_groups, 'plot': cmd_plot}[sys.argv[1]]()
