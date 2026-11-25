"""ORACLE (evaluation only; tune): per query the votes of the true vote bin (the best bin within one cell and one
heading step of the truth, run_piece's votes_true) and of the 512th chosen bin of the piece that holds the truth
(agent "key", lead's request for the take-12 runs). Medians and the number of queries whose true bin has more votes
than the 512th chosen bin (it can then be chosen) per run.

    env -u PYTHONPATH uv run python scripts/aerial/ky_binvotes.py <tag> ...
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ellipse_recog.aerial import pieces as PC  # noqa: E402

RUNS = os.path.join(os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work'), 'demos/aerial/pieces_runs')
for tag in sys.argv[1:]:
    meta = json.load(open(f'{RUNS}/{tag}/meta.json'))
    st = int(meta['strips'][0])
    q = np.load(f'{RUNS}/{tag}/s{st}/queries.npz')
    grid = PC.PieceGrid(meta['lo'], meta['hi'], 2 * meta['half'] + 1.0 if meta['single'] else meta['size'])
    pid = grid.index(np.asarray(q['t'])[:, :2])
    vt, v512, ch = np.full(len(pid), -1), np.full(len(pid), -1), np.zeros(len(pid), int)
    for p in np.unique(pid):
        f = f'{RUNS}/{tag}/s{st}/{p:04d}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        k = np.flatnonzero(pid == p)
        vt[k] = z['votes_true'][k]
        B = z['g_bvotes'].shape[1]
        v512[k] = z['g_bvotes'][k, min(511, B - 1)]
        ch[k] = z['chosen'][k]
    ok = vt >= 0
    print(f'{tag}: {int(ok.sum())} queries; true bin votes median {np.median(vt[ok]):.1f} (quartiles '
          f'{np.percentile(vt[ok], 25):.0f} / {np.percentile(vt[ok], 75):.0f}); 512th chosen bin votes median '
          f'{np.median(v512[ok]):.1f}; true bin above the 512th: {int((vt[ok] > v512[ok]).sum())}; '
          f'true bin with 0 votes: {int((vt[ok] == 0).sum())}')
