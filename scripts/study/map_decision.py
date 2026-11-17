"""The decision without a line (docs/night_2026-11-13.md; the rule of ``scripts/study/freeway_decision.py``: count of
the best group at least 3 times the best group more than 5 m away, and a-contrario bound below 0.01) applied
offline to the stored groups of the map variants. The chance level of the bound is measured on each variant's
own map objects (the map folder in the run manifest). Nothing is tuned. Right = the best group (by count) is
within 2 m and 5 deg (x, y, heading) of the truth. Evaluation only (reads the ground truth).

  env -u PYTHONPATH uv run python scripts/study/map_decision.py --runs scale-m-stop-span-val scale-m-thin-val \
      --tag gs_val
Output: data/work/demos/scale/map/<tag>_decision.csv (one row per run, method and set; also printed).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
from vote_decision import chance_p, log10_nfa  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'map'
_MAPS: dict = {}


def one(args):
    f, gt, seed, lmpath = args
    if lmpath not in _MAPS:
        lm = np.load(lmpath)['xyz'].astype(float)
        _MAPS[lmpath] = (cKDTree(lm), lm)
    tree, lm = _MAPS[lmpath]
    z = np.load(f, allow_pickle=True)
    if 'group_count' not in z.files or not len(z['group_count']):
        return dict(at_truth=False, n=int(z['n']) if 'n' in z.files else 0, k=0, k2=0, p=np.nan, H=0, lnfa=0.0)
    gc = z['group_count'].astype(float)
    gt = np.asarray(gt, float).reshape(4, 4)
    b = int(np.argmax(gc))
    gpos = z['group_t_cm'][b] / 100.0
    dyaw = abs((float(z['group_yaw'][b]) - math.atan2(gt[1, 0], gt[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
    at_truth = bool(np.linalg.norm(gpos[:2] - gt[:2, 3]) < 2.0 and dyaw < math.radians(5))
    p = chance_p(tree, lm, gpos, 0.8, np.random.default_rng(seed))
    n, k, H = int(z['n']), int(gc[b]), int(z['vote_total'])
    far = np.linalg.norm(z['group_t_cm'][:, :2] / 100 - gpos[:2], axis=1) > 5
    k2 = int(gc[far].max()) if far.any() else 0
    return dict(at_truth=at_truth, n=n, k=k, k2=k2, p=p, H=H, lnfa=log10_nfa(k, n, p, H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        rd = work_root() / 'runs' / run
        man = json.loads((rd / 'manifest.json').read_text())
        d = load_results(rd)
        for meth, g in d.groupby('method'):
            lmpath = str(Path(man['maps'][meth]['map_dir']) / 'landmarks.npz')
            g = g.reset_index(drop=True)
            jobs = [(str(rd / 'debug' / meth / f'{r.uid}.npz'), r.gt, i, lmpath) for i, r in enumerate(g.itertuples())]
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(one, jobs, chunksize=32))
            for r, v in zip(g.itertuples(), res):
                te, re_ = (float(r.te) if r.te is not None else np.nan), (float(r.re) if r.re is not None else np.nan)
                rows.append(dict(run=run, method=meth, set=r.set, uid=r.uid,
                                 line_found=bool(r.est is not None and te <= 2 and re_ <= 5),
                                 line_answer=r.est is not None, **v))
    d = pd.DataFrame(rows)
    d['nfa_answer'] = (d.k >= 3 * d.k2.clip(lower=1)) & (d.k > 0) & (d.lnfa < math.log10(0.01))
    out = []
    for (run, meth, st), g in d.groupby(['run', 'method', 'set']):
        out.append(dict(run=run, method=meth, set=st, n=len(g), top_at_truth=int(g.at_truth.sum()),
                        line_right=int(g.line_found.sum()), line_other=int((g.line_answer & ~g.line_found).sum()),
                        nfa_right=int((g.nfa_answer & g.at_truth).sum()),
                        nfa_wrong=int((g.nfa_answer & ~g.at_truth).sum())))
    t = pd.DataFrame(out)
    d.to_csv(OUT / f'{a.tag}_decision_queries.csv', index=False)
    t.to_csv(OUT / f'{a.tag}_decision.csv', index=False)
    tot = t.assign(inmap=~t.set.isin(['E', 'FE', 'FN'])).groupby(['run', 'method', 'inmap'])[
        ['n', 'top_at_truth', 'line_right', 'line_other', 'nfa_right', 'nfa_wrong']].sum()
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(tot.to_string())


if __name__ == '__main__':
    main()
