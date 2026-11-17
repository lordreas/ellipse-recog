"""The decision without a line (docs/night_2026-11-13.md: ratio rule and a-contrario bound) applied offline to
the stored groups of the freeway runs (triples and quads, all sets). Nothing is tuned here: ratio 3, 5 m and
eps 0.01 as in `vote_decision.py`. "Right" = the top group is within 2 m and 5 deg of the truth (x, y, heading).
  env -u PYTHONPATH uv run python scripts/study/freeway_decision.py
Output: data/work/demos/vote_study/freeway.csv (and printed)
"""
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
from ellipse_recog.eval.runner import load_results  # noqa: E402

RUNS = {'ours_engine_tri': ['freeway-tri', 'freeway-tri-fc'], 'ours_engine': ['freeway-quad', 'freeway-quad-fc']}
LM = np.load(REPO / 'data/work/maps/freeway/ours-681279b46ff1/landmarks.npz')['xyz'].astype(float)
TREE = None


def one(args):
    global TREE
    if TREE is None:
        TREE = cKDTree(LM)
    f, gt, seed = args
    z = np.load(f, allow_pickle=True)
    gc = z['group_count'].astype(float)
    if not len(gc):
        return None
    gt = np.asarray(gt, float).reshape(4, 4)
    b = int(np.argmax(gc))
    gpos = z['group_t_cm'][b] / 100.0
    gyaw = math.atan2(gt[1, 0], gt[0, 0])
    dyaw = abs((float(z['group_yaw'][b]) - gyaw + np.pi) % (2 * np.pi) - np.pi)
    at_truth = bool(np.linalg.norm(gpos[:2] - gt[:2, 3]) < 2.0 and dyaw < math.radians(5))
    p = chance_p(TREE, LM, gpos, 0.8, np.random.default_rng(seed))
    n, k, H = int(z['n']), int(gc[b]), int(z['vote_total'])
    far = np.linalg.norm(z['group_t_cm'][:, :2] / 100 - gpos[:2], axis=1) > 5
    k2 = int(gc[far].max()) if far.any() else 0
    return dict(at_truth=at_truth, n=n, k=k, k2=k2, p=p, H=H, lnfa=log10_nfa(k, n, p, H))


rows = []
for meth, runs in RUNS.items():
    df = pd.concat([load_results(REPO / 'data/work/runs' / r).assign(run=r) for r in runs], ignore_index=True)
    df = df[df.method == meth].drop_duplicates('uid').reset_index(drop=True)
    jobs = [(str(REPO / 'data/work/runs' / r.run / 'debug' / meth / f'{r.uid}.npz'), r.gt, i) for i, r in enumerate(df.itertuples())]
    ok = [Path(j[0]).exists() for j in jobs]
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(one, [j for j, o in zip(jobs, ok) if o], chunksize=64))
    it = iter(res)
    for r, o in zip(df.itertuples(), ok):
        v = next(it) if o else None
        base = dict(method=meth, set=r.set, uid=r.uid, sequence=r.sequence, lidar_stamp=r.lidar_stamp, line_ok=r.status == 'ok', te=r.te, re=r.re)
        rows.append({**base, **(v or dict(at_truth=False, n=0, k=0, k2=0, p=np.nan, H=0, lnfa=0.0))})
d = pd.DataFrame(rows)
d.to_csv(REPO / 'data/work/demos/vote_study/freeway.csv', index=False)
d['ratio'] = (d.k >= 3 * d.k2.clip(lower=1)) & (d.k > 0)
d['ratio_nfa'] = d.ratio & (d.lnfa < math.log10(0.01))
d['nfa'] = (d.lnfa < math.log10(0.01)) & (d.k > 0)
out = []
for (meth, st), g in d.groupby(['method', 'set']):
    r = dict(method=meth, set=st, n=len(g), top_at_truth=int(g.at_truth.sum()))
    for rule in ('line_ok', 'ratio', 'ratio_nfa', 'nfa'):
        a = g[rule]
        r[f'{rule}_right'] = int((a & g.at_truth).sum())
        r[f'{rule}_wrong'] = int((a & ~g.at_truth).sum())
    out.append(r)
t = pd.DataFrame(out)
with pd.option_context('display.width', 250, 'display.max_columns', 30):
    print(t.to_string(index=False))

q = pd.read_csv(REPO / 'configs/splits/freeway/queries.csv')[['sequence', 'lidar_stamp', 'near_map_m']].drop_duplicates(['sequence', 'lidar_stamp'])
d = d.merge(q, on=['sequence', 'lidar_stamp'], how='left')
for meth in RUNS:
    for st in ('FN', 'FE'):
        g = d[(d.method == meth) & (d.set == st)]
        a = g[g.ratio_nfa & g.at_truth]
        w = g[g.ratio_nfa & ~g.at_truth]
        print(meth, st, 'accepted at truth:', len(a), 'distance to the map (m) min/median/max:', a.near_map_m.min(), a.near_map_m.median(), a.near_map_m.max(),
              '| sequences:', dict(a.sequence.value_counts()), '| k median', a.k.median(), 'k2 median', a.k2.median())
        if len(w):
            print('   WRONG:', w[['sequence', 'lidar_stamp', 'near_map_m', 'n', 'k', 'k2', 'lnfa']].to_string(index=False))
    g = d[(d.method == meth) & (d.set == 'FN')]
    print(meth, 'FN all: distance to the map quantiles 0/10/50/90:', g.near_map_m.quantile([0, .1, .5, .9]).round(0).tolist(),
          '| top group at truth:', g[g.at_truth].near_map_m.describe()[['min', '50%', 'max']].round(0).tolist())
