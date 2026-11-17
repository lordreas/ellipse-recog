"""The decision without a line as the engine applies it (core/decision.py: decide_nfa with the chance table of
the map), offline on the stored groups of every Boreas run of the frozen triples and quads. Ground truth only
for the evaluation. Compared: the frozen line (status of the stored run), the rule as the engine applies it
(number of tested poses at least the number of map views), the rule of the study (candidates alone), and
each of its two parts alone. Runs of the kernel methods are not here: their debug files hold no groups.
"Right" = the top group is within 2 m and 5 deg of the truth (x, y, heading).
  env -u PYTHONPATH uv run python scripts/study/decision_check.py
Output: data/work/demos/vote_study/decision_check.csv (per query), decision_check_table.csv (per run group, set)
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.core import decision as D  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

MAPS = {'outbound': REPO / 'data/work/maps/outbound/ours-681279b46ff1/landmarks.npz',
        'freeway': REPO / 'data/work/maps/freeway/ours-681279b46ff1/landmarks.npz'}
# label -> (map, method, runs, not-in-map sets)
GROUPS = {
    'Glen Shields validation, triples': ('outbound', 'ours_engine_tri', ['engine-tri-val'], {'E'}),
    'Glen Shields test, triples': ('outbound', 'ours_engine_tri', ['engine-tri-test-ab', 'engine-tri-test-c', 'engine-tri-test-de'], {'E'}),
    'Glen Shields validation, quads': ('outbound', 'ours_engine', ['engine-val'], {'E'}),
    'Freeway, triples': ('freeway', 'ours_engine_tri', ['freeway-tri', 'freeway-tri-fc'], {'FN'}),
    'Freeway, quads': ('freeway', 'ours_engine', ['freeway-quad', 'freeway-quad-fc'], {'FN'}),
}
VIEWS = {'outbound': 2237, 'freeway': 22003}                # map keyframes (views)
TABLE = {}


def one(args):
    f, gt, map_name = args
    if map_name not in TABLE:
        TABLE[map_name] = D.chance_table(np.load(MAPS[map_name])['xyz'].astype(float), 0.8, workers=1)
    z = np.load(f, allow_pickle=True)
    if 'group_count' not in z.files or not len(z['group_count']) or 'vote_total' not in z.files:
        return None
    cnt = z['group_count'].astype(float)
    votes = z['group_votes'].astype(float) if 'group_votes' in z.files else np.zeros(len(cnt))
    t = z['group_t_cm'].astype(float) / 100.0
    gt = np.asarray(gt, float).reshape(4, 4)
    n, H = int(z['n']), int(z['vote_total'])
    top = int(np.lexsort((-votes, -cnt))[0])
    p = D.chance_at(TABLE[map_name], t[top])
    best, score, det = D.decide_nfa(cnt, votes, t, n, H, p)                       # the rule of the study
    floor, _, _ = D.decide_nfa(cnt, votes, t, n, H, p, min_tests=VIEWS[map_name])   # the engine's default
    gyaw = math.atan2(gt[1, 0], gt[0, 0])
    dyaw = abs((float(z['group_yaw'][top]) - gyaw + np.pi) % (2 * np.pi) - np.pi)
    at_truth = bool(np.linalg.norm(t[top, :2] - gt[:2, 3]) < 2.0 and dyaw < math.radians(5))
    return dict(at_truth=at_truth, n=n, k=int(cnt[top]), k2=det['count_far'], p=p, H=H, lnfa=det['log10_nfa'],
                ratio_ok=det['ratio_ok'], bound_ok=det['bound_ok'], nfa_ok=best is not None,
                engine_ok=floor is not None)


if __name__ == '__main__':
    rows = []
    for label, (map_name, meth, runs, absent) in GROUPS.items():
        df = pd.concat([load_results(REPO / 'data/work/runs' / r).assign(run=r) for r in runs], ignore_index=True)
        df = df[df.method == meth].drop_duplicates('uid').reset_index(drop=True)
        jobs = [(str(REPO / 'data/work/runs' / r.run / 'debug' / meth / f'{r.uid}.npz'), r.gt, map_name) for r in df.itertuples()]
        ok = [Path(j[0]).exists() for j in jobs]
        with ProcessPoolExecutor(4) as ex:
            res = iter(list(ex.map(one, [j for j, o in zip(jobs, ok) if o], chunksize=64)))
        for r, o in zip(df.itertuples(), ok):
            v = next(res) if o else None
            base = dict(group=label, method=meth, set=r.set, uid=r.uid, in_map=r.set not in absent, line_ok=r.status == 'ok',
                        te=r.te, re=r.re)
            rows.append({**base, **(v or dict(at_truth=False, n=0, k=0, k2=0, p=np.nan, H=0, lnfa=0.0, ratio_ok=False,
                                              bound_ok=False, nfa_ok=False, engine_ok=False))})
    d = pd.DataFrame(rows)
    out = REPO / 'data/work/demos/vote_study'
    d.to_csv(out / 'decision_check.csv', index=False)
    tab = []
    for (label, st), g in d.groupby(['group', 'set'], sort=False):
        r = dict(group=label, set=st, queries=len(g), top_at_truth=int(g.at_truth.sum()))
        for name, acc in (('line', g.line_ok), ('no_line', g.engine_ok), ('study', g.nfa_ok), ('ratio_only', g.ratio_ok),
                          ('bound_only', g.bound_ok)):
            r[f'{name}_right'] = int((acc & g.at_truth).sum())
            r[f'{name}_wrong'] = int((acc & ~g.at_truth).sum())
        tab.append(r)
    tab = pd.DataFrame(tab).sort_values(['group', 'set'])
    tab.to_csv(out / 'decision_check_table.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200):
        print(tab.to_string(index=False))
        w = d[(d.nfa_ok | d.engine_ok) & ~d.at_truth]
        print('\nanswers of the rule that are not at the truth:', len(w))
        print(w[['group', 'set', 'uid', 'n', 'k', 'k2', 'p', 'H', 'lnfa', 'line_ok', 'nfa_ok', 'engine_ok']].to_string(index=False))
        print('\np of the table: median per group')
        print(d.groupby('group').p.median().to_string())
