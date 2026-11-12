"""Step 3 (item V2): found-again share at the true pose, chance level, and what predicts being found again.

For every ordered pair (map a, query b) of one room (a != b; a == b as a sanity row) and every window length
T and track filter ``min_obs``: per query window the landmark count, the found-again share at the true pose
(3-sigma covariance gate, fixed radii 0.05 / 0.1 / 0.2 m) and the chance level (``core/diagnose.chance_level``,
50 wrong poses). Per query landmark: observations inside the window and over the run, quality, hit (0.1 m).

Usage: env -u PYTHONPATH uv run python scripts/vio/diag.py --source standin --T 3 5 --min-obs 2 3 4 6
Output: data/work/demos/euroc/diag/<source>_<version>/{queries.csv, landmarks.csv, summary.json}
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402
from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402

RADII = (0.05, 0.1, 0.2)


def available(source: str) -> list[str]:
    out = []
    for s in E.SEQS:
        if source in ('okvis', 'auto') and (E.okvis_dir(s) / 'landmarks.csv').exists():
            out.append(s)
        elif source in ('standin', 'auto') and list(E.standin_dir(s).glob('*final_map.g2o')):
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='auto')
    ap.add_argument('--version', default='final', choices=['final', 'causal'])
    ap.add_argument('--T', type=float, nargs='+', default=[3.0, 5.0])
    ap.add_argument('--min-obs', type=int, nargs='+', default=[2, 3, 4, 6])
    ap.add_argument('--map-min-obs', type=int, default=3)
    ap.add_argument('--stride', type=float, default=2.0, help='seconds between query window ends')
    ap.add_argument('--chance-samples', type=int, default=20)
    ap.add_argument('--chance-samples-cov', type=int, default=5)
    ap.add_argument('--max-sd', type=float, default=0.3, help='drop landmarks with a larger largest sd (map, query)')
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    seqs = args.seqs or available(args.source)
    S = {s: Seq(s, args.source) for s in seqs}
    maps = {s: S[s].map_set(args.map_min_obs, max_sd=args.max_sd) for s in seqs}
    trees = {s: cKDTree(maps[s].x) for s in seqs}
    rows, lrows = [], []
    for a, b in itertools.product(seqs, seqs):
        if E.room(a) != E.room(b):
            continue
        m = maps[a]
        for T in args.T:
            ends = S[b].window_ends(T, args.stride)
            for mo in args.min_obs:
                for t_end in ends:
                    q = S[b].query(t_end, T, mo, args.version, map_seq=S[a], max_sd=args.max_sd)
                    if q is None or q.true_T is None:
                        continue
                    R, t = q.true_T[:3, :3], q.true_T[:3, 3]
                    r = dict(map=a, query=b, self=a == b, T=T, min_obs=mo, t_end=q.t_end, n=len(q.set))
                    g = found_again(q.set, m, R, t, tree=trees[a])
                    r['share_3sig'] = g['share']
                    for rad in RADII:
                        f = found_again(q.set, m, R, t, radius=rad, tree=trees[a])
                        r[f'share_{rad}'] = f['share']
                        if rad == 0.1:
                            hit = f['hit']
                    if len(q.set) >= 4:
                        for rad in RADII:
                            c = chance_level(q.set, m, radius=rad, samples=args.chance_samples)
                            r[f'chance_{rad}'], r[f'chance_max_{rad}'] = c['mean'], c['max']
                        c = chance_level(q.set, m, samples=args.chance_samples_cov)
                        r['chance_3sig'], r['chance_max_3sig'] = c['mean'], c['max']
                    rows.append(r)
                    if a != b:
                        for i in range(len(q.set)):
                            lrows.append(dict(map=a, query=b, T=T, min_obs=mo, t_end=q.t_end, n_win=int(q.n_win[i]),
                                              n_tot=int(q.n_tot[i]), quality=float(q.quality[i]),
                                              range=float(np.linalg.norm(q.set.x[i])),
                                              sd=float(np.sqrt(np.linalg.eigvalsh(q.set.cov[i])[-1])),
                                              hit=bool(hit[i])))
            print(a, b, T, 'done', flush=True)
    out = E.WORK / 'diag' / (f"{S[seqs[0]].source}_{args.version}" + (f"_{args.tag}" if args.tag else ''))
    out.mkdir(parents=True, exist_ok=True)
    df, dl = pd.DataFrame(rows), pd.DataFrame(lrows)
    df.to_csv(out / 'queries.csv', index=False)
    dl.to_csv(out / 'landmarks.csv', index=False)
    cols = ['n', 'share_3sig', 'chance_3sig'] + [f'share_{r}' for r in RADII] + [f'chance_{r}' for r in RADII]
    summ = df.groupby(['self', 'T', 'min_obs'])[cols].mean().round(3)
    print(summ.to_string())
    by_room = df[~df['self']].assign(room=lambda d: d['map'].str[:2]).groupby(['room', 'T', 'min_obs'])[cols].mean().round(3)
    print(by_room.to_string())
    if len(dl):
        dl['n_win_bin'] = pd.cut(dl['n_win'], [0, 2, 3, 4, 6, 10, 20, 1000])
        print(dl.groupby('n_win_bin', observed=True)['hit'].agg(['mean', 'size']).round(3).to_string())
        dl['n_tot_bin'] = pd.cut(dl['n_tot'], [0, 3, 5, 10, 20, 50, 1e6])
        print(dl.groupby('n_tot_bin', observed=True)['hit'].agg(['mean', 'size']).round(3).to_string())
        dl['q_bin'] = pd.qcut(dl['quality'], 5, duplicates='drop')
        print(dl.groupby('q_bin', observed=True)['hit'].agg(['mean', 'size']).round(3).to_string())
        dl['range_bin'] = pd.cut(dl['range'], [0, 1, 2, 3, 4, 6, 100])
        print(dl.groupby('range_bin', observed=True)['hit'].agg(['mean', 'size']).round(3).to_string())
    (out / 'summary.json').write_text(json.dumps(dict(
        args=vars(args), source=S[seqs[0]].source,
        fits={s: dict(rmse=S[s].fit['rmse'], max=S[s].fit['max']) for s in seqs},
        by_self_T_minobs=json.loads(summ.reset_index().to_json(orient='records')),
        by_room=json.loads(by_room.reset_index().to_json(orient='records'))), indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
