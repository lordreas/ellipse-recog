"""Found-again share of the SAM + CLIP objects (item V7) against the OKVIS landmarks, same queries.

For every query window (the query list of ``run_engine.py``: 3 s windows, 3 s apart, ending at keyframes with
ground truth) and every map of the same recording group (V1 in V1, V2 in V2, MH in MH, map != query), the query
objects are moved into the map frame with the true pose; found again = a map object within r (also one-to-one).
Chance: the same share at random wrong poses (``core.diagnose.chance_level``: random heading, centroid on a random
map object). CLIP: cosine of the found-again pairs against the cosine to a random map object.
Objects from the [sets] table of ``configs/euroc/objects.toml``; the same numbers for the OKVIS landmarks of the
[sets] table of ``configs/euroc/radius.toml``.

Usage: env -u PYTHONPATH uv run python scripts/vio/objects_found.py --seqs V1_01_easy V1_02_medium V1_03_difficult
       [--sets obj_link_d=0.2 ...] [--name tag]
Output: data/work/demos/euroc/objects/found_<name>.csv and a summary per room on stdout
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq, build_map, build_query  # noqa: E402
from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402

RADII = (0.1, 0.2, 0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='+', required=True)
    ap.add_argument('--sets', nargs='*', default=[])
    ap.add_argument('--name', default='default')
    ap.add_argument('--landmarks', action='store_true', help='also the OKVIS landmarks')
    ap.add_argument('--chance', type=int, default=50, help='random poses per query (0: none)')
    args = ap.parse_args()
    base = tomllib.loads((E.REPO / 'configs' / 'euroc' / 'radius.toml').read_text())['sets']
    obj = tomllib.loads((E.REPO / 'configs' / 'euroc' / 'objects.toml').read_text())['sets']
    for kv in args.sets:
        k, v = kv.split('=', 1)
        obj[k] = json.loads(v)
    S = {s: Seq(s, 'okvis') for s in args.seqs}
    fronts = [('objects', obj)] + ([('landmarks', base)] if args.landmarks else [])
    maps = {(f, a): build_map(S[a], sd) for f, sd in fronts for a in S}
    rows = []
    for b in S:
        ends = S[b].window_ends(3.0, 3.0, 'final')
        for t in ends:
            if not S[b].has_truth(t):
                continue
            for a in S:
                if a == b or E.room(a) != E.room(b):
                    continue
                for f, sd in fronts:
                    m = maps[(f, a)]
                    q = build_query(S[b], int(t), sd, S[a])
                    r = dict(query=f'{b}@{int(t)}', map=a, room=E.room(b), front=f, n=0 if q is None else len(q.set),
                             n_map=len(m))
                    if q is None or len(q.set) == 0 or q.true_T is None or len(m) == 0:
                        rows.append(r)
                        continue
                    R, tt = q.true_T[:3, :3], q.true_T[:3, 3]
                    tree = cKDTree(m.x)
                    for rad in RADII:
                        fa = found_again(q.set, m, R, tt, radius=rad, tree=tree)
                        r[f'share_{rad}'] = fa['share']
                        r[f'one_{rad}'] = fa['one_to_one'] / max(len(q.set), 1)
                    if args.chance:
                        ch = chance_level(q.set, m, radius=0.2, samples=args.chance)
                        r['chance_0.2'], r['chance_max_0.2'] = ch['mean'], ch['max']
                    if f == 'objects':
                        d, j = tree.query(q.set.x @ R.T + tt)
                        hit = d <= 0.2
                        cq, cm = q.set.meta['clip'], m.meta['clip']
                        if hit.any():
                            r['cos_pair'] = float((cq[hit] * cm[j[hit]]).sum(1).mean())
                            rnd = np.random.default_rng(0).integers(0, len(m), hit.sum())
                            r['cos_random'] = float((cq[hit] * cm[rnd]).sum(1).mean())
                    rows.append(r)
        print(b, 'done', flush=True)
    df = pd.DataFrame(rows)
    out = E.WORK / 'objects' / f'found_{args.name}.csv'
    df.to_csv(out, index=False)
    cols = [c for c in df.columns if c.startswith(('n', 'share', 'one', 'chance', 'cos'))]
    print(df.groupby(['room', 'front'])[cols].median().round(3).to_string())
    print('wrote', out)


if __name__ == '__main__':
    main()
