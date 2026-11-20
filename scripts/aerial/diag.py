"""Found-again share at the true pose, chance level and pose-search bound per query (diagnosis with ground truth).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/diag.py --map msb --part tune \
        --variants seg_roof seg_all --radius 3 --half 400
Output: data/work/demos/aerial/diag/<map>_<variant>_<part>_r<radius>.csv and a summary line per variant.
"""
from __future__ import annotations

import argparse
import os
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ellipse_recog.aerial import maps as MP
from ellipse_recog.aerial import queries as Q
from ellipse_recog.aerial.data import OUT, Frames, Mount
from ellipse_recog.core.diagnose import chance_level, found_again
from ellipse_recog.core.types import LandmarkSet

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_variants():
    return tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))


def part_frames(F: Frames, part: str, cache_frames: np.ndarray) -> np.ndarray:
    sp = tomllib.load(open(f'{REPO}/configs/aerial/split.toml', 'rb'))['split']
    e = F.enu[cache_frames, 0] * sp['ax'] + F.enu[cache_frames, 1] * sp['ay']
    if part == 'tune':
        sel = e < sp['line'] - sp['margin']
    elif part == 'report':
        sel = e > sp['line'] + sp['margin']
    else:
        sel = np.ones(len(cache_frames), bool)
    return cache_frames[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='msb')
    ap.add_argument('--part', default='tune')
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--half', type=float, default=400.0, help='map half-width (m) for chance and the bound')
    ap.add_argument('--height', type=float, default=80.0)
    ap.add_argument('--strip', type=int, default=0, help='frames on each side joined into a strip (0: one image)')
    ap.add_argument('--every', type=int, default=2, help='query = every n-th processed frame')
    ap.add_argument('--bound', action='store_true')
    a = ap.parse_args()
    V = load_variants()
    F, M = Frames(), Mount.load()
    cf = Q.cached_frames()
    frames = part_frames(F, a.part, cf)[::a.every]
    allf = list(cf)
    motion = Q.motion_table() if a.strip else None
    os.makedirs(f'{OUT}/diag', exist_ok=True)
    for vname in a.variants:
        var = V[vname]
        mp = MP.build_map(f'sat_{vname}' if a.map == 'sat' else a.map, a.half, V)   # 'sat': the same detector
        tree = cKDTree(mp.x)
        rows = []
        for i in frames:
            if a.strip:
                k = allf.index(i)
                fs = allf[max(0, k - a.strip):k + a.strip + 1]
                q, sc, kind, nf = Q.strip_points(fs, i, var, motion)
            else:
                q, sc, kind = Q.frame_points(i, var)
                nf = 1
            R, t, s = F.true_similarity(i, M, a.height)
            row = dict(frame=int(i), n=len(q), frames=nf, e=F.enu[i, 0], n_=F.enu[i, 1])
            if len(q) == 0:
                rows.append(row)
                continue
            ql = LandmarkSet(q * s)                          # metric at the truth scale for the chance level
            fa = found_again(LandmarkSet(q), mp, R, t, s, radius=a.radius, tree=tree)
            ch = chance_level(ql, mp, radius=a.radius, samples=100, seed=int(i))
            row.update(found=fa['count'], share=fa['share'], one_to_one=fa['one_to_one'], chance=ch['mean'],
                       chance_max=ch['max'])
            if a.bound:
                b = MP.pose_search_bound(q, mp.x, R, t, s, a.radius, MP.box(a.half), tree=tree)
                row.update(bound_true=b['true'], bound_other=b['other'], bound_win=b['win'])
            rows.append(row)
        df = pd.DataFrame(rows)
        tag = f"{a.map}_{vname}_{a.part}_r{a.radius:g}_h{a.half:g}" + (f'_strip{a.strip}' if a.strip else '')
        df.to_csv(f'{OUT}/diag/{tag}.csv', index=False)
        ok = df['n'] > 0
        msg = (f'{tag}: {len(df)} queries, landmarks median {df["n"].median():.0f}, map {len(mp)} '
               f'({len(mp) / mp.meta["km2"]:.0f}/km2); found-again share mean {df.loc[ok, "share"].mean():.3f} '
               f'(median {df.loc[ok, "share"].median():.3f}), chance mean {df.loc[ok, "chance"].mean():.3f} '
               f'(max mean {df.loc[ok, "chance_max"].mean():.3f})')
        if a.bound:
            msg += f'; pose-search bound {df["bound_win"].fillna(False).astype(bool).sum()} of {len(df)}'
        print(msg, flush=True)


if __name__ == '__main__':
    main()
