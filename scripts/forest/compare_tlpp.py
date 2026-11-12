"""TreeLoc++ per query, in the common result format, from its ranked pose pairs (``pose_edges``; the first row
of a query is its top-1 answer, ``ranked.front()``). Errors are computed with ``treeloc_data.relative_error``
against the original and the offset-corrected ground truth, for every query in the test polygons, also for
those without a map frame within 5 m (TreeLoc++ skips them in its own metrics).

"Answered" needs a score threshold: TreeLoc++ always returns its top-1. The threshold on its overlap score is
chosen on the tune pair as the lowest value with zero wrong answers and then applied to the report pair
(the same rule as for the engine's acceptance line). TreeLoc++'s own MR uses the best threshold per pair.

Usage: env -u PYTHONPATH uv run python scripts/forest/compare_tlpp.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treeloc_data import FOREST, in_test_polygons, relative_error  # noqa: E402

SRC = FOREST / 'ext/TreeLoc-plusplus/data'
RUNS = FOREST / 'runs/treelocpp'
FOUND_TE, FOUND_RE = 1.0, 5.0


def trajectory(path: Path) -> np.ndarray:
    a = np.loadtxt(path, comments='#')
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(a[:, 4:8]).as_matrix()
    T[:, :3, 3] = a[:, 1:4]
    return T


def edge_pose(row) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('ZYX', [row.yaw, row.pitch, row.roll]).as_matrix()
    T[:3, 3] = [row.x, row.y, row.z]
    return T


def per_query(q: str, m: str, shift: bool, part: str) -> pd.DataFrame:
    tag = f'q{q[1:]}_m{m[1:]}' + ('_shift' if shift else '')
    edges = pd.read_csv(next((RUNS / f'edges_{tag}').glob('pose_*.txt')), sep=r'\s+', header=None,
                        names=['q', 'db', 'overlap', 'x', 'y', 'z', 'roll', 'pitch', 'yaw'])
    best = edges.groupby('q', sort=False).head(1).set_index('q')
    Tq = trajectory(SRC / f'Wild_{q}' / 'trajectory.txt')
    Tm = trajectory((FOREST / 'shifted' if shift else SRC) / f'Wild_{m}' / 'trajectory.txt')
    mtree = cKDTree(Tm[:, :2, 3])
    rows = []
    for qi in np.flatnonzero(in_test_polygons(Tq[:, :2, 3])):
        in_map = bool(len(mtree.query_ball_point(Tq[qi, :2, 3], 5.0)))
        r = dict(query=int(qi), part=part, in_map=in_map, answered=False, score=-np.inf)
        if qi in best.index:
            b = best.loc[qi]
            P = Tm[int(b.db)] @ np.linalg.inv(edge_pose(b))        # estimated query body pose in the world
            e = relative_error(P, Tq[qi])
            r.update(answered=True, score=float(b.overlap), te=e['txyz'], re=e['angle_deg'], txy=e['txy'],
                     yaw_deg=e['yaw_deg'], rot_norm_deg=e['rot_norm_deg'], db=int(b.db),
                     db_dist=float(np.linalg.norm(Tm[int(b.db), :2, 3] - Tq[qi, :2, 3])))
        rows.append(r)
    df = pd.DataFrame(rows)
    df['top1_ok'] = df.answered & (df.te <= FOUND_TE) & (df.re <= FOUND_RE)
    df['ok2d'] = df.answered & (df.txy <= 0.5) & (df.yaw_deg <= 5)
    df['ok3d'] = df.answered & (df.te <= 0.5) & (df.rot_norm_deg <= 5)
    df['r1_5m'] = df.answered & (df.db_dist <= 5.0)
    return df


def per_query_intra(seq: str, part: str = 'report') -> pd.DataFrame:
    """Intra-session: query i against frames with index < i - 50 (TreeLoc++ ``IntraCandidates``)."""
    edges = pd.read_csv(next((RUNS / f'edges_intra_v{seq[1:]}').glob('pose_*.txt')), sep=r'\s+', header=None,
                        names=['q', 'db', 'overlap', 'x', 'y', 'z', 'roll', 'pitch', 'yaw'])
    best = edges.groupby('q', sort=False).head(1).set_index('q')
    T = trajectory(SRC / f'Wild_{seq}' / 'trajectory.txt')
    frames = sorted(int(p.stem.split('_')[-1]) for p in (SRC / f'Wild_{seq}').glob('TreeManagerState_*.csv'))
    rows = []
    for qi in frames:
        cand = [c for c in frames if c < qi - 50]
        if not cand:
            continue
        in_map = bool((np.linalg.norm(T[cand, :2, 3] - T[qi, :2, 3], axis=1) <= 5.0).any())
        r = dict(query=int(qi), part=part, in_map=in_map, answered=False, score=-np.inf)
        if qi in best.index:
            b = best.loc[qi]
            P = T[int(b.db)] @ np.linalg.inv(edge_pose(b))
            e = relative_error(P, T[qi])
            r.update(answered=True, score=float(b.overlap), te=e['txyz'], re=e['angle_deg'], txy=e['txy'],
                     yaw_deg=e['yaw_deg'], rot_norm_deg=e['rot_norm_deg'], db=int(b.db),
                     db_dist=float(np.linalg.norm(T[int(b.db), :2, 3] - T[qi, :2, 3])))
        rows.append(r)
    df = pd.DataFrame(rows)
    df['top1_ok'] = df.answered & (df.te <= FOUND_TE) & (df.re <= FOUND_RE)
    df['ok2d'] = df.answered & (df.txy <= 0.5) & (df.yaw_deg <= 5)
    df['ok3d'] = df.answered & (df.te <= 0.5) & (df.rot_norm_deg <= 5)
    df['r1_5m'] = df.answered & (df.db_dist <= 5.0)
    return df


def threshold_zero_wrong(df: pd.DataFrame) -> float:
    """Lowest score threshold with no wrong answer above it."""
    bad = df[df.answered & ~df.top1_ok]
    return float(bad.score.max()) + 1e-9 if len(bad) else -np.inf


def summary(df: pd.DataFrame, thr: float) -> dict:
    ans = df.answered & (df.score >= thr)
    found = ans & df.top1_ok
    im = df.in_map
    return dict(n=len(df), in_map=int(im.sum()), threshold=thr, answered=int(ans.sum()), found=int(found.sum()),
                found_in_map=int((found & im).sum()), wrong=int((ans & ~df.top1_ok).sum()),
                answered_not_in_map=int((ans & ~im).sum()), found_not_in_map=int((found & ~im).sum()),
                top1_ok_in_map=int((df.top1_ok & im).sum()),
                r50_2d_in_map=float(df.ok2d[im].mean()), r50_3d_in_map=float(df.ok3d[im].mean()),
                r1_5m_in_map=float(df.r1_5m[im].mean()))


if __name__ == '__main__':
    out = {}
    for shift in (False, True):
        tune = per_query('V04', 'V03', shift, 'tune')
        rep = per_query('V03', 'V04', shift, 'report')
        thr = threshold_zero_wrong(tune)
        key = 'offset_corrected' if shift else 'original_gt'
        out[key] = dict(tune=summary(tune, thr), report=summary(rep, thr),
                        report_top1=summary(rep, -np.inf), tune_top1=summary(tune, -np.inf))
        res = pd.concat([tune, rep])
        res['found'] = res.answered & (res.score >= thr) & res.top1_ok
        res['wrong'] = res.answered & (res.score >= thr) & ~res.top1_ok
        res['answered'] = res.answered & (res.score >= thr)
        res['n'] = np.nan
        res['count'] = np.nan
        res['time_ms'] = np.nan
        (FOREST / 'results').mkdir(exist_ok=True)
        res.to_csv(FOREST / 'results' / f'treelocpp_inter_{key}.csv', index=False)
    thr = out['offset_corrected']['tune']['threshold']
    for seq in ('V03', 'V04'):
        d = per_query_intra(seq)
        out[f'intra_{seq}'] = dict(report=summary(d, thr), report_top1=summary(d, -np.inf))
        d['answered'] = d.answered & (d.score >= thr)
        d['found'] = d.answered & d.top1_ok
        d['wrong'] = d.answered & ~d.top1_ok
        d.to_csv(FOREST / 'results' / f'treelocpp_intra_{seq}.csv', index=False)
    (FOREST / 'results' / 'treelocpp_inter.summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
