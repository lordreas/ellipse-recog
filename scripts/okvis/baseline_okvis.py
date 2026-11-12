"""Item V5, baseline B: OKVIS2-X's own multi-session place recognition on the same query windows.

``baseline_okvis_run.sh`` runs OKVIS on sequence b with the final maps (``final_map.g2o``) of all other sequences
loaded as components (``ThreadedSlam::loadComponent``). Per frame, the OKVIS frontend queries the DBoW2 database
of every component (BRISK, OKVIS vocabulary ``small_voc.yml.gz``, score > 0.4, non-maximum suppression) and
verifies candidates with its loop-closure check (``Frontend::verifyRecognisedPlace``: BRISK matching of the map
keyframe's landmarks to the current keypoints, Hamming < 60, 3D-2D RANSAC (GP3P), >= 40 inliers, inlier ratio
>= 0.7, distinctiveness test, pose refinement). A recognition gives T_AS, the current body pose in the map's
world A (``recognitions.csv``).

Query (b, t_end) in map a (same pairs as ``run_engine.py``, queries from ``sets.py``): answered if OKVIS
recognised map a in a frame of the window (t_end - T, t_end]; estimate = latest recognition carried to t_end with
the run's own causal VIO poses: T_AS(t_end) = T_AS(t_rec) T_WS(t_rec)^-1 T_WS(t_end). Count = recognised frames
of map a in the window. Nothing after t_end is used.

Variants: ``baseline_okvis_native`` (OKVIS's decision: answer if count >= 1) and ``baseline_okvis`` (line on the
count chosen on the tune part by ``decide.py``; c0 >= 4 there).
Time: OKVIS timers of the run (DBoW2 query of all components + verification, total over the run) divided by
frames x components (``time_ms`` = per frame and map).

Usage: env -u PYTHONPATH uv run python scripts/okvis/baseline_okvis.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'vio'))
sys.path.insert(0, str(REPO / 'scripts' / 'okvis'))
sys.path.insert(0, str(REPO / 'src'))
import euroc as E  # noqa: E402
from sets import Seq  # noqa: E402
from baseline_brisk import load_sets  # noqa: E402

MSPR = E.WORK / 'okvis_mspr'


def pose(row) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([row['qx'], row['qy'], row['qz'], row['qw']]).as_matrix()
    T[:3, 3] = [row['px'], row['py'], row['pz']]
    return T


def timers(path: Path) -> dict:
    """Total seconds per OKVIS timer from timers.txt (Timing::print)."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split('\t')
        if len(p) < 3 or not re.match(r'^\d+$', p[1].strip()):
            continue
        h, m, s = p[2].strip().split(':')
        out[p[0].strip()] = (int(p[1]), int(h) * 3600 + int(m) * 60 + float(s))
    return out


def main():
    sets, _ = load_sets(REPO / 'configs' / 'euroc' / 'radius.toml')
    T, min_obs = float(sets.get('T', 3.0)), int(sets.get('min_obs', 3))
    version = sets.get('version', 'final')
    stride = float(sets.get('stride', 2.0))
    from diag import available
    seqs = available('okvis')
    S = {s: Seq(s, 'okvis') for s in seqs}
    rows = []
    for b in seqs:
        d = MSPR / b
        rec = pd.read_csv(d / 'recognitions.csv')
        comp = pd.read_csv(d / 'components.csv')
        name = {int(r.component): Path(r.g2o_file).parents[1].name for r in comp.itertuples()}
        rec['map'] = rec.component.map(name)
        tr = pd.read_csv(d / 'causal_trajectory.csv').drop_duplicates('t_ns').set_index('t_ns')
        sid = pd.read_csv(d / 'causal_trajectory.csv').drop_duplicates('state_id').set_index('state_id')
        tm = timers(d / 'timers.txt')
        tot = sum(v[1] for k, v in tm.items() if k.startswith(('2.3.0', '2.04', '2.05', '2.06')))
        ms = tot / max(len(tr), 1) / max(len(comp), 1) * 1e3 if tm else np.nan
        ends = S[b].window_ends(T, stride, version)
        part = 'tune' if E.room(b) == 'V1' else 'report'
        for t_end in ends:
            for a in seqs:
                if a == b:
                    continue
                q = S[b].query(int(t_end), T, min_obs, version, map_seq=S[a], max_sd=float(sets.get('max_sd', 0.3)),
                               thin_radius=float(sets.get('thin', 0.0)), min_track=int(sets.get('min_track', 0)),
                               max_range=float(sets.get('max_range', 0.0)))
                if q is None:
                    continue
                r = rec[(rec['map'] == a) & (rec.t_ns > t_end - T * 1e9) & (rec.t_ns <= t_end)]
                row = dict(query=q.name, map=a, qseq=b, t_end=int(t_end), part=part, in_map=q.true_T is not None,
                           n=len(q.set), count=len(r), score=len(r), has_pose=False, time_ms=ms, est_s=1.0,
                           s_true=1.0, te=np.nan, re=np.nan)
                if len(r) and int(t_end) in tr.index:
                    last = r.iloc[-1]
                    T_AS = pose(last)
                    T_WS_rec = pose(sid.loc[int(last.state_id)])
                    T_WS_end = pose(tr.loc[int(t_end)])
                    est = T_AS @ E.inv(T_WS_rec) @ T_WS_end
                    row['has_pose'] = True
                    row['dt_rec_s'] = (int(t_end) - int(last.t_ns)) / 1e9
                    if q.true_T is not None:
                        row['te'] = float(np.linalg.norm(est[:3, 3] - q.true_T[:3, 3]))
                        row['re'] = E.rot_angle_deg(q.true_T[:3, :3].T @ est[:3, :3])
                rows.append(row)
        print(b, 'done', len(rows), 'recognitions', len(rec), flush=True)
    df = pd.DataFrame(rows)
    df['T'], df['min_obs'], df['version'], df['source'] = T, min_obs, version, 'okvis'
    import decide
    for variant, line in [('baseline_okvis_native', ['--line', '1', '0']), ('baseline_okvis', [])]:
        out = E.WORK / 'raw' / f'{variant}.csv'
        df.to_csv(out, index=False)
        out.with_suffix('.json').write_text(json.dumps(dict(
            method='OKVIS2-X multi-session place recognition (DBoW2 + verifyRecognisedPlace), per frame; query '
                   'answered by the latest recognition of the map inside the window, carried to t_end by the VIO',
            decision='OKVIS native (count >= 1)' if line else 'line on the count chosen on the tune part',
            sets=sets, version=version), indent=1))
        sys.argv = ['decide.py', variant, '--by-room'] + line
        decide.main()


if __name__ == '__main__':
    main()
