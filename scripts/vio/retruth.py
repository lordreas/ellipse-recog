"""Recompute the pose errors of a raw result file with the current truth (e.g. after the V1-V2 room alignment was
refined on landmarks) and complete the query list: every (query, map) pair of ``query_ends`` that is missing gets a
row without an answer. Uses the stored estimate ``est_body`` (body frame at the window end -> map world).

Usage: env -u PYTHONPATH uv run python scripts/vio/retruth.py radius_full [--T 3 --stride 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq, query_ends, room_link  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant')
    ap.add_argument('--source', default='okvis')
    ap.add_argument('--T', type=float, default=3.0)
    ap.add_argument('--stride', type=float, default=3.0)
    args = ap.parse_args()
    raw = E.WORK / 'raw' / f'{args.variant}.csv'
    df = pd.read_csv(raw)
    seqs = sorted(set(df['qseq']) | set(df['map']))
    S = {s: Seq(s, args.source) for s in seqs}
    ok = np.array([S[b].has_truth(int(t)) for b, t in zip(df['qseq'], df['t_end'])])
    n_drop = int((~ok).sum())                 # window ends without ground truth are not queries for any method
    df = df[ok].reset_index(drop=True)
    te, re, inm = [], [], []
    has_est = 'est_body' in df
    for _, r in df.iterrows():
        a, b, t = r['map'], r['qseq'], int(r['t_end'])
        link = room_link(S[a], S[b])
        inm.append(link is not None)
        if not has_est:                       # no stored estimate: keep the errors of the file
            te.append(r['te'])
            re.append(r['re'])
            continue
        if link is None or not isinstance(r.get('est_body'), str):
            te.append(np.nan)
            re.append(np.nan)
            continue
        T_true = S[a].T_WG @ link @ S[b].true_pose(t) @ S[b].fit['T_off']
        M = np.array(json.loads(r['est_body']))
        te.append(float(np.linalg.norm(M[:, 3] - T_true[:3, 3])))
        re.append(E.rot_angle_deg(T_true[:3, :3].T @ M[:, :3]))
    changed = int(np.sum(~np.isclose(np.nan_to_num(df['te'].to_numpy(), nan=-1), np.nan_to_num(te, nan=-1), atol=1e-6)))
    df['te'], df['re'], df['in_map'] = te, re, inm
    have = set(zip(df['query'], df['map']))
    add = []
    const = {c: df[c].iloc[0] for c in ('T', 'min_obs', 'version', 'source') if c in df}
    for b in seqs:
        part = 'tune' if E.room(b) == 'V1' else 'report'
        for t in query_ends(S[b], dict(T=args.T, stride=args.stride, version='final')):
            for a in seqs:
                if a != b and (f'{b}@{int(t)}', a) not in have:
                    add.append(dict(query=f'{b}@{int(t)}', map=a, qseq=b, t_end=int(t), part=part,
                                    in_map=room_link(S[a], S[b]) is not None, n=0, count=0, has_pose=False,
                                    time_ms=0.0, te=np.nan, re=np.nan, est_s=1.0, s_true=1.0, **const))
    if add:
        df = pd.concat([df, pd.DataFrame(add)], ignore_index=True)
    df.to_csv(raw, index=False)
    print(f'{args.variant}: {n_drop} rows without ground truth dropped, {changed} pose errors changed, {len(add)} '
          f'pairs without answer added, {len(df)} rows')


if __name__ == '__main__':
    main()
