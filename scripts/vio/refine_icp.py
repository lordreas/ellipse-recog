"""Common refinement of the EuRoC answers (rule: every result before and after the common ICP).

For every answered (query, map) row of ``results/<variant>.csv``: the OKVIS landmarks of the query window (the
[sets] table of ``configs/euroc/radius.toml``, body frame at the window end) are aligned to the landmarks of the
map run, starting from the method's pose (``est_body`` of ``raw/<variant>.csv``): nearest map landmark within a
gate, rigid least-squares fit, gates 0.3, 0.2, 0.1, 0.1, 0.1 m. If fewer than 6 pairs remain, the pose is kept.
The decision (which rows are answered) does not change; found / wrong are recomputed with the refined pose.

Usage: env -u PYTHONPATH uv run python scripts/vio/refine_icp.py obj_t8 [raw name, e.g. obj_t8 for obj_t8_m1.0]
Output: results/<variant>_icp.csv and .summary.json (same format as decide.py)
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from decide import TE, RE, TE_S, RE_S, summary  # noqa: E402
from sets import Seq, build_map, build_query  # noqa: E402

GATES = (0.3, 0.2, 0.1, 0.1, 0.1)


def icp(xq: np.ndarray, tree: cKDTree, xm: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, int]:
    n = 0
    for g in GATES:
        p = E.apply(T, xq)
        d, j = tree.query(p, distance_upper_bound=g)
        ok = np.isfinite(d)
        n = int(ok.sum())
        if n < 6:
            return T, n
        T = E.rigid_fit(xq[ok], xm[j[ok]])
    return T, n


def main():
    v = sys.argv[1]
    res = pd.read_csv(E.WORK / 'results' / f'{v}.csv')
    raw_name = sys.argv[2] if len(sys.argv) > 2 else v               # raw run of a margin line result
    raw = pd.read_csv(E.WORK / 'raw' / f'{raw_name}.csv')[['query', 'map', 'est_body', 'qseq']]
    d = res.merge(raw, on=['query', 'map'], how='left')
    base = tomllib.loads((E.REPO / 'configs' / 'euroc' / 'radius.toml').read_text())['sets']
    seqs, maps, trees = {}, {}, {}

    def seq(s):
        if s not in seqs:
            seqs[s] = Seq(s, 'okvis')
        return seqs[s]

    te_new, re_new, pairs = np.full(len(d), np.nan), np.full(len(d), np.nan), np.zeros(len(d), int)
    for i, r in d.iterrows():
        if not r['answered'] or not isinstance(r['est_body'], str):
            continue
        a, b = r['map'], r['qseq']
        if a not in maps:
            maps[a] = build_map(seq(a), base).x
            trees[a] = cKDTree(maps[a])
        q = build_query(seq(b), int(r['query'].split('@')[1]), base, seq(a))
        Tb = np.eye(4)
        Tb[:3, :] = np.array(json.loads(r['est_body']))
        if q is None:
            continue
        T, n = icp(q.set.x, trees[a], maps[a], Tb)
        pairs[i] = n
        if q.true_T is not None:
            te_new[i] = float(np.linalg.norm(T[:3, 3] - q.true_T[:3, 3]))
            re_new[i] = E.rot_angle_deg(q.true_T[:3, :3].T @ T[:3, :3])
    d['te_before'], d['re_before'] = d['te'], d['re']
    ans = d['answered'].astype(bool)
    d.loc[ans, 'te'], d.loc[ans, 're'] = te_new[ans], re_new[ans]
    d['icp_pairs'] = pairs
    d['pose_ok'] = d['in_map'] & (d['te'] <= TE) & (d['re'] <= RE)
    d['found'] = ans & d['pose_ok']
    d['found_strict'] = ans & d['in_map'] & (d['te'] <= TE_S) & (d['re'] <= RE_S)
    d['wrong'] = ans & ~d['found']
    d['part'] = np.where(d['qseq'].str[:2] == 'V1', 'tune', 'report')
    out = E.WORK / 'results' / f'{v}_icp.csv'
    d.drop(columns=['est_body']).to_csv(out, index=False)
    s0 = json.loads((E.WORK / 'results' / f'{v}.summary.json').read_text())
    s = dict(variant=f'{v}_icp', raw=v, line=s0['line'], refinement='OKVIS landmark ICP, gates ' + str(GATES),
             **summary(d))
    s['report_by_room'] = {rm: summary(d[d['qseq'].str[:2] == rm].assign(part='report'))['report'] for rm in ('V2', 'MH')}
    out.with_suffix('.summary.json').write_text(json.dumps(s, indent=1))
    br, t = s['report_by_room'], s['tune']
    f = lambda c: f"{c['found']} / {c['n']}, {c['wrong']}"
    print(f"{v} after ICP: V1 {f(t['in_map'])} | V2 {f(br['V2']['in_map'])} | MH {f(br['MH']['in_map'])} | "
          f"cross tune {f(t['cross'])} | cross report {f(s['report']['cross'])} | not in map answered "
          f"{t['not_in_map']['answered']} + {s['report']['not_in_map']['answered']}")


if __name__ == '__main__':
    main()
