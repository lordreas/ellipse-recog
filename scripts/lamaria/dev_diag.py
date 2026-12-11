"""Development diagnosis of ours (ORACLE: reads the pseudo ground truth): where is the true pose in the vote?

  dev_diag.py <variant> [unit ...]

Per positive query: the rank of the first group of the engine's list (decision order: count, then votes) whose pose
is found (0.5 m, 2 deg) or near (2 m, 10 deg); its count and votes against the best group that is neither; the test2
score of the found group when it is among the first 5. Per negative query: the count and votes of the best group.
Prints the shares and writes data/work/demos/lamaria/ours/<variant>/<unit>.diag.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402
from ours import rotz  # noqa: E402


def main():
    variant = sys.argv[1]
    names = sys.argv[2:] or [p.name[:-6] for p in sorted((C.LAM / 'ours' / variant).glob('*.jsonl'))]
    for name in names:
        ctx = E.Ctx(name)
        rows = []
        for line in open(C.LAM / 'ours' / variant / f'{name}.jsonl'):
            r = json.loads(line)
            if 'grp_t' not in r:
                continue
            i = int(r['query'])
            T_lev_S = np.eye(4)
            T_lev_S[:3] = np.asarray(r['T_lev_S'])
            labs = []
            for t, yaw in zip(r['grp_t'], r['grp_yaw']):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = rotz(yaw), t
                T = T @ T_lev_S
                labs.append(E.label_of(*E.best_error(T, ctx.expected(i, False))) if ctx.u['positive'][i] else 'wrong')
            labs = np.array(labs)
            cnt, vts = np.array(r['grp_count']), np.array(r['grp_votes'])
            row = dict(query=i, positive=bool(ctx.u['positive'][i]), n=r['n'], groups=len(labs), fits=r.get('fits'),
                       best_count=int(cnt[0]), best_votes=float(vts[0]), s=r.get('s'), g=r.get('g'), S=r.get('S'),
                       G=r.get('G'))
            for lab in ('found', 'near'):
                ok = np.flatnonzero(labs == lab) if lab == 'found' else np.flatnonzero(np.isin(labs, ['found', 'near']))
                row[f'rank_{lab}'] = int(ok[0]) if len(ok) else None
                if len(ok):
                    row[f'count_{lab}'], row[f'votes_{lab}'] = int(cnt[ok[0]]), float(vts[ok[0]])
                    if ok[0] < len(r.get('score', [])):
                        row[f's_{lab}'] = float(r['score'][ok[0]])
            wrong = np.flatnonzero(labs == 'wrong')
            if len(wrong):
                row['count_wrong'], row['votes_wrong'] = int(cnt[wrong[0]]), float(vts[wrong[0]])
                sc = r.get('score', [])
                ws = [sc[j] for j in wrong if j < len(sc)]
                row['s_wrong'] = float(max(ws)) if ws else None
            rows.append(row)
        d = pd.DataFrame(rows)
        d.to_csv(C.LAM / 'ours' / variant / f'{name}.diag.csv', index=False)
        p = d[d['positive']]
        out = dict(unit=name, queries=len(d), positives=len(p))
        if len(p):
            out.update(found_in_list=int(p['rank_found'].notna().sum()), found_first=int((p['rank_found'] == 0).sum()),
                       found_top5=int((p['rank_found'] < 5).sum()), near_in_list=int(p['rank_near'].notna().sum()),
                       count_found_median=float(p['count_found'].median()) if 'count_found' in p else None,
                       count_wrong_median_pos=float(p['count_wrong'].median()),
                       s_found_median=float(p['s_found'].median()) if 's_found' in p else None,
                       s_wrong_median_pos=float(pd.to_numeric(p['s_wrong'], errors='coerce').median()))
        n = d[~d['positive']]
        if len(n):
            out.update(neg_best_count_median=float(n['best_count'].median()), neg_best_count_p99=float(n['best_count'].quantile(0.99)),
                       neg_s_median=float(pd.to_numeric(n['s'], errors='coerce').median()),
                       neg_s_max=float(pd.to_numeric(n['s'], errors='coerce').max()))
        print(json.dumps(out))


if __name__ == '__main__':
    main()
