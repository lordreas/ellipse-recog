"""Rows of the decisive runs (tag _g05): found / near / wrong / distractor with the frozen pair (bench.classify), the
ORACLE counts "true place is the first stored group" and "in the stored groups" among the positives (analyze.true_rank:
first of the stored groups within 5 m of the truth, positives = map entry within 5 m), ORACLE votes of the true group
and of the best other stored group (medians), map tuples read, candidates and kept (median), whole call median / p90 ms,
query codes ms (median).

  sl_g05.py [--tag _g05]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
import analyze as AN  # noqa: E402
import bench as B  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='_g05')
a = ap.parse_args()
root = C.OUT / 'sl_runs'


def votes(qs, rows):
    """ORACLE: votes of the true group (first stored group within 5 m) and of the best other stored group, positives
    with the true group in the list."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    idx = {int(i): k for k, i in enumerate(f)}
    vt, vo = [], []
    for r in rows:
        k = idx[r['frame']]
        if z['dist'][k] >= 5 or not r.get('g_t') or not r.get('g_votes'):
            continue
        d = np.linalg.norm(np.asarray(r['g_t'])[:, :3] - z['T'][k][:3, 3], axis=1)
        gv = np.asarray(r['g_votes'])[:len(d)]
        hit = np.flatnonzero(d <= 5)
        if not len(hit):
            continue
        vt.append(gv[hit[0]])
        other = gv[d > 5]
        vo.append(other.max() if len(other) else 0)
    md = lambda v: float(np.median(v)) if v else float('nan')  # noqa: E731
    return md(vt), md(vo)


print('| qset | step | variant | found / near / wrong / distractor | ORACLE true place first / in the stored groups '
      '(of positives) | ORACLE votes: true group / best other (median) | map tuples read | candidates | kept | '
      'ms median (p90) | query codes ms |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for qs in ('n0526', 'k13'):
    for st in ('100', 'own', '30', '10'):
        d = root / qs / st
        if not d.exists():
            continue
        for f in sorted(d.glob(f'*{a.tag}.jsonl')):
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            c = B.classify(qs, rows, False)
            tr = AN.true_rank(qs, rows)
            vt, vo = votes(qs, rows)
            med = lambda v: float(np.median(v))  # noqa: E731
            cand = med([r['counts'].get('candidates', 0) for r in rows])
            kept = med([r['counts'].get('candidates_kept', -1) for r in rows])
            exam = med([r['counts'].get('examined', -1) for r in rows])
            w = np.array([r['wall_s'] for r in rows]) * 1e3
            codes = med([r['timing'].get('attr_codes_s', 0.0) for r in rows]) * 1e3
            print(f"| {qs} | {st} | {f.stem[:-len(a.tag)]} ({len(rows)} q.) | {c['found']} / {c['near']} / {c['wrong']} / "
                  f"{c['distractor']} | {int((tr == 0).sum())} / {int((tr >= 0).sum())} of {len(tr)} | {vt:.0f} / {vo:.0f} | "
                  f"{'-' if exam < 0 else f'{exam:,.0f}'} | {cand:,.0f} | {'-' if kept < 0 else f'{kept:,.0f}'} | "
                  f"{np.median(w):.1f} ({np.percentile(w, 90):.1f}) | {codes:.1f} |")
