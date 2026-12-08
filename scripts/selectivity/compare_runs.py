"""Compare two bench run files answer by answer: pose, test2 scores, pick, lead, group list and counts.

  compare_runs.py <old.jsonl> <new.jsonl>
"""
import json
import sys

import numpy as np

a = [json.loads(x) for x in open(sys.argv[1]).read().splitlines() if x.strip()]
b = [json.loads(x) for x in open(sys.argv[2]).read().splitlines() if x.strip()]
assert len(a) == len(b), (len(a), len(b))
diff = {k: 0 for k in ('frame', 'est', 'lm_score', 'lm_pick', 'lm_margin', 'g_t', 'g_votes', 'g_count', 'counts')}
for x, y in zip(a, b):
    for k in diff:
        u, v = x.get(k), y.get(k)
        if k == 'counts':
            u = {kk: vv for kk, vv in (u or {}).items()}
            v = {kk: vv for kk, vv in (v or {}).items()}
            if u != v:
                diff[k] += 1
        elif isinstance(u, list) or isinstance(v, list):
            if u is None or v is None or len(u) != len(v) or not np.allclose(np.asarray(u, float), np.asarray(v, float),
                                                                          rtol=0, atol=1e-9, equal_nan=True):
                diff[k] += 1
        elif u != v and not (isinstance(u, float) and isinstance(v, float) and abs(u - v) < 1e-9):
            diff[k] += 1
print(len(a), 'rows; differing rows per key:', diff)
