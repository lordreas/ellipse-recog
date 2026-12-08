"""NCLT development check of the GPU front-end (docs/runtime_cuda.md section 10): the stored run lm_test2 (processor
objects, OpenCV corners) against lm_test2_gpufe (GPU front-end, corner step on the GPU), session 2012-05-26 against
the map of 2012-01-15, the frozen pair of U (unified_frozen.json, ours_u/nclt). Reads the ground truth (evaluation).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

ROOT = Dm.OUT / 'nclt_diag'
SEQ = '2012-05-26'


def load(tag, qseqs, th, de):
    """frame -> (class with the pair, class of the first vote group: oracle top 1) for the own rows of SEQ (the rule
    of nclt_lmeval.load and test2)."""
    D = Dm.dataset('nclt')
    out = {}
    for ln in open(ROOT / tag / f'{qseqs}_own.jsonl'):
        r = json.loads(ln)
        if r['seq'] != SEQ:
            continue
        T = D.poses(r['seq'])[r['frame']]
        s = r['score'][r['pick']] if 'score' in r else -np.inf
        acc = s >= th and r.get('margin', -np.inf) >= de
        cls = 'none'
        if r['est'] is not None and acc:
            E = np.asarray(r['est']).reshape(4, 4)
            dt = np.linalg.norm(E[:3, 3] - T[:3, 3])
            dy = abs((math.atan2(E[1, 0], E[0, 0]) - math.atan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
            cls = 'found' if dt <= 2 and math.degrees(dy) <= 5 else ('near' if dt <= 15 else 'wrong')
        top1 = False
        if r['vote_t']:
            dy = abs((r['vote_yaw'][0] - math.atan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
            top1 = bool(np.linalg.norm(np.asarray(r['vote_t'][0]) - T[:3, 3]) <= 2 and math.degrees(dy) <= 5)
        out[r['frame']] = (cls, top1)
    return out


def main():
    pair = json.loads((Dm.OUT / 'unified_frozen.json').read_text())['ours_u/nclt']
    th, de = pair['theta'], pair['delta']
    a = load('lm_test2', '2012-05-26_2012-08-20', th, de)
    b = load('lm_test2_gpufe', SEQ, th, de)
    common = sorted(set(a) & set(b))
    out = dict(pair=dict(theta=th, delta=de), queries=len(common))
    for name, s in (('stored', a), ('gpu', b)):
        out[name] = {k: sum(s[f][0] == k for f in common) for k in ('found', 'near', 'wrong')}
        out[name]['oracle_top1_pct'] = round(100 * float(np.mean([s[f][1] for f in common])), 2)
    for k in ('found', 'near', 'wrong'):
        r, g = out['stored'][k], out['gpu'][k]
        out[f'{k}_change_pct'] = round(100.0 * (g - r) / max(r, 1), 3)
    ch = [f for f in common if a[f][0] != b[f][0]]
    out['changed'] = len(ch)
    trans = {}
    for f in ch:
        k = f'{a[f][0]}->{b[f][0]}'
        trans[k] = trans.get(k, 0) + 1
    out['changes'] = trans
    out['new_wrong'] = sum(1 for f in common if b[f][0] == 'wrong' and a[f][0] != 'wrong')
    print(json.dumps(out, indent=1))
    (Dm.MAIN / 'data' / 'work' / 'demos' / 'runtime' / 'nclt_check.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
