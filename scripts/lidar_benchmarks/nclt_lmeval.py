"""Decision rules from the landmark map on NCLT (docs/nclt_diagnosis.md, follow-up): thresholds applied to the stored
lmrule debug of ``nclt_diag.py lmrun`` (evaluation; reads the ground truth).

  nclt_lmeval.py                      development: test2 policy of docs/spires_tls_bench.md 19.0 and llr, leave-one-session-out
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402

ROOT = Dm.OUT / 'nclt_diag'
DEV = ('2012-05-26', '2012-08-20')


def load(tag, qseqs='2012-05-26_2012-08-20'):
    D = Dm.dataset('nclt')
    out = []
    for kind in ('own', 'control'):
        for ln in open(ROOT / tag / f'{qseqs}_{kind}.jsonl'):
            r = json.loads(ln)
            T = D.poses(r['seq'])[r['frame']]
            cls = 'none'
            if r['est'] is not None:
                E = np.asarray(r['est']).reshape(4, 4)
                dt = np.linalg.norm(E[:3, 3] - T[:3, 3])
                dy = abs((math.atan2(E[1, 0], E[0, 0]) - math.atan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
                cls = 'found' if dt <= 2 and math.degrees(dy) <= 5 else ('near' if dt <= 15 else 'wrong')
            if kind == 'control' and r['est'] is not None:
                cls = 'control'
            top1 = False
            if kind == 'own' and r['vote_t']:
                dy = abs((r['vote_yaw'][0] - math.atan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
                top1 = np.linalg.norm(np.asarray(r['vote_t'][0]) - T[:3, 3]) <= 2 and math.degrees(dy) <= 5
            s = r['score'][r['pick']] if 'score' in r else -np.inf
            out.append(dict(seq=r['seq'], kind=kind, cls=cls, s=s, gap=r.get('margin', -np.inf), top1=top1))
    return out


def count(rows, acc):
    own = [(r, a) for r, a in zip(rows, acc) if r['kind'] == 'own']
    c = {k: sum(a and r['cls'] == k for r, a in own) for k in ('found', 'near', 'wrong')}
    c['control'] = sum(a for r, a in zip(rows, acc) if r['kind'] == 'control')
    c['queries'] = len(own)
    c['oracle_top1'] = round(100 * np.mean([r['top1'] for r, _ in own]), 1)
    return c


def calibrate(rows):
    """Policy of 19.0: delta from 0-12 with the most found; theta = largest negative score passing delta, + 2."""
    neg = [r for r in rows if r['cls'] in ('wrong', 'control')]
    best = None
    for delta in range(0, 13):
        ns = [r['s'] for r in neg if r['gap'] >= delta]
        theta = (max(ns) + 2.0) if ns else -np.inf
        f = sum(r['cls'] == 'found' and r['gap'] >= delta and r['s'] >= theta for r in rows)
        if best is None or f > best[2]:
            best = (float(theta), delta, f)
    return best[0], best[1]


def test2(rows, theta, delta):
    return [r['s'] >= theta and r['gap'] >= delta for r in rows]


def main():
    res = {}
    t2 = load('lm_test2')
    th, de = calibrate(t2)
    res['test2_all'] = dict(theta=th, delta=de, **count(t2, test2(t2, th, de)))
    for a, b in ((DEV[0], DEV[1]), (DEV[1], DEV[0])):
        cal = [r for r in t2 if r['seq'] == a]
        app = [r for r in t2 if r['seq'] == b]
        th, de = calibrate(cal)
        res[f'test2_{a}_to_{b}'] = dict(theta=th, delta=de, **count(app, test2(app, th, de)))
    lim = math.log((1 - 1e-4) / 1e-4)
    for tag, src in (('lm_llr_a', DEV[0]), ('lm_llr_b', DEV[1])):
        p = ROOT / tag / '2012-05-26_2012-08-20_control.jsonl'
        if not p.exists():
            continue
        rows = load(tag)
        res[f'llr_stats_{src}_all'] = count(rows, [r['gap'] >= lim for r in rows])
        app = [r for r in rows if r['seq'] != src]
        res[f'llr_stats_{src}_to_other'] = count(app, [r['gap'] >= lim for r in app])
    if (ROOT / 'lm_llr_frozen' / '2013-04-05_control.jsonl').exists():      # spare session, frozen rule
        rows = load('lm_llr_frozen', '2013-04-05')
        res['spare_llr_frozen'] = count(rows, [r['cls'] != 'none' for r in rows])
    for k, v in res.items():
        print(k, json.dumps(v))
    (ROOT / 'lmrules_dev.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
