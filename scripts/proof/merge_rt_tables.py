"""Tables of the merge/runtime timing (2026-12-29): median / 95 % value in ms from the stored per-query rows."""
import json
from pathlib import Path

import numpy as np

V = Path('/media/leonard/T9/ellipse-recog/merge_runtime_20261229')
P = V / 'profile'
ENG = ('pool_s', 'desc_s', 'lookup_s', 'fit_vote_s', 'vote_s', 'pool_pairs_s', 'pooled_fit_s', 'regroup_s', 'group_s',
       'transfer_s')
KEYS = ('T', 'score', 'count', 'count_far', 'log10_nfa', 'top_t', 'top_yaw', 'n_lm', 'lm_score', 'lm_pick', 'lm_margin')


def mp(x):
    x = 1e3 * np.asarray(x)
    return f'{np.median(x):.2f} / {np.percentile(x, 95):.2f}'


def load(f):
    return [json.loads(x) for x in f.read_text().splitlines()]


print('## engine_prof (after the front-end)')
for acc in ('', '_acc'):
    print(f'\n{"accumulated" if acc else "single scan"}\n')
    print('| part | ' + ' | '.join(f'{s} devel | {s} mr' for s in ('k13', 'k13j100', 'n0526')) + ' |')
    print('|---|' + '---:|' * 6)
    R = {(s, t): load(P / s / f'{t}{acc}.jsonl') for s in ('k13', 'k13j100', 'n0526') for t in ('devel', 'mr')}
    for s in ('k13', 'k13j100', 'n0526'):
        a, b = R[(s, 'devel')], R[(s, 'mr')]
        same = sum(all(ra.get(k) == rb.get(k) for k in KEYS) for ra, rb in zip(a, b))
        print(f'<!-- {s}{acc}: {len(a)} queries, answers equal {same} -->')
    rows = [('lookup + vote (engine batch)', lambda r: sum(r['stages'][k] for k in ENG)),
            ('  of it: lookup', lambda r: r['stages']['lookup_s']),
            ('count check + decision (vote_decide + lmrule)',
             lambda r: r['stages']['vote_decide_s'] + r['stages']['lmrule_s']),
            ('wall after the front-end', lambda r: r['wall_s'])]
    for name, f in rows:
        print(f'| {name} | ' + ' | '.join(mp([f(r) for r in R[(s, t)]]) for s in ('k13', 'k13j100', 'n0526')
                                          for t in ('devel', 'mr')) + ' |')

print('\n## chain_time (scan in, answer out; single scan)\n')
print('| set | part | devel | mr | answers equal |')
print('|---|---|---:|---:|---:|')
for s in ('kitti', 'nclt', 'kitti_kitti_j100'):
    a = json.loads((V / 'rtf' / f'chain_{s}_before_mr29.json').read_text())
    b = json.loads((V / 'rtf' / f'chain_{s}_after_mr29.json').read_text())
    ra, rb = a['rows'], b['rows']
    same = sum(all(x.get(k) == y.get(k) for k in ('T', 'score', 'lm_score', 'lm_pick', 'lm_margin', 'top_t'))
               for x, y in zip(ra, rb))
    for part in ('wall', 'frontend', 'engine'):
        print(f'| {s} | {part} | {mp([r[part] for r in ra])} | {mp([r[part] for r in rb])} | {same} / {len(ra)} |')
    print(f'<!-- {s}: load {a["meta"]["load"][0]:.1f} / {b["meta"]["load"][0]:.1f}, {a["meta"]["time"]} -->')
