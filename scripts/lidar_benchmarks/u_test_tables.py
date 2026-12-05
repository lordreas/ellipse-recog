"""Markdown tables of unified_test.json (u_test_eval.py) for docs/unified_method.md."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as Dm  # noqa: E402

r = json.loads((Dm.OUT / 'unified_test.json').read_text())
B = [('kgl', 'KITTI global loc.'), ('klc', 'KITTI loop closure'), ('mlc', 'MulRan loop closure'),
     ('mxs', 'MulRan across sessions'), ('nclt', 'NCLT')]
M = [('ours_u', 'Ours (U, second variant on these test sets)'), ('ours_ua', 'Ours with accumulation (second variant)'),
     ('ours', 'Ours, vote rule (first variant)'), ('bevplace', 'BEVPlace++'), ('egonn', 'EgoNN'), ('sc', 'Scan Context'),
     ('std', 'STD'), ('btc', 'BTC'), ('kiss_cpp', 'KISS-Matcher (every 5th query)')]


def cell(x, form):
    if not x or 'error' in x:
        return '-'
    if form == 'a':
        a = x['a']
        return f"{a['place']:,} / {a['pose']:,} ({a['answers']:,}, {a['wrong']}); {x['r100_a']}"
    b = x['b']
    return f"{b['found']:,} / {b['near']:,} / {b['wrong']}, c {b['control']}; {x['r100_b']}"


for form, title in (('a', 'Form (a), papers\' rule: TP by place / by pose (answers, wrong); recall at 100% precision %'),
                    ('b', 'Form (b), all queries: found / near / wrong, c = control answers; recall at 100% precision %')):
    print(f'### {title}\n')
    print('| Method | ' + ' | '.join(f"{n} ({r.get(f'{k}/bevplace', {}).get(form, {}).get('positives' if form == 'a' else 'queries', '')})" for k, n in B) + ' |')
    print('|---' * (len(B) + 1) + '|')
    for m, n in M:
        print(f'| {n} | ' + ' | '.join(cell(r.get(f'{k}/{m}'), form) for k, _ in B) + ' |')
    print()
print('### Time per query (median ms: whole call; front-end / engine and decision)\n')
print('| Method | ' + ' | '.join(n for _, n in B) + ' |')
print('|---' * (len(B) + 1) + '|')
for m, n in M:
    cs = []
    for k, _ in B:
        x = r.get(f'{k}/{m}')
        t = x.get('time', {}) if x and 'error' not in x else {}
        cs.append(f"{t.get('ms', '-')} ({t.get('t_desc', '-')} / {t.get('t_pose', '-')})" if t else '-')
    print(f'| {n} | ' + ' | '.join(cs) + ' |')
