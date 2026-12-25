"""Recall with numerator and denominator in docs/boreas_rt_baselines_same.md (run after doc_tables.py).

  counts.py      replaces the table blocks dir_a, dir_stored, dir_ufa3, route_a and single_route with the same tables,
                 each recall written as "pct% (found positives / positives)"

Recall = found positives / positives; positive = query with a map keyframe within 5 m (d_map <= 5). The stored files
hold the recall as a full-precision float and the positives as an integer; the numerator is recall * positives, an
integer to within 1e-6 (checked here; the script stops otherwise). No query is run again and no truth is read.
"""
import csv
import json
import re
from pathlib import Path

MAIN = Path('/home/leonard/git/ellipse-recog')
O = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines_same'
DOC = MAIN / 'docs' / 'boreas_rt_baselines_same.md'
NAME = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context'}
GROUPS = ['Short road', 'Glen Shields, dev (4 drives)', 'Glen Shields, other (29 drives)', 'Loop of 2025-08-06',
          'Loop of 2024-12-04', 'Loop of 2025-07-18', 'Freeway']


def num(recall, pos):
    n = recall * pos
    if abs(n - round(n)) > 1e-6:
        raise SystemExit(f'numerator {n} is not an integer')
    return int(round(n))


def rec(recall, pos):
    return f'{100 * recall:.1f}% ({num(recall, pos):,} / {pos:,})'


def dir_table(d):
    js = json.loads((O / d / 'summary.json').read_text())
    S = {(x['method'], x['direction'], x['row']): x for x in js}
    out = ['| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |',
           '|---|---|---|---|---|---|---|---|']
    for m in NAME:
        for dr in ('opposite', 'same'):
            cells = []
            for r in ('ours|-', f'{m}|A', f'{m}|B', f'{m}|C'):
                c = S[(m, dr, r)]
                cells.append(f'{c["found"]:,} / {c["near"]:,} / {c["wrong"]:,}, {rec(c["recall"], c["positives"])}')
            c = S[(m, dr, 'ours|-')]
            out.append(f'| {NAME[m]} | {dr} | {c["queries"]:,} | {c["positives"]:,} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def route_table():
    j = json.loads((O / 'eval_ufa_a' / 'eval.json').read_text())
    R = {(x['group'], x['direction'], x['method'], x['row']): x for x in j['result']}
    out = ['| Route | Direction | Method | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |',
           '|---|---|---|---|---|---|---|---|---|']
    for g in GROUPS:
        for dr in ('opposite', 'same'):
            if (g, dr, 'ours', '-') not in R:
                continue
            for m in NAME:
                cells = []
                for mm, r in (('ours', '-'), (m, 'A'), (m, 'B'), (m, 'C')):
                    c = R[(g, dr, mm, r)]
                    if c['not_run']:
                        raise SystemExit(f'{g} {dr} {m}: not run')
                    cells.append(f'{rec(c["recall"], c["positives"])} / {c["wrong"]:,}')
                c = R[(g, dr, 'ours', '-')]
                out.append(f'| {g} | {dr} | {NAME[m]} | {c["queries"]:,} | {c["positives"]:,} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def single_table():
    md = (O / 'eval' / 'single_vs_joined.md').read_text().split('\n\n')[0].splitlines()
    inv = {v: k for k, v in NAME.items()}
    pos = {}
    for x in md[2:]:
        c = [y.strip() for y in x.strip('|').split('|')]
        pos[(c[0], c[1], inv[c[2]])] = (int(c[3].replace(',', '')), int(c[4].replace(',', '')))
    rows = {}
    with open(O / 'eval' / 'single_vs_joined.csv') as f:
        for x in csv.DictReader(f):
            rows[(x['group'], x['direction'], x['method'], x['side'], x['row'])] = x
    out = [md[0], md[1]]
    for (g, dr, m), (q, p) in pos.items():
        cells = []
        for side, r in (('Single', 'A'), ('Joined', 'A'), ('Single', 'B'), ('Joined', 'B')):
            x = rows[(g, dr, m, side, r)]
            cells.append(f'{int(x["found"]):,} / {int(x["wrong"]):,}, {rec(float(x["recall"]), p)}')
        out.append(f'| {g} | {dr} | {NAME[m]} | {q:,} | {p:,} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


T = {'dir_a': dir_table('eval_ufa_a'), 'dir_stored': dir_table('eval'), 'dir_ufa3': dir_table('eval_ufa3'),
     'route_a': route_table(), 'single_route': single_table()}
s = DOC.read_text()
for k, v in T.items():
    s, n = re.subn(rf'<!-- T:{k} -->.*?<!-- /T -->', lambda m: f'<!-- T:{k} -->\n{v}\n<!-- /T -->', s, flags=re.S)
    if n != 1:
        raise SystemExit(f'marker {k}: {n}')
DOC.write_text(s)
print('filled', len(T))
