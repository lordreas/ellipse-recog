"""Write docs/tail_diagnostics.md from doc_template.md and the tables of diag.py (data/work/demos/tail_diag/*.md)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'work' / 'demos' / 'tail_diag'


def tables(name):
    """Markdown tables of one output file, in order, as lists of lines."""
    out, cur = [], []
    for ln in (OUT / f'{name}.md').read_text().splitlines():
        if ln.startswith('|'):
            cur.append(ln)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def keep(tab, drop=()):
    return '\n'.join(tab[:2] + [r for r in tab[2:] if not any(d(r) for d in drop)])


JOINT_DUP = lambda r: 'joint own-map' in r and 'k13' not in r     # noqa: E731  (equal to an own map)
ACC = lambda r: '(car accumulated)' in r                          # noqa: E731
FARMC = lambda r: 'rt_farm_control' in r                          # noqa: E731


def big_shift(r):
    m = re.match(r'\|[^|]*\|[^|]*\| ([\d,]+) / ([\d,]+) \|', r)
    return m is not None and int(m.group(2).replace(',', '')) < 1000


def main():
    sh, tb, vw = tables('shape'), tables('tables'), tables('views')
    se, rk, sz = tables('sens'), tables('rank'), tables('size')
    sf, mu, ex = tables('shift'), tables('mult'), tables('extra')
    size_txt = '\n\n'.join('\n'.join(t) for t in sz)
    rho = [ln for ln in (OUT / 'size.md').read_text().splitlines() if ln.startswith('Spearman')]
    w_txt = [ln for ln in (OUT / 'shift.md').read_text().splitlines() if ln.startswith('Landmarks per view')]
    fv = json.loads((OUT / 'fviews.json').read_text())
    tf = ['| Map | V | Spearman(b, o) | views F >= 3.7 | views S, G >= 3 | views S, G >= 3 and F >= 3.7 | views F >= 3 '
          '(expected V eps) |', '|---|---|---|---|---|---|---|']
    tot = [0, 0, 0, 0, 0]
    for r in fv:
        tf.append(f"| {r['map']} | {r['V']:,} | {r['rho']:.2f} | {r['F37']} | {r['SG']} | {r['SGF']} | {r['F3']} "
                  f"({r['V'] * 1e-3:.1f}) |")
        for i, k in enumerate(('V', 'F37', 'SG', 'SGF', 'F3')):
            tot[i] += r[k]
    tf.append(f'| **all** | {tot[0]:,} | | {tot[1]} | {tot[2]} | {tot[3]} | {tot[4]} ({tot[0] * 1e-3:.1f}) |')
    fill = {
        'T_GROUP': '\n'.join(sh[0]),
        'T_MAIN': keep(tb[0], (ACC, JOINT_DUP)),
        'T_MRL': '\n'.join(tb[1]),
        'T_VIEWS': keep(vw[0], ()),
        'T_SENS_LINES': '\n'.join(se[0]),
        'T_SENS_HARD': '\n'.join(se[1]),
        'T_SENS_FOUND': keep(se[2], (FARMC,)),
        'T_RANK': keep(rk[0], (ACC, JOINT_DUP)),
        'T_MEAS': '\n'.join(rk[1]),
        'T_SIZE': size_txt + ('\n\n' + rho[0] if rho else ''),
        'T_SHIFT': keep(sf[0], (big_shift,)),
        'T_POOLED': '\n'.join(sf[1]),
        'T_WEIGHTS': (w_txt[0] + '\n\n' if w_txt else '') + '\n'.join(sf[2]),
        'T_MULT': '\n'.join(mu[0]),
        'T_MULT_HARD': 'Hard out-of-map queries (statistics A) at 1e-3:\n\n' + '\n'.join(mu[1]),
        'T_FDR': keep(ex[0], (FARMC,)),
        'T_LEAD': keep(ex[1], (FARMC,)),
        'T_DENS': '\n'.join(ex[2]),
        'T_F': '\n'.join(tf),
    }
    s = (Path(__file__).parent / 'doc_template.md').read_text()
    for k, v in fill.items():
        s = s.replace(f'@@{k}@@', v)
    assert '@@' not in s, re.findall(r'@@\w+@@', s)
    (ROOT / 'docs' / 'tail_diagnostics.md').write_text(s)
    print('written', len(s.splitlines()), 'lines')


if __name__ == '__main__':
    main()
