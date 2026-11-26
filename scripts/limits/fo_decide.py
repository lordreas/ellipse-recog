"""F2a: the engine's decision on the B-bin lists of ``fo_run.py`` (agent "fwopp", docs/lidar_fw_opposite.md).

Variants: the first B' verified groups (B' = 8 ... 512, stable choose order, no candidate cap), the top group by the
count (the engine) or by the binomial tail of the count at the chance rate of its place (``tail``), the engine's
decision without a line (ratio 3 against the best count farther than 5 m; bound with H = the fits, at least the map
views, and the local term at the top's pooled pose), and the object check of the reference on top (a group refused only
by the ratio is accepted if its object count passes the ratio). No ground truth enters a decision; the truth gives the
labels (found / near / wrong place) and the ORACLE columns.

    env -u PYTHONPATH uv run python scripts/limits/fo_decide.py --tag l512 --sets tune same gse
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402

N_VIEWS = 22003        # map views of the freeway map (the method's n_views; printed by fo_run.py)


def chance_table():
    z = np.load(L.work_root() / 'demos' / 'scale' / 'kernels' / 'chance' / 'freeway-ours-681279b46ff1-r0.8.npz')
    return dict(key=z['key'], p=z['p'], cell=float(z['cell']), origin=z['origin'], default=float(z['default']))


def variants():
    out = []
    for order in ('count', 'tail'):
        for b in L.PREFIXES:
            out.append((f'{order}{b}', order, b))
    return out


def evaluate(name: str, kind: str, chance) -> 'pd.DataFrame':
    import pandas as pd
    from ellipse_recog.core.decision import chance_at
    d = pd.read_csv(L.OUT / 'runs' / f'{name}.csv')
    z = dict(np.load(L.OUT / 'runs' / f'{name}.npz'))      # in memory (an NpzFile reads an array at every access)
    in_map = kind != 'gse' and not name.endswith('-ctl')
    Q = {q['uid']: q for q in L.queries(kind.replace('-ctl', ''))}
    rows = []
    for i, r in enumerate(d.itertuples()):
        q = Q[r.uid]
        row = dict(uid=r.uid, set=r.set, s=r.s, near_map_m=r.near_map_m, ref_cls=getattr(r, 'ref_cls', ''))
        a, b = int(z['g_off'][i]), int(z['g_off'][i + 1])
        ta, tb = int(z['t_off'][i]), int(z['t_off'][i + 1])
        tops = {int(k): z['shc'][ta + j] for j, k in enumerate(z['tops'][ta:tb])}
        n = int(r.n)
        tg = L.true_groups(z['g_R'][a:b], z['g_t'][a:b], q['T']) if (in_map and b > a) else np.zeros(b - a, bool)
        for vname, order, B in variants():
            m = min(B, b - a)
            if m == 0:
                row[vname] = 'none'
                continue
            cnt, vts, t = z['g_count'][a:a + m], z['g_votes'][a:a + m], z['g_t'][a:a + m]
            top = L.top_of(cnt, vts, t, n, chance, order)
            p = chance_at(chance, t[top])
            dec = L.decide(cnt, vts, t, top, n, int(r.fits), N_VIEWS, p, tops[top])
            acc = dec['accepted']
            if not acc and dec['bound_ok'] and not dec['ratio_ok']:
                oc = z['g_oc'][a:a + m]
                if (oc >= 0).all():
                    acc = L.objcheck_accepts(oc, t, top)
            T = L.pose(z['g_R'][a + top], z['g_t'][a + top]) if acc else None
            row[vname] = L.classify(T, q['T'], in_map)
            row[f'{vname}_toptrue'] = int(tg[top]) if in_map else 0
            row[f'{vname}_intrue'] = int(tg[:m].any()) if in_map else 0
            row[f'{vname}_why'] = ('' if dec['accepted'] else
                                   ('objcheck' if acc else
                                    ('ratio' if dec['bound_ok'] else ('bound' if dec['ratio_ok'] else 'both'))))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='l512')
    ap.add_argument('--sets', nargs='+', default=['tune'])
    a = ap.parse_args()
    chance = chance_table()
    lines = []
    for kind in a.sets:
        name = f'{a.tag}-{kind}'
        df = evaluate(name, kind, chance)
        out = L.TABLES / f'fo-f2a-{kind}.csv'
        df.to_csv(out, index=False)
        lines += [f'## {name} ({len(df)} scans)', '',
                  '| Variant | found | near | wrong place | refused | ORACLE: top true / true in list |', '|---|---|---|---|---|---|']
        if 'ref_cls' in df and df.ref_cls.astype(str).str.len().gt(0).any():
            v = df.ref_cls.value_counts()
            lines.append(f"| reference with object check (method) | {v.get('found', 0)} | {v.get('near', 0)} | "
                         f"{v.get('wrong', 0)} | {v.get('none', 0)} | |")
        for vname, _, _ in variants():
            v = df[vname].value_counts()
            lines.append(f"| {vname} | {v.get('found', 0)} | {v.get('near', 0)} | {v.get('wrong', 0)} | "
                         f"{v.get('none', 0)} | {int(df.get(vname + '_toptrue', 0).sum())} / "
                         f"{int(df.get(vname + '_intrue', 0).sum())} |")
        lines.append('')
        print(f'-> {out}', flush=True)
    (L.OUT / f'fo-f2a-{a.tag}-{"-".join(a.sets)}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
