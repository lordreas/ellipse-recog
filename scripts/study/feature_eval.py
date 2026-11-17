"""Scale plan S5, step 4: tables of the prototype runs against the frozen triples (evaluation side).

Per method and query set: found = answered and within 2 m and 5 deg before ICP (% of all queries of the set,
with the count); near = answered, not found, within 15 m; wrong place = answered, more than 15 m off; for
not-in-map sets the answered count; (0.25 m, 2 deg) before / after the common ICP; found after ICP;
candidates per query (median): lookup rows that reach the fits (key mode: after the key; cos mode: the rows
that pass the class test, ``fits``), and the lookup rows without a class test (``key_rows_in``, or the
engine's ``candidates`` in cos mode); share of queries at the cap. Freeway sets FC are split at 30 m.

  env -u PYTHONPATH uv run python scripts/study/feature_eval.py --runs engine-tri-val scale-f-val-key scale-f-val-cos
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.metrics import correct, errors  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

W = work_root()
CAP = 400_000
ORDER = ['A', 'B', 'B2', 'C', 'D', 'E', 'FA', 'FB', 'FC 15-30 m', 'FC 30-50 m', 'FE', 'FN']


def debug_text(run: str, method: str, uid: str) -> dict:
    p = W / 'runs' / run / 'debug' / method / f'{uid}.npz'
    try:
        text = str(np.load(p)['text'])
    except Exception:
        return {}
    return {k: int(v) for k, v in re.findall(r'\b(candidates|fits|key_rows_in|key_rows_out|count)=(\d+)', text)}


def load(runs, uids=None) -> pd.DataFrame:
    parts = []
    for r in runs:
        d = load_results(W / 'runs' / r)
        if uids is not None:
            d = d[d['uid'].isin(uids)]
        dbg = pd.DataFrame([debug_text(r, m, u) for m, u in zip(d['method'], d['uid'])], index=d.index)
        parts.append(d.join(dbg).assign(run=r))
    d = pd.concat(parts, ignore_index=True)
    if 'near_map_m' not in d:
        q = pd.concat([pd.read_csv(REPO / 'configs' / 'splits' / s / 'queries.csv') for s in ('outbound', 'freeway')])
        d = d.merge(q[['sequence', 'lidar_stamp', 'near_map_m']].drop_duplicates(['sequence', 'lidar_stamp']),
                    on=['sequence', 'lidar_stamp'], how='left')
    d['grp'] = np.where(d['set'] == 'FC', np.where(d['near_map_m'] < 30, 'FC 15-30 m', 'FC 30-50 m'), d['set'])
    return d


def table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, g), s in d.groupby(['method', 'grp'], sort=False):
        te, _ = errors(s, False)
        ans = (s['status'] == 'ok').to_numpy()
        found = correct(s, '2m5d')
        inmap = bool(s['label'].isin(('same', 'opposite')).all() or str(g).startswith('FC'))   # FC: 15-50 m, in map
        cand_used = s['fits'] if 'fits' in s else np.nan
        cand_look = s['key_rows_in'].fillna(s['candidates']) if 'key_rows_in' in s else s.get('candidates')
        rows.append(dict(
            method=m, set=g, n=len(s), found=int(found.sum()), found_pct=100 * found.mean(),
            near=int((ans & ~found & (te <= 15)).sum()), wrong_place=int((ans & (te > 15)).sum()),
            answered=int(ans.sum()), inmap=inmap,
            precise=int(correct(s, '0.25m2d').sum()),
            precise_icp=int(correct(s, '0.25m2d', True).sum()) if 'te_icp' in s else -1,
            found_icp=int(correct(s, '2m5d', True).sum()) if 'te_icp' in s else -1,
            cand_used_med=float(np.nanmedian(cand_used)) if len(s) else np.nan,
            cand_lookup_med=float(np.nanmedian(cand_look)) if cand_look is not None else np.nan,
            capped_pct=100 * float((cand_look >= CAP).mean()) if cand_look is not None else np.nan,
            errors=int((s['status'] == 'error').sum())))
    t = pd.DataFrame(rows)
    t['o'] = t['set'].map({k: i for i, k in enumerate(ORDER)})
    return t.sort_values(['method', 'o']).drop(columns='o')


def markdown(t: pd.DataFrame, ref: str | None = None) -> str:
    lines = ['| method | set | n | found | near / wrong place | (0.25 m, 2 deg) before / after ICP | found after ICP | '
             'candidates used, median | lookup rows, median | at the cap |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in t.itertuples():
        f = (f'{r.found:,} ({r.found_pct:.1f}%)' if r.inmap else f'{r.answered} answered')
        lines.append(f'| {r.method} | {r.set} | {r.n:,} | {f} | {r.near} / {r.wrong_place} | {r.precise:,} / '
                     f'{r.precise_icp:,} | {r.found_icp:,} | {r.cand_used_med:,.0f} | {r.cand_lookup_med:,.0f} | '
                     f'{r.capped_pct:.0f}% |')
    return '\n'.join(lines)


def totals(t: pd.DataFrame) -> pd.DataFrame:
    i = t[t['inmap']]
    o = t[~t['inmap']]
    a = i.groupby('method').agg(n=('n', 'sum'), found=('found', 'sum'), near=('near', 'sum'),
                                wrong_place=('wrong_place', 'sum'))
    a['found_pct'] = 100 * a['found'] / a['n']
    a['not_in_map_answered'] = o.groupby('method')['answered'].sum()
    a['not_in_map_n'] = o.groupby('method')['n'].sum()
    return a.fillna(0)


def no_line(d: pd.DataFrame) -> pd.DataFrame:
    """The decision without a line (docs/night_2026-11-13.md; ``scripts/study/freeway_decision.py``), offline on the
    stored groups of every row: accept the group with the largest count if it has at least 3 times the count of
    the best group more than 5 m away and its a-contrario bound is below 0.01. Nothing is tuned. Right = the
    accepted group within 2 m and 5 deg of the truth; near = within 15 m otherwise; wrong place = farther."""
    import math
    sys.path.insert(0, str(REPO / 'scripts' / 'study'))
    from scipy.spatial import cKDTree
    from vote_decision import chance_p, log10_nfa
    maps, out = {}, []
    for i, r in enumerate(d.itertuples()):
        split = 'freeway' if str(r.set).startswith('F') else 'outbound'
        if split not in maps:
            lm = np.load(W / 'maps' / split / 'ours-681279b46ff1' / 'landmarks.npz')['xyz'].astype(float)
            maps[split] = (lm, cKDTree(lm))
        lm, tree = maps[split]
        p = W / 'runs' / r.run / 'debug' / r.method / f'{r.uid}.npz'
        acc, kind = False, ''
        if p.exists():
            z = np.load(p, allow_pickle=True)
            gc = z['group_count'].astype(float) if 'group_count' in z.files else np.zeros(0)
            if len(gc):
                b = int(np.argmax(gc))
                gpos = z['group_t_cm'][b] / 100.0
                gt = np.asarray(r.gt, float).reshape(4, 4)
                dyaw = abs((float(z['group_yaw'][b]) - math.atan2(gt[1, 0], gt[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
                dist = float(np.linalg.norm(gpos[:2] - gt[:2, 3]))
                pch = chance_p(tree, lm, gpos, 0.8, np.random.default_rng(i))
                n, k, H = int(z['n']), int(gc[b]), int(z['vote_total']) if 'vote_total' in z.files else 1
                far = np.linalg.norm(z['group_t_cm'][:, :2] / 100 - gpos[:2], axis=1) > 5
                k2 = int(gc[far].max()) if far.any() else 0
                acc = bool(k > 0 and k >= 3 * max(k2, 1) and log10_nfa(k, n, pch, H) < math.log10(0.01))
                if acc:
                    kind = 'right' if (dist <= 2 and dyaw <= math.radians(5)) else ('near' if dist <= 15 else 'wrong place')
        out.append(dict(method=r.method, grp=r.grp, uid=r.uid, inmap=r.label in ('same', 'opposite') or r.set == 'FC',
                        accepted=acc,
                        kind=kind))
    o = pd.DataFrame(out)
    rows = []
    for (m, g), s in o.groupby(['method', 'grp'], sort=False):
        rows.append(dict(method=m, set=g, n=len(s), right=int((s.kind == 'right').sum()),
                         near=int((s.kind == 'near').sum()), wrong_place=int((s.kind == 'wrong place').sum()),
                         answered=int(s.accepted.sum()), inmap=bool(s.inmap.all())))
    t = pd.DataFrame(rows)
    t['o'] = t['set'].map({k: i for i, k in enumerate(ORDER)})
    return t.sort_values(['method', 'o']).drop(columns='o')


def md(t: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional ``tabulate`` package."""
    t = t.reset_index() if index else t
    fmt = lambda v: f'{v:,.1f}' if isinstance(v, float) else (f'{v:,}' if isinstance(v, (int, np.integer)) else str(v))
    lines = ['| ' + ' | '.join(map(str, t.columns)) + ' |', '|' + '---|' * len(t.columns)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in t.itertuples(index=False)]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--same-queries', action='store_true', help='only queries present in every run')
    ap.add_argument('--uids-from', default=None, help='only the queries of this run')
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-line', action='store_true', help='also the decision without a line, offline')
    a = ap.parse_args()
    uids = None
    if a.same_queries:
        sets = [set(load_results(W / 'runs' / r)['uid']) for r in a.runs]
        uids = set.intersection(*sets)
    if a.uids_from:
        uids = set(load_results(W / 'runs' / a.uids_from)['uid'])
    d = load(a.runs, uids)
    t = table(d)
    text = markdown(t) + '\n\nIn-map totals:\n\n' + md(totals(t))
    if a.no_line:
        nl = no_line(d)
        text += '\n\nDecision without a line (offline on the stored groups):\n\n' + md(nl, index=False)
        tot = nl[nl.inmap].groupby('method')[['n', 'right', 'near', 'wrong_place']].sum()
        tot['right_pct'] = 100 * tot.right / tot.n
        tot['not_in_map_answered'] = nl[~nl.inmap].groupby('method')['answered'].sum()
        text += '\n\nIn-map totals, without a line:\n\n' + md(tot.fillna(0))
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        t.to_csv(Path(a.out).with_suffix('.csv'), index=False)


if __name__ == '__main__':
    main()
