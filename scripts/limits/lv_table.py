"""Hash levels on LiDAR (brief "levels"): per method of a run, the classes (found within 2 m and 5 deg, near within
15 m, wrong place beyond, none), candidates and times per query (lookup and the rest, level 1 and level 2), against a
reference run (same class, found gained, found lost). With ``--oracle`` (CSV of scripts/limits/lv_oracle_lidar.py on
the same queries) the reference-found queries that a method loses get the oracle reason: no true level-2 triple
passes the key and the tests ("not built"), or one does and the vote or the decision loses it ("lost in the vote").

    env -u PYTHONPATH uv run python scripts/limits/lv_table.py lv-gs-val:ours_gpu_tri_comb_lv2a3 \
        lv-gs-val:ours_gpu_tri_comb_lv2f3 --ref ref2-gpu-gs-val:ours_gpu_tri_comb [--oracle <csv> --rule compact3]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0


def load(spec: str) -> pd.DataFrame:
    run, _, meth = spec.rpartition(':')
    run, _, pack = run.partition('/')
    rd = work_root() / 'runs' / run
    path = rd / 'results' / pack / f'{meth}.jsonl' if pack else rd / 'results' / f'{meth}.jsonl'
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        est = r.get('est')
        if 'cls' in r:
            cls = r['cls']
        elif est is None or r.get('status') not in ('ok', 'late'):
            cls = 'none'
        else:
            te, re_ = float(r['te']), float(r['re'])
            cls = 'found' if te <= FOUND_M and re_ <= FOUND_DEG else ('near' if te <= WRONG_M else 'wrong')
        row = dict(uid=r['uid'], set=r.get('set'), cls=cls, backend_s=r.get('backend_s', np.nan),
                   lookup_s=r.get('t_lookup_s', 0.0) or 0.0)
        for k, v in r.items():
            if k.startswith('t_level2'):
                row[k[2:]] = v
        dbg = rd / 'debug' / meth / f"{r['uid']}.npz" if not pack else None
        if dbg is not None and dbg.exists():
            t = str(np.load(dbg)['text'])
            for k in ('candidates', 'fits'):
                m = re.search(rf'\b{k}=(\d+)', t)
                row[k] = int(m.group(1)) if m else 0
        rows.append(row)
    return pd.DataFrame(rows).set_index('uid')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--oracle', default=None)
    ap.add_argument('--rule', default='compact3')
    a = ap.parse_args()
    ref = load(a.ref)
    orc = pd.read_csv(a.oracle).set_index('uid') if a.oracle else None
    cols = {'reference': ref}
    for spec in a.runs:
        cols[spec] = load(spec)
    print('| | ' + ' | '.join(cols) + ' |')
    print('|---' * (len(cols) + 1) + '|')

    def line(name, f):
        print(f'| {name} | ' + ' | '.join(f(d) for d in cols.values()) + ' |')
    for c in ('found', 'near', 'wrong', 'none'):
        line(c, lambda d, c=c: str(int((d.cls == c).sum())))
    line('same class as the reference', lambda d: str(int((d.join(ref[['cls']], rsuffix='_r').eval('cls == cls_r')).sum())))
    line('found gained / lost', lambda d: '{} / {}'.format(
        int(((d.cls == 'found') & (ref.cls.reindex(d.index) != 'found')).sum()),
        int(((d.cls != 'found') & (ref.cls.reindex(d.index) == 'found')).sum())))
    line('answered at level 2', lambda d: str(int((d.get('level2_answered', pd.Series(0, d.index)) > 0).sum())))
    line('level-2 lookup candidates (median)', lambda d: f"{d['level2_candidates'].median():.0f}"
         if 'level2_candidates' in d else '-')
    line('level-2 voting candidates after the tests (median)', lambda d: f"{d['level2_filtered'].median():.0f}"
         if 'level2_filtered' in d else '-')
    line('voting candidates of the answer path (median)', lambda d: f"{d['fits'].median():.0f}" if 'fits' in d else '-')
    line('lookup time ms (median, level 1 + level 2)', lambda d: '{:.1f}'.format(
        1e3 * (d.lookup_s + d.get('level2_lookup_s', 0.0)).median()))
    line('rest of the back-end ms (median)', lambda d: '{:.1f}'.format(
        1e3 * (d.backend_s - d.lookup_s - d.get('level2_lookup_s', 0.0)).median()))
    line('back-end ms (median)', lambda d: f'{1e3 * d.backend_s.median():.1f}')
    for spec, d in list(cols.items())[1:]:
        if 'level2_answered' in d:
            a2 = d.level2_answered > 0
            print(f'{spec}: back-end ms median, stopped at level 2 {1e3 * d.backend_s[a2].median():.1f} '
                  f'({int(a2.sum())}), with the fallback {1e3 * d.backend_s[~a2].median():.1f} ({int((~a2).sum())})')
        if orc is not None:
            lost = d.index[(d.cls != 'found') & (ref.cls.reindex(d.index) == 'found')]
            o = orc.reindex(lost)
            k = f'{a.rule}_l2_attr'
            built = o[k] > 0
            print(f'{spec}: {len(lost)} reference-found queries lost; ORACLE: no true level-2 triple passes the key '
                  f'and the tests {int((~built & o[k].notna()).sum())}, one passes (lost in the vote or the decision) '
                  f'{int(built.sum())}, not in the oracle file {int(o[k].isna().sum())}')
            for u in lost:
                print(f'   {u} set {d.set[u]} class {d.cls[u]} oracle true level-2 {o.loc[u, f"{a.rule}_l2_true"]} '
                      f'passing {o.loc[u, k]} objects true {o.loc[u, f"{a.rule}_obj_true"]}'
                      if u in orc.index else f'   {u} not in the oracle file')


if __name__ == '__main__':
    main()
