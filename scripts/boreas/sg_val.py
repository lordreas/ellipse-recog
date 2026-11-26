"""Glen Shields validation of the SegMatch baseline: classes per least cluster size; the choice of the tuned value.

Rule (written before the validation runs were read): the tuned least cluster size is the smallest value with no
wrong place (beyond 15 m) among the in-map validation queries (sets A, B, B2, C, D) and no answer to the not-in-map
validation queries (set E). The published value is 4 (paper Table I).

  env -u PYTHONPATH uv run python scripts/boreas/sg_val.py sg-gs-val-sub sg-gs-val-scan sg-gs-val-scan-dense
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg_lib import SEG_ROOT, TABLES  # noqa: E402
from sg_table import load_rows  # noqa: E402


def table(run_id: str) -> tuple[list[str], int | None]:
    df = load_rows(run_id)
    cols = [c for c in df.columns if c not in ('gt', 'est') and not c.endswith('_T')]
    df[cols].sort_values(['set', 'sequence', 'lidar_stamp']).to_csv(TABLES / f'sg-{run_id.removeprefix("sg-")}.csv',
                                                                       index=False)
    gs = sorted(int(m.group(1)) for c in df.columns if (m := re.fullmatch(r'gc(\d+)_cls', c)))
    inmap = df[df['set'] != 'E']
    e = df[df['set'] == 'E']
    L = [f'### {run_id} ({len(inmap)} in-map, {len(e)} not-in-map validation queries)', '',
         '| least cluster size | found | near | wrong place | none | set E answered |', '|---:|---:|---:|---:|---:|---:|']
    tuned = None
    for g in gs:
        c = inmap[f'gc{g}_cls'].value_counts()
        ea = int((e[f'gc{g}_cls'] != 'none').sum())
        L.append(f'| {g} | {c.get("found", 0)} | {c.get("near", 0)} | {c.get("wrong", 0)} | {c.get("none", 0)} | {ea} |')
        if tuned is None and c.get('wrong', 0) == 0 and ea == 0:
            tuned = g
    per_set = inmap.groupby('set')['gc4_cls'].apply(lambda s: int((s == 'found').sum())).to_dict()
    L += ['', f'Found per set at the published value 4: {per_set}; tuned least cluster size: {tuned}.',
          f'Median segments per query {inmap["segments"].median():.0f}; with a true map segment (ORACLE) '
          f'{inmap["o_seg_true"].median():.0f}; true pair among the k nearest {inmap["o_knn_true"].median():.0f}; '
          f'and passing the forest {inmap["o_rf_true"].median():.0f}; candidates after the forest '
          f'{inmap["n_cand"].median():.0f}; method time median {inmap["method_s"].median():.2f} s.', '']
    return L, tuned


def main():
    out, choice = ['# SegMatch, Glen Shields validation', ''], {}
    for run_id in sys.argv[1:]:
        L, tuned = table(run_id)
        out += L
        choice[run_id] = tuned
    (SEG_ROOT / 'sg-gs-val.md').write_text('\n'.join(out) + '\n')
    (SEG_ROOT / 'sg-gs-val.json').write_text(json.dumps(choice, indent=1))
    print('\n'.join(out))
    print(choice)


if __name__ == '__main__':
    main()
