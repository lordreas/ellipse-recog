"""Tables of the ORACLE files of the hash levels (brief "levels"; docs/sat_levels.md): per object rule and level-2 rule,
the medians per query and the number of queries with at least one true level-2 tuple after each test.

    env -u PYTHONPATH uv run python scripts/aerial/lv_tables.py
"""
from __future__ import annotations

import glob
import os

import pandas as pd

W = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')


def rules_of(df, suffix):
    return sorted({c[:-len(suffix)] for c in df.columns if c.endswith(suffix)})


def main():
    print('| file | rule | objects | true objects | level-2 per query | true | after key | after attributes | '
          'after directions | queries |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for f in sorted(glob.glob(f'{W}/demos/aerial/diag/lv-oracle-t*.csv')):
        df = pd.read_csv(f)
        for r in rules_of(df, '_l2_true'):
            m = df[[f'{r}_obj', f'{r}_obj_true', f'{r}_l2']].median()
            n = [int((df[f'{r}_{k}'] > 0).sum()) for k in ('l2_true', 'l2_key', 'l2_attr', 'l2_dir')]
            print(f'| {os.path.basename(f)[10:-4]} (triples) | {r} | {m.iloc[0]:.0f} | {m.iloc[1]:.0f} | {m.iloc[2]:.0f} | '
                  + ' | '.join(str(v) for v in n) + f' | {len(df)} |')
    for f in sorted(glob.glob(f'{W}/demos/aerial/diag/lv-oracle-pairs-*.csv')):
        df = pd.read_csv(f)
        for r in rules_of(df, '_p_true'):
            m = df[[f'{r}_obj', f'{r}_obj_true', f'{r}_p']].median()
            n = [int((df[f'{r}_{k}'] > 0).sum()) for k in ('p_true', 'p_key', 'p_attr', 'p_dir')]
            print(f'| {os.path.basename(f)[16:-4]} (pairs) | {r} | {m.iloc[0]:.0f} | {m.iloc[1]:.0f} | {m.iloc[2]:.0f} | '
                  + ' | '.join(str(v) for v in n) + f' | {len(df)} |')
    print()
    print('| LiDAR file | rule | objects | true objects | level-2 per query | true | after key | after shape | '
          'after orientation | queries |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for f in sorted(glob.glob(f'{W}/demos/limits/tables/lv-oracle-lidar*.csv')):
        df = pd.read_csv(f)
        for r in rules_of(df, '_l2_true'):
            m = df[[f'{r}_obj', f'{r}_obj_true', f'{r}_l2']].median()
            n = [int((df[f'{r}_{k}'] > 0).sum()) for k in ('l2_true', 'l2_key', 'l2_shape', 'l2_attr')]
            print(f'| {os.path.basename(f)[:-4]} | {r} | {m.iloc[0]:.0f} | {m.iloc[1]:.0f} | {m.iloc[2]:.0f} | '
                  + ' | '.join(str(v) for v in n) + f' | {len(df)} |')


if __name__ == '__main__':
    main()
