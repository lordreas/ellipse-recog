"""Tables of the CPU benches of the upright-free quad reference (docs/scale_cpu3d.md), with the GPU bench of the same
queries (scripts/cpu/cpu3d_gpu8.sh bench, tag g8-a) beside them.

Rows: the last row of every (tag, variant, threads) of the tags with the given prefix (scripts/cpu/cpu3d_bench_chain.sh
<prefix>). ``--max-other c``: leave out rows measured while other processes used more than c cores (the idle tables;
default: keep all, the under-load tables).

    env -u PYTHONPATH uv run python scripts/study/cpu3d_tables.py --prefix load-a
    env -u PYTHONPATH uv run python scripts/study/cpu3d_tables.py --prefix idle --max-other 0.6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

KM = {'freeway': 57.36, 'outbound': 6.66}
STAGES = ('pool', 'lookup', 'fit', 'vote', 'vgroup', 'vtop', 'vnb', 'members', 'group', 'decide')
MAIN = [('plain C++ (A)', '-a'), ('ISPC (B)', '-b'), ('ISPC + stored descriptors', '-b-store'),
        ('8-byte quads, plain C++', '-a8'), ('8-byte quads, ISPC', '-b8'),
        ("today's bins, plain C++", '-old-a'), ("today's bins, ISPC", '-old-b'),
        ("today's bins, ISPC + stored descriptors", '-old-b-store')]


def gpu(split: str, variant: str, tag: str = 'g8-a') -> pd.DataFrame:
    from ellipse_recog.boreas.paths import work_root
    t = pd.read_csv(work_root() / 'demos' / 'scale' / 'cpu3d' / f'bench_{split}.csv')
    return t[(t['variant'] == variant) & (t['tag'] == f'{tag}-{"gs" if split == "outbound" else "fw"}')]


def rows(prefix: str, split: str, max_other: float | None) -> pd.DataFrame:
    from ellipse_recog.boreas.paths import work_root
    t = pd.read_csv(work_root() / 'demos' / 'scale' / 'cpu3d' / 'cpu' / f'bench_{split}.csv')
    t = t[t['tag'].astype(str).str.startswith(prefix + '-')].copy()
    if max_other is not None:
        t = t[t['other_cores'] <= max_other]
    return t.drop_duplicates(['tag', 'variant', 'threads'], keep='last')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='load-a')
    ap.add_argument('--max-other', type=float, default=None)
    a = ap.parse_args()
    for split in ('freeway', 'outbound'):
        t = rows(a.prefix, split, a.max_other)
        if t.empty:
            continue
        print(f'\n## {split}: engine ms median at 1 / 8 / 16 threads; p95 / largest at 8 and 16 threads\n')
        print('| Variant | 1 | 8 | 16 | p95 / max at 8 | p95 / max at 16 | Load average | Other cores | '
              'Same answers as the GPU bench (per thread count) |')
        print('|' + '---|' * 9)
        for label, suf in MAIN:
            d = t[t['tag'] == a.prefix + suf].set_index('threads')
            if d.empty:
                continue
            ms = ' | '.join(f"{d.at[n, 'ms_med']:.1f}" if n in d.index else '' for n in (1, 8, 16))
            p = ' | '.join(f"{d.at[n, 'ms_p95']:.1f} / {d.at[n, 'ms_max']:.1f}" if n in d.index else '' for n in (8, 16))
            same = ', '.join(f"{int(r.ref_compared - r.ref_status_differ)}/{int(r.ref_compared)}" for r in d.itertuples())
            print(f"| {label} | {ms} | {p} | {d['loadavg_start'].min():.0f}-{d['loadavg_start'].max():.0f} | "
                  f"{d['other_cores'].min():.1f}-{d['other_cores'].max():.1f} | {same}; pose <= "
                  f"{d['ref_max_pos_diff_m'].max():.1e} m |")
        for v in ('v3_quat_nb_q', 'v3_quat_nb_q8'):
            for _, g in gpu(split, v).iterrows():
                print(f"| GPU `{v}` (bench g8-a) | | {g['ms_med']:.2f} | | {g['ms_p95']:.2f} / {g['ms_max']:.2f} | | "
                      f"{float(g['loadavg_start']):.1f} | | |")
        for th in (1, 8, 16):
            print(f'\n## {split}: stage medians at {th} threads, ms ({" / ".join(STAGES)}; vgroup + vtop + vnb = vote), '
                  f'working memory, map\n')
            print('| Variant | Stages | Engine median | Engine + decision median | Working MB median / max | Map MB '
                  '(MB per km) |')
            print('|' + '---|' * 6)
            for label, suf in MAIN:
                d = t[(t['tag'] == a.prefix + suf) & (t['threads'] == th)]
                if d.empty:
                    continue
                r = d.iloc[-1]
                st = ' / '.join(f"{r.get(f'{s}_s_med', float('nan')):.2f}" for s in STAGES)
                print(f"| {label} | {st} | {r['engine_s_med']:.1f} | {r['ms_med']:.1f} | {r['work_mb_med']:.1f} / "
                      f"{r['work_mb_max']:.1f} | {r['map_mb']:.1f} ({r['map_mb'] / KM[split]:.2f}) |")
        print(f'\n## {split}: map parts (MB) and process memory\n')
        for label, suf in MAIN:
            d = t[t['tag'] == a.prefix + suf]
            if d.empty:
                continue
            r = d.iloc[0]
            parts = {k: round(v, 1) for k, v in json.loads(r['map_parts_mb']).items()}
            print(f"- {label}: {parts}; RSS after the load {r['rss_after_mb']:.0f} MB, largest RSS "
                  f"{d['maxrss_mb'].max():.0f} MB; map build {r['build_s']:.1f} s")
        print(f"\nload average at the start of the blocks: {t['loadavg_start'].min():.1f} to "
              f"{t['loadavg_start'].max():.1f}; other processes {t['other_cores'].min():.1f} to "
              f"{t['other_cores'].max():.1f} cores")


if __name__ == '__main__':
    main()
