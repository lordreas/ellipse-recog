"""Tables of the CPU benches for docs/scale_cpu.md, with the GPU bench of the same queries beside them.

Rows: the last row of every (tag, variant, threads) of the given tags; rows measured while other processes used more
than 0.6 cores (column other_cores) are left out (the blocks of 2026-11-19 that ran beside a busy wait loop were
repeated with the same tags, scripts/cpu/cpu_bench_repeat.sh; the raw files keep both).

    env -u PYTHONPATH uv run python scripts/study/cpu_tables.py --prefix idle
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

GPU = {('outbound', 'tri'): ('kernels', 'ours_gpu_tri_comb', 'idle-gs-tri'),
       ('outbound', 'quad'): ('quads', 'ours_gpu_quad_comb', 'idle-q2-gs'),
       ('freeway', 'tri'): ('kernels', 'ours_gpu_tri_comb', 'idle-fw-tri'),
       ('freeway', 'quad'): ('quads', 'ours_gpu_quad_comb', 'idle-q2-fw')}
STAGES = ('pool', 'lookup', 'fit', 'vote', 'members', 'pooled', 'regroup', 'group')
MAIN = [('plain C++ (A)', '-a'), ('ISPC, AVX-512 (B)', '-b'), ('ISPC, AVX2 build (B)', '-b2'),
        ('ISPC + stored descriptors, AVX-512', '-b-store'), ('ISPC + stored descriptors, AVX2 build', '-b2-store')]
OPTIONS = [('plain C++, stored descriptors', '-a-store'), ('plain C++, count then write', '-a-cw'),
           ('plain C++, AVX2 build', '-a2'), ('plain C++, no prefetch', '-a-nopf'), ('ISPC, no prefetch', '-b-nopf')]


def gpu(split: str, kind: str) -> pd.Series:
    from ellipse_recog.boreas.paths import work_root
    folder, variant, tag = GPU[(split, kind)]
    t = pd.read_csv(work_root() / 'demos' / 'scale' / folder / f'bench_{split}.csv')
    return t[(t['variant'] == variant) & (t['tag'] == tag)].iloc[-1]


def rows(prefix: str, split: str) -> pd.DataFrame:
    from ellipse_recog.boreas.paths import work_root
    t = pd.read_csv(work_root() / 'demos' / 'scale' / 'cpu' / f'bench_{split}.csv')
    t = t[t['tag'].astype(str).str.startswith(prefix)].copy()
    t = t[t['other_cores'] <= 0.6]
    t['kind'] = t['variant'].str.extract(r'ours_cpu_(tri|quad)_comb')[0]
    return t.drop_duplicates(['tag', 'variant', 'threads'], keep='last')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='idle')
    a = ap.parse_args()
    for split in ('freeway', 'outbound'):
        t = rows(a.prefix, split)
        print(f'\n## {split}: engine ms median at 1 / 4 / 8 / 16 threads; p95 and largest at 8 threads\n')
        print('| Variant | Kind | 1 | 4 | 8 | 16 | p95 / max at 8 | Lookup ms median at 1 / 8 | Other cores (max) | '
              'Same answers as the GPU bench |')
        print('|' + '---|' * 10)
        for kind in ('tri', 'quad'):
            for label, suf in MAIN:
                d = t[(t['tag'] == a.prefix + suf) & (t['kind'] == kind)].set_index('threads')
                if d.empty:
                    continue
                ms = ' | '.join(f"{d.at[n, 'ms_med']:.1f}" if n in d.index else '' for n in (1, 4, 8, 16))
                p8 = f"{d.at[8, 'ms_p95']:.1f} / {d.at[8, 'ms_max']:.1f}" if 8 in d.index else ''
                lk = ' / '.join(f"{d.at[n, 'lookup_s_med']:.1f}" if n in d.index else '' for n in (1, 8))
                same = ', '.join(f"{int(r.ref_compared - r.ref_status_differ)}/{int(r.ref_compared)}"
                                 for r in d.itertuples())
                print(f"| {label} | {kind} | {ms} | {p8} | {lk} | {d['other_cores'].max():.2f} | {same}; "
                      f"pose <= {d['ref_max_pos_diff_m'].max():.1e} m |")
            g = gpu(split, kind)
            print(f"| GPU (stored bench `{GPU[(split, kind)][2]}`) | {kind} | | | {g['ms_med']:.2f} | | "
                  f"{g['ms_p95']:.2f} / {g['ms_max']:.2f} | | | |")
        print(f'\n## {split}: stage medians at 8 threads, ms ({" / ".join(STAGES)}), working memory, map\n')
        print('| Variant | Kind | Stages | Engine median | Working MB median / max | Map MB | Tested median |')
        print('|' + '---|' * 7)
        for kind in ('tri', 'quad'):
            for label, suf in MAIN + OPTIONS:
                d = t[(t['tag'] == a.prefix + suf) & (t['kind'] == kind) & (t['threads'] == 8)]
                if d.empty:
                    continue
                r = d.iloc[-1]
                st = ' / '.join(f"{r[f'{s}_s_med']:.2f}" for s in STAGES)
                print(f"| {label} | {kind} | {st} | {r['ms_med']:.1f} | {r['work_mb_med']:.1f} / {r['work_mb_max']:.1f} | "
                      f"{r['map_mb']:.1f} | {r['tested_med']:,.0f} |")
            g = gpu(split, kind)
            print(f"| GPU | {kind} | | {g['ms_med']:.2f} | {g['work_mb_med']:.1f} / {g['work_mb_max']:.1f} | "
                  f"{g['map_mb']:.1f} | |")
        print(f'\n## {split}: map parts and process memory\n')
        for kind in ('tri', 'quad'):
            for label, suf in (('recomputed', '-a'), ('stored descriptors', '-b-store')):
                d = t[(t['tag'] == a.prefix + suf) & (t['kind'] == kind)]
                if d.empty:
                    continue
                r = d.iloc[0]
                parts = {k: round(v, 1) for k, v in json.loads(r['map_parts_mb']).items()}
                print(f"- {kind}, {label}: {parts}; RSS after the load {r['rss_after_mb']:.0f} MB, largest RSS "
                      f"{d['maxrss_mb'].max():.0f} MB; build {r['build_s']:.1f} s")
        print(f"\nload average at the start of the blocks: {t['loadavg_start'].min():.2f} to {t['loadavg_start'].max():.2f}; "
              f"other processes {t['other_cores'].min():.2f} to {t['other_cores'].max():.2f} cores")


if __name__ == '__main__':
    main()
