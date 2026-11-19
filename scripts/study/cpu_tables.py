"""Tables of the CPU benches for docs/scale_cpu.md: one row per (variant, options, threads) of a tag, with the GPU
bench of the same queries beside it.

    env -u PYTHONPATH uv run python scripts/study/cpu_tables.py --tags idle-a idle-b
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


def gpu_row(split: str, kind: str) -> str:
    from ellipse_recog.boreas.paths import work_root
    folder, variant, tag = GPU[(split, kind)]
    t = pd.read_csv(work_root() / 'demos' / 'scale' / folder / f'bench_{split}.csv')
    r = t[(t['variant'] == variant) & (t['tag'] == tag)].iloc[-1]
    return (f"| GPU `{variant}` (stored bench `{tag}`) | | {r['loadavg_start']:.2f} | {r['ms_med']:.2f} / {r['ms_p95']:.2f} / "
            f"{r['ms_max']:.2f} | | {r['map_mb']:.1f} | {r['work_mb_max']:.1f} | {int(r['answered'])} | |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    a = ap.parse_args()
    from ellipse_recog.boreas.paths import work_root
    out = work_root() / 'demos' / 'scale' / 'cpu'
    for split in ('freeway', 'outbound'):
        p = out / f'bench_{split}.csv'
        if not p.exists():
            continue
        t = pd.read_csv(p)
        t = t[t['tag'].isin(a.tags)]
        for kind in ('tri', 'quad'):
            d = t[t['variant'].str.startswith(f'ours_cpu_{kind}_comb')]
            if d.empty:
                continue
            print(f'\n### {split}, {kind}\n')
            print('| Variant | Threads | Load average | Engine ms median / p95 / max | Stage medians, ms: '
                  + ' / '.join(STAGES) + ' | Map MB | Working MB median / max | Answered | Same answers as the GPU bench |')
            print('|' + '---|' * 9)
            for _, r in d.iterrows():
                opt = r['variant'].partition('@')[2] or 'plain C++'
                st = ' / '.join(f"{r[f't_{s}_s_med' if f't_{s}_s_med' in r else f'{s}_s_med']:.2f}" for s in STAGES)
                same = (f"{int(r['ref_compared']) - int(r['ref_status_differ'])} of {int(r['ref_compared'])}, "
                        f"{r['ref_max_pos_diff_m']:.1e} m")
                print(f"| {opt} ({r['tag']}) | {int(r['threads'])} | {r['loadavg_start']:.2f} | {r['ms_med']:.1f} / "
                      f"{r['ms_p95']:.1f} / {r['ms_max']:.1f} | {st} | {r['map_mb']:.1f} | {r['work_mb_med']:.1f} / "
                      f"{r['work_mb_max']:.1f} | {int(r['answered'])} | {same} |")
            print(gpu_row(split, kind))
            parts = json.loads(d.iloc[0]['map_parts_mb'])
            print('\nmap parts MB:', {k: round(v, 1) for k, v in parts.items()}, '; tested median',
                  f"{d.iloc[0]['tested_med']:,.0f}", '; RSS after load MB', f"{d.iloc[0]['rss_after_mb']:.0f}",
                  '; largest RSS MB', f"{d['maxrss_mb'].max():.0f}")


if __name__ == '__main__':
    main()
