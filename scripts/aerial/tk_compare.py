"""The comparison table of the night (lead's request of 2026-11-25 01:30; tune part, single images, tail order): per
list the ORACLE true place among the first 100 / 300, the image check with the frozen thresholds (found / near / wrong
place / control acceptances at N = 100 and 300, from imgcheck/protocol_<id>.md of scripts/aerial/ic_protocol.py),
voting candidates and engine time per query (medians; a merged row: the per-query sum of its parts).

    env -u PYTHONPATH uv run python scripts/aerial/tk_compare.py --map 625 [--md out.md]
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_cover import first_true  # noqa: E402

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial'
R = f'{OUT}/results'

# name, list (tail order), image-check id, run CSVs (g8) whose voting candidates and time add up
ROWS = {
    '625': dict(truth='tk_h12500_p5_k2-rel01-key', rows=[
        ('(a) triples, reference', 'tk-ref-B12.5km-P5-dircd12k-h25', 'tk625-ref', ['pc-tune-B12.5km-P5-dircd12k-h25']),
        ('(b) triples t12q4k (key)', 'tk-ky625-t12q4k', 'tk625-t12', ['ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k']),
        ('(c) pairs', 'tk-tune-B12.5km-P5-k2-rel01-key', 'tk625-k2', ['tk-tune-B12.5km-P5-k2-rel01-key']),
        ('(d) merged (c) + (a)', 'tk-tune-B12.5km-P5-mergedk2k3', 'tk625-mk2ref',
         ['tk-tune-B12.5km-P5-k2-rel01-key', 'pc-tune-B12.5km-P5-dircd12k-h25']),
        ('(e) merged (c) + (b)', 'tk-tune-B12.5km-P5-mergedk2t12', 'tk625-mk2t12',
         ['tk-tune-B12.5km-P5-k2-rel01-key', 'ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k']),
        ("(d') rank merge (c) + (a)", 'tk-tune-B12.5km-P5-mergedrrk2k3', 'tk625-mrrk2k3',
         ['tk-tune-B12.5km-P5-k2-rel01-key', 'pc-tune-B12.5km-P5-dircd12k-h25']),
        ("(e') rank merge (c) + (b)", 'tk-tune-B12.5km-P5-mergedrrk2t12', 'tk625-mrrk2t12',
         ['tk-tune-B12.5km-P5-k2-rel01-key', 'ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k']),
        ('(f) triples, query scale x 0.97', 'tk-tune-B12.5km-P5-k3-fit-qs0.97', 'tk625-qs097',
         ['tk-tune-B12.5km-P5-k3-fit-qs0.97']),
    ]),
    '2460': dict(truth='tk_h24800_p5o200_k2-rel01-key-all', rows=[
        ('(a) triples, reference', 'pc-tune-B24.8km-P5o200-dircd12k-h25', 'tune-B24.8km-P5o200-dircd12k-h25',
         ['pc-tune-B24.8km-P5o200-dircd12k-h25']),
        ('(b) triples t12q4k (key)', 'ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k', 'tk2460-t12',
         ['ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k']),
        ('(c) pairs', 'tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'tk-tune-B24.8km-P5o200-k2-rel01-key-all',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-all']),
        ('(d) merged (c) + (a)', 'tk-tune-B24.8km-P5o200-mergedk2k3', 'tk-tune-B24.8km-P5o200-mergedk2k3',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'pc-tune-B24.8km-P5o200-dircd12k-h25']),
        ('(e) merged (c) + (b)', 'tk-tune-B24.8km-P5o200-mergedk2t12', 'tk2460-mk2t12',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k']),
        ("(d') rank merge (c) + (a)", 'tk-tune-B24.8km-P5o200-mergedrrk2k3', 'tk2460-mrrk2k3',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'pc-tune-B24.8km-P5o200-dircd12k-h25']),
        ("(e') rank merge (c) + (b)", 'tk-tune-B24.8km-P5o200-mergedrrk2t12', 'tk2460-mrrk2t12',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k']),
        ('(f) triples t12q4k, query scale x 0.97 (every 2nd query)', 'tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97',
         'tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97', ['tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97']),
    ]),
    '2460s3': dict(truth='tk_h24800_p5o200_k2-rel01-key-s3', strip=3, rows=[
        ('(a) triples, 4,096 query triples, 2 m (bound key)', 'tk-tune-B24.8km-P5o200-dircd12kq4k-kbL', 'tk2460s-ref',
         ['tk-tune-B24.8km-P5o200-dircd12kq4k-kbL']),
        ('(b) pairs', 'tk-tune-B24.8km-P5o200-k2-rel01-key-s7', 'tk2460s-k2', ['tk-tune-B24.8km-P5o200-k2-rel01-key-s7']),
        ('(b) + (a), rank merge', 'tk-tune-B24.8km-P5o200-s7-mergedrrk2k3', 'tk2460s-mrrk2k3',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-s7', 'tk-tune-B24.8km-P5o200-dircd12kq4k-kbL']),
        ('(c) triples, 12 query neighbours, cap 8,192 (bound key)', 'tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL',
         'tk2460s-t12', ['tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL']),
        ('(b) + (c), rank merge', 'tk-tune-B24.8km-P5o200-s7-mergedrrk2t12', 'tk2460s-mrrk2t12',
         ['tk-tune-B24.8km-P5o200-k2-rel01-key-s7', 'tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL']),
    ]),
}


def protocol(icid: str, strip: int = 0) -> dict:
    """{N: (found, near, wrong, control accepted, own control)} from imgcheck/protocol_<id>-g512-s<strip>-ordnfa.md."""
    p = f'{OUT}/imgcheck/protocol_{icid}-g512-s{strip}-ordnfa.md'
    out = {}
    if not os.path.exists(p):
        return out
    for line in open(p):
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 6 and c[1].replace(',', '').isdigit():
            m = re.findall(r'\d+', c[4])
            out[int(c[1].replace(',', ''))] = tuple(int(v) for v in m[:5])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='625', choices=list(ROWS))
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    spec = ROWS[a.map]
    st = int(spec.get('strip', 0))
    qz = np.load(f'{OUT}/pieces_runs/{spec["truth"]}/s{st}/queries.npz')
    lines = ['| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | '
             'N = 300: found / near / wrong / control acc. | Voting candidates per query | Engine time per query |',
             '|---|---|---|---|---|---|']
    for name, lst, icid, runs in spec['rows']:
        path = f'{R}/pc-hyp1000-{lst}-g512-s{st}-ordnfa.npz'
        if os.path.exists(path):
            ft = first_true(path, qz)
            cov = f'{sum(v < 100 for v in ft.values())} / {sum(v < 300 for v in ft.values())} (of {len(ft)})'
        else:
            cov = 'list missing'
        pr = protocol(icid, st)
        ic = [(' / '.join(str(v) for v in pr[n][:4]) if n in pr else '-') for n in (100, 300)]
        vot = ms = None
        dfs = [pd.read_csv(f'{R}/{r}-g8-s{st}.csv') for r in runs if os.path.exists(f'{R}/{r}-g8-s{st}.csv')]
        if len(dfs) == len(runs):
            base = dfs[0][['frame']].copy()
            base['v'], base['t'] = 0.0, 0.0
            for d in dfs:
                d = d.set_index('frame').reindex(base.frame)
                base['v'] += d.candidates_dir.to_numpy()
                base['t'] += d.engine_ms.to_numpy()
            vot, ms = float(base.v.median()), float(base.t.median()) / 1e3
        lines.append(f'| {name} | {cov} | {ic[0]} | {ic[1]} | '
                     f'{"-" if vot is None else f"{vot / 1e6:.1f} M"} | {"-" if ms is None else f"{ms:.1f} s"} |')
    out = '\n'.join(lines)
    print(out)
    if a.md:
        open(a.md, 'w').write(out + '\n')


if __name__ == '__main__':
    main()
