"""Name the map of every D2 debug file (field ``map``, file name of the map npz in data/work/demos/forest).
Across sessions one map per run exists. Inside sessions the map of a query is that of its block; maps that the
eval did not save are rebuilt with the same rule (``d2_digiforests.build_map``, scans outside blocks k-1..k+1)."""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d2_digiforests import CFG, OUT, Sess, build_map, session_name, sessions  # noqa: E402

F = OUT.parent
cfg = tomllib.loads(CFG.read_text())
for run, plot, cross in (('d2g_d2x_trunks', 'd2', '2023-03_exp20-d2'), ('d2g_d2_trunks', 'd2', ''),
                         ('d2g_m1_trunks', 'm1', '')):
    d = pd.read_csv(F / 'results' / f'{run}.csv')
    blocks = dict(zip(d['query'], d['block']))
    built = {}
    for p in sorted((F / 'debug' / run).glob('*.npz')):
        q = p.stem.replace('__', '/', 1)
        sess, b = q.split('/')[0], int(blocks[q])
        name = f'map_{run}_{cross}.npz' if cross else f'map_{run}_{sess}_b{b}.npz'
        if not (F / name).exists():
            key = (sess, b)
            if key not in built:
                s = next(s for s in sessions(plot) if session_name(s) == sess)
                S = Sess(OUT / f'{plot}_{sess}_trunks.npz', 'objects', OUT / f'{plot}_{sess}_level2.npz')
                n = len(S.sets)
                B = cfg['map']['blocks']
                blk = np.minimum((np.arange(n) * B) // n, B - 1)
                lm = build_map(S, np.flatnonzero(np.abs(blk - b) > 1), cfg['map']['merge_radius'], cfg['map']['min_obs'])
                np.savez_compressed(F / name, x=lm.x, kind=lm.kind,
                                    dataset=f'DigiForests {plot} {sess} (map of the scans outside blocks {b - 1}..{b + 1})')
                built[key] = name
        z = dict(np.load(p))
        z['map'] = np.array(name)
        np.savez_compressed(p, **z)
    print(run, 'debug files', len(list((F / 'debug' / run).glob('*.npz'))), 'maps built', len(built))
