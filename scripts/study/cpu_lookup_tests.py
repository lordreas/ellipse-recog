"""Map tuples tested by the in-place lookup per query (docs/scale_cpu.md, step A.1).

The in-place lookup (gpu/cuda/lookup_inplace.cu, cells of 2 x radius, no stored descriptor) visits, for every good
probe, the 2^D cells of the reference grid that its ball can touch (box test with the margin) and tests every map
tuple of each visited cell (it recomputes the descriptor of each from the map objects). This script recomputes the
visited cells of every probe in numpy (the same float32 cell arithmetic and float64 box test as the kernel) and sums
their entries: the number of map tuples the lookup tests. The probes come from the method's own back-end (query
tuples and descriptors on the GPU), the cell tables from its lookup. Pairs found = the lookup's own count.

    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu_lookup_tests.py \
        --split freeway --variants configs/boreas/freeway_gpu.toml:ours_gpu_tri_comb \
        configs/boreas/freeway_gpu.toml:ours_gpu_quad_comb
Output: data/work/demos/scale/cpu/lookup_tests_<split>.csv (one row per query and variant).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

BENCH = {'freeway': 'bench_freeway_FA-FB-FC-FE-FN_200.npz', 'outbound': 'bench_outbound_A-B-B2-C-D-E_1000.npz'}


def tested(h: np.ndarray, good: np.ndarray, g) -> tuple[int, int, int]:
    """(map tuples tested, visited cells, good probes) of the probes h (P, D) float64 in the lookup grid g."""
    D = g.D
    ukeys = g.ukeys.cpu().numpy()
    cstart = g.cstart.cpu().numpy().astype(np.int64)
    lo = g.lo.cpu().numpy().astype(np.float32)
    r, cinv, _, cell, _, reach2, bits, ncells, _ = g.scal
    side = 1 << int(bits)
    qf = h[good.astype(bool)].astype(np.float32)                      # __double2float_rn
    base = np.floor((((qf - np.float32(r)).astype(np.float32) - lo).astype(np.float32) * np.float32(cinv))
                    .astype(np.float32)).astype(np.int64)                # (P, D)
    off = ((np.arange(1 << D)[:, None] >> (D - 1 - np.arange(D))[None]) & 1).astype(np.int64)   # (2^D, D)
    c = base[:, None, :] + off[None]                                   # (P, 2^D, D)
    inside = ((c >= 0) & (c < side)).all(-1)
    cc = np.clip(c, 0, side - 1)
    key = np.zeros(c.shape[:2], np.int64)
    for d in range(D):
        key = (key << int(bits)) | cc[..., d]
    box2 = np.zeros(c.shape[:2], np.float64)
    qd = qf.astype(np.float64)
    for d in range(D):                                                 # sequential sum, as the kernel
        b0 = lo[d].astype(np.float64) + c[..., d].astype(np.float64) * float(cell)
        b1 = b0 + float(cell)
        t = np.maximum(np.maximum(b0 - qd[:, None, d], qd[:, None, d] - b1), 0.0)
        box2 = box2 + t * t
    visit = inside & (box2 <= float(reach2))
    pos = np.searchsorted(ukeys, key[visit])
    found = (pos < int(ncells))
    found[found] = ukeys[pos[found]] == key[visit][found]
    n = cstart[pos[found] + 1] - cstart[pos[found]]
    return int(n.sum()), int(found.sum()), int(len(qf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=sorted(BENCH))
    ap.add_argument('--variants', nargs='+', required=True)
    a = ap.parse_args()
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    z = np.load(work_root() / 'demos' / 'scale' / 'kernels' / BENCH[a.split], allow_pickle=False)
    xs = np.split(z['x'], np.cumsum(z['n'])[:-1])
    rows = []
    for spec in a.variants:
        cfg_path, _, name = spec.partition(':')
        run = RunConfig.load(ROOT / cfg_path)
        params = dict(run.methods[name])
        m = make_method(params.pop('method'), params)
        m.name = name
        m.load_map(map_workdir(m, run.map_split, work_root()))
        be = m.backend
        for k, x in enumerate(xs):
            if m.triple:
                if len(x) < max(int(be.opt['min_landmarks']), 4):
                    rows.append(dict(uid=z['uid'][k], set=z['set'][k], variant=name, tested=0, cells=0, probes=0,
                                     pairs=0))
                    continue
                xt = be.upload(np.asarray(x, np.float64))
                pool, ntup = be.pool(xt)
                h, good = be.descriptors(xt, pool, ntup)
                grid = be.grid
            else:
                xt = be.upload(np.asarray(x, np.float64))
                pool, ntup = be.pool(xt)
                h, good = be.descriptors(xt, pool, ntup)
                grid = be.lookup
            _, n_all = grid.candidates(h, good, 1)                       # number of all pairs within the radius
            t, cells, probes = tested(h.cpu().numpy(), good.cpu().numpy(), grid)
            rows.append(dict(uid=z['uid'][k], set=z['set'][k], variant=name, tested=t, cells=cells, probes=probes,
                             pairs=int(n_all)))
        del m, be
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    out = work_root() / 'demos' / 'scale' / 'cpu' / f'lookup_tests_{a.split}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    for name, d in df.groupby('variant', sort=False):
        q = d['tested']
        print(f"{name}: queries {len(d)}; tested median {q.median():,.0f}, p95 {q.quantile(0.95):,.0f}, "
              f"max {q.max():,.0f}; pairs median {d['pairs'].median():,.0f}, max {d['pairs'].max():,.0f}; "
              f"hit share median {(d['pairs'] / d['tested'].clip(lower=1)).median():.4f}; "
              f"visited cells median {d['cells'].median():,.0f}; good probes median {d['probes'].median():,.0f}")
    print(f'written {out}')


if __name__ == '__main__':
    main()
