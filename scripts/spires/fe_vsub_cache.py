"""Front-end study on Oxford Spires (docs/spires_frontend.md): cache of the virtual 1 s submaps of the TLS map
viewpoints (5 m grid, the stored viewpoints and the stored renderer of docs/spires_tls_bench.md 11.1), so that
processor-only detector work on the map side needs no GPU. One float32 file per viewpoint, points relative to the
viewpoint (site axes, z up). Development sites only.

  fe_vsub_cache.py            render and store /media/leonard/T9/ellipse-recog/spires_frontend/shared/vsub5/<site>/
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
import tls_bench as B  # noqa: E402

SHARED = Path('/media/leonard/T9/ellipse-recog/spires_frontend/shared')


def eyes(site: str) -> np.ndarray:
    return np.load(B.OUT / 'vscan' / f'{site}_grid5.npy')


def vsub(site: str, i: int) -> np.ndarray:
    """Virtual 1 s submap of viewpoint i (float64, relative to the viewpoint)."""
    return np.load(SHARED / 'vsub5' / site / f'{i:05d}.npy').astype(np.float64)


def main():
    import torch
    from ellipse_recog.spires_tls import virtual_submap
    for site in (B.CC, B.KC, B.OQ):
        out = SHARED / 'vsub5' / site
        out.mkdir(parents=True, exist_ok=True)
        E = eyes(site)
        P = torch.as_tensor(B.tls_cloud(site, B.TLS_VOXEL).astype(np.float32), device='cuda')
        t0 = time.time()
        n = []
        for i, e in enumerate(E):
            f = out / f'{i:05d}.npy'
            if f.exists():
                continue
            q = virtual_submap(P, e, max_range=B.VS_RANGE).astype(np.float32)
            np.save(f, q)
            n.append(len(q))
        print(f'{site}: {len(E)} viewpoints, median {np.median(n) if n else 0:.0f} points, {time.time() - t0:.0f} s',
              flush=True)
        del P
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
