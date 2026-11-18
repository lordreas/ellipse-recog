"""Check of the quad descriptor recomputed by the lookup kernel (docs/scale_quads.md, item 2): for every map quad of
an engine cache, the descriptor from its four map objects (``ip_quad_desc64``, the arithmetic of ``quad_desc`` in
``gpu/cuda/lookup_inplace.cu``) against the stored descriptor (float64 bits, and the float32 value the lookup tests).
Also checks that the map quad rows are in canonical order (``Descriptor.canonical`` of the row gives the identity
order) on a sample, and that the row order is lexicographic in the sorted object indices.

    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python \
        scripts/study/quad_desc_check.py freeway-ours-681279b46ff1-9d41c910 ours-681279b46ff1-9d41c910
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def check(name: str) -> None:
    import torch
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.gpu.lookup_inplace import _launch, _module, lexicographic
    from ellipse_recog.gpu.kernels import _blocks
    from ellipse_recog.tuplehash.descriptors import Descriptor
    z = np.load(work_root() / 'demos' / 'boreas' / 'engine' / f'{name}.npz', allow_pickle=False)
    x, t, h = z['x'], z['tuples'], z['hashes']
    print(f'{name}: {len(t):,} quads, {len(x):,} objects; lexicographic row order: {lexicographic(t)}')
    m, _ = _module(6, 0, 4)
    fn = m.get_function('ip_quad_desc64')
    xm = torch.as_tensor(x, dtype=torch.float64, device='cuda').contiguous()
    worst, diff64, diff32 = 0.0, 0, 0
    step = 1 << 22
    for a in range(0, len(t), step):
        tt = torch.as_tensor(t[a:a + step].astype(np.int32), device='cuda').contiguous()
        out = torch.empty((len(tt), 6), dtype=torch.float64, device='cuda')
        _launch(fn, _blocks(len(tt), 256), 256, xm, tt, np.int64(len(tt)), out)
        d = out.cpu().numpy()
        ref = h[a:a + step]
        diff64 += int((d.view(np.int64) != ref.view(np.int64)).any(1).sum())
        diff32 += int((d.astype(np.float32) != ref.astype(np.float32)).any(1).sum())
        worst = max(worst, float(np.abs(d - ref).max()))
    print(f'  rows whose float64 descriptor differs in any bit: {diff64:,}; whose float32 value differs: {diff32:,}; '
          f'largest difference {worst:.3g} m')
    rng = np.random.default_rng(0)
    s = rng.choice(len(t), min(200_000, len(t)), replace=False)
    hh, order, valid = Descriptor('frame', 3, 4).canonical(x[t[s]])
    ident = np.all(order == np.arange(4), axis=1)
    print(f'  canonical order of the stored rows (sample {len(s):,}): identity {int(ident.sum()):,}, valid '
          f'{int(valid.sum()):,}; descriptor of the canonical form equal to the stored one (float64 bits): '
          f'{int(np.all(hh.view(np.int64) == h[s].view(np.int64), axis=1).sum()):,}')


if __name__ == '__main__':
    for n in sys.argv[1:]:
        check(n)
