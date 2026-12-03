"""Fair test (docs/spires_tls_bench.md, section 22): one-time conversion of the E57 TLS cloud of Bodleian Library to
the 0.05 m voxel centroids that the bench reads (tls/<site>_005.npz: xyz float32, count uint32). The same chunked
thinning as ``spires_tls.thin_file`` (PCD clouds of the development sites). Runs in a temporary environment:

    env -u PYTHONPATH uv run --no-project --with pye57 --with numpy python scripts/spires/tls_fair_e57.py IN.e57 OUT.npz

(no change of pyproject.toml or of the lock file).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pye57

VOXEL, CHUNK = 0.05, 10_000_000


def main(src: str, dst: str):
    t0 = time.time()
    e = pye57.E57(src)
    if e.scan_count != 1:
        raise SystemExit(f'{e.scan_count} scans (one merged cloud expected)')
    h = e.get_header(0)
    if not (np.allclose(h.rotation, [1, 0, 0, 0]) and np.allclose(h.translation, 0)):
        raise SystemExit(f'scan pose {h.rotation} {h.translation} (identity expected)')
    n = h.point_count
    data, bufs = {}, pye57.libe57.VectorSourceDestBuffer()
    for f in ('cartesianX', 'cartesianY', 'cartesianZ'):
        arr, buf = e.make_buffer(f, CHUNK)
        data[f] = arr
        bufs.append(buf)
    reader = h.points.reader(bufs)
    off_k = 1 << 20
    keys, sums, cnts, done = [], [], [], 0
    while True:
        m = reader.read()
        if m == 0:
            break
        p = np.stack([data['cartesianX'][:m], data['cartesianY'][:m], data['cartesianZ'][:m]], 1).astype(np.float64)
        p = p[np.isfinite(p).all(1)]
        k = np.floor(p / VOXEL).astype(np.int64) + off_k
        lin = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        u, inv = np.unique(lin, return_inverse=True)
        keys.append(u)
        sums.append(np.stack([np.bincount(inv, p[:, i], minlength=len(u)) for i in range(3)], 1))
        cnts.append(np.bincount(inv, minlength=len(u)))
        done += m
        print(f'  {done / 1e6:.0f} / {n / 1e6:.0f} M points, {sum(map(len, keys)) / 1e6:.1f} M partial voxels',
              flush=True)
    reader.close()
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    s3 = np.concatenate(sums)
    c = np.bincount(inv, np.concatenate(cnts), minlength=len(u))
    xyz = np.stack([np.bincount(inv, s3[:, i], minlength=len(u)) for i in range(3)], 1) / c[:, None]
    np.savez(dst, xyz=xyz.astype(np.float32), count=c.astype(np.uint32))
    print(f'{dst}: {len(u) / 1e6:.1f} M voxels of {VOXEL} m from {done / 1e6:.0f} M points ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
