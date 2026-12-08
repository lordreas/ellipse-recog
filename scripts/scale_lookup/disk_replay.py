"""Table on disk or in host memory instead of GPU memory (docs/scale_lookup.md section 12, task 4; a timing replay only).

The sub-cell ranges that real queries read (n0526 at 100 km, quota table of 256 per sub-cell) are computed from the
probes of the engine (the cell and sub-cell rule of the in-place kernel, float32 / float64 as there). Each entry is
taken as a 32-byte record (12 bytes of map triple + 20 bytes of descriptor, one contiguous range per sub-cell). Then:
(a) O_DIRECT reads of these ranges from a file on the NVMe disk (no page cache), with a pool of parallel readers;
(b) the table in pinned host memory, the ranges gathered and copied to the GPU per query.
Output: data/work/demos/scale_lookup/disk_replay.json."""
import json
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as B  # noqa: E402

REC = 32
BLOCK = 4096


def touched(h, good, z, r):
    """Sub-cell indices (pos * 32 + s) within the radius of the good probes h (P, 5) float64."""
    D = 5
    lo = z['lo'].astype(np.float32)
    bits, ukeys = int(z['bits']), z['ukeys']
    rf = np.float32(r)
    cinv = np.float32(1.0) / np.float32(2 * r)
    reach2 = (r + 1e-3) ** 2
    side = 1 << bits
    qf = h[good.astype(bool)].astype(np.float32)
    out = []
    for o in range(1 << D):
        key = np.zeros(len(qf), np.int64)
        inn = np.ones(len(qf), bool)
        box2 = np.zeros(len(qf))
        cidx = np.zeros((len(qf), D), np.int64)
        for d in range(D):
            base = np.floor(((qf[:, d] - rf) - lo[d]) * cinv).astype(np.int64)
            c = base + ((o >> (D - 1 - d)) & 1)
            cidx[:, d] = c
            inn &= (c >= 0) & (c < side)
            key = (key << bits) | np.clip(c, 0, side - 1)
            b0 = lo[d].astype(np.float64) + c * (2.0 * r)
            t = np.maximum(np.maximum(b0 - qf[:, d], qf[:, d] - (b0 + 2 * r)), 0.0)
            box2 += t * t
        m = inn & (box2 <= reach2)
        pos = np.searchsorted(ukeys, key)
        m &= (pos < len(ukeys))
        m[m] &= ukeys[pos[m]] == key[m]
        for s in range(1 << D):
            b2 = np.zeros(m.sum())
            for d in range(D):
                sd = (s >> (D - 1 - d)) & 1
                b0 = lo[d].astype(np.float64) + (2 * cidx[m, d] + sd) * r
                q = qf[m, d].astype(np.float64)
                t = np.maximum(np.maximum(b0 - q, q - (b0 + r)), 0.0)
                b2 += t * t
            out.append(pos[m][b2 <= reach2] * 32 + s)
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def main():
    import torch
    qs, step, limit = 'n0526', '100', 200
    frames, lms = B.load_queries(qs, limit)
    m = B.method(qs)
    m.m.params['gpu']['lookup'] = 'inplace:fmt=f32,sub=1,quota=256'
    wd = B.link_dir(B.step_dir(qs, step), m.m.ecfg, m.m._map_select())
    m.load(wd)
    be = m.m.backend
    from ellipse_recog.gpu.layout_cache import layout_path
    from ellipse_recog.methods.ours_engine import engine_cache_path
    lay = layout_path(engine_cache_path(wd, m.m.ecfg, m.m._map_select()), m.m.ecfg.hash_radius, 'subq256e')
    z = np.load(lay)
    substart = z['substart'].astype(np.int64)
    K = int(z['M'])
    ranges = []
    for lm in lms:
        x = be.upload(lm.xyz.astype(np.float64))
        pool, ntup = be.pool(x)
        h, good = be.descriptors(x, pool, ntup)
        k = touched(h.cpu().numpy(), good.cpu().numpy(), z, float(m.m.ecfg.hash_radius))
        a, b = substart[k], substart[k + 1]
        nz = b > a
        ranges.append(np.stack([a[nz], b[nz]], 1))
    nsub = [len(r) for r in ranges]
    nbytes = [int(((r[:, 1] - r[:, 0]) * REC).sum()) for r in ranges]
    print(f'sub-cell ranges per query: median {np.median(nsub):.0f}, bytes {np.median(nbytes) / 1e6:.2f} MB', flush=True)
    # (a) O_DIRECT reads from a file of K records of 32 bytes (contents do not matter for the timing)
    f = B.OUT / 'disk_replay.bin'
    size = (K * REC + BLOCK - 1) // BLOCK * BLOCK
    if not f.exists() or f.stat().st_size != size:
        with open(f, 'wb') as w:
            chunk = np.random.default_rng(0).integers(0, 255, 1 << 26, dtype=np.uint8).tobytes()
            left = size
            while left > 0:
                w.write(chunk[:min(left, len(chunk))])
                left -= len(chunk)
    fd = os.open(f, os.O_RDONLY | os.O_DIRECT)
    res = {}
    for threads in (1, 8, 32):
        pool = ThreadPoolExecutor(threads)
        bufs = [mmap.mmap(-1, 1 << 22) for _ in range(threads * 4)]

        def read(args):
            i, a, b = args
            off = (a * REC) // BLOCK * BLOCK
            end = (b * REC + BLOCK - 1) // BLOCK * BLOCK
            buf = bufs[i % len(bufs)]
            n = 0
            while off < end:
                ln = min(end - off, len(buf))
                n += os.preadv(fd, [memoryview(buf)[:ln]], off)
                off += ln
            return n
        ts = []
        for r in ranges[:100]:
            t0 = time.perf_counter()
            list(pool.map(read, [(i, int(a), int(b)) for i, (a, b) in enumerate(r)]))
            ts.append(time.perf_counter() - t0)
        res[f'disk_odirect_{threads}_threads_ms'] = 1e3 * float(np.median(ts))
        pool.shutdown()
        print(threads, 'threads', res[f'disk_odirect_{threads}_threads_ms'], flush=True)
    os.close(fd)
    # (b) table in pinned host memory: gather the ranges into a pinned buffer, one copy to the GPU
    host = torch.empty(K * REC // 4, dtype=torch.int32).pin_memory()
    hv = host.numpy().view(np.uint8).reshape(K, REC)
    stage = torch.empty(int(max(nbytes)) // 4 + 8, dtype=torch.int32).pin_memory()
    sv = stage.numpy().view(np.uint8)
    dev = torch.empty_like(stage, device='cuda')
    ts = []
    for r in ranges[:100]:
        t0 = time.perf_counter()
        idx = np.concatenate([np.arange(a, b) for a, b in r]) if len(r) else np.zeros(0, np.int64)
        n = len(idx) * REC
        sv[:n] = hv[idx].reshape(-1)
        dev[:n // 4].copy_(stage[:n // 4], non_blocking=True)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    res['host_gather_copy_ms'] = 1e3 * float(np.median(ts))
    res.update(queries=len(ranges), subcells_median=float(np.median(nsub)), mbytes_median=float(np.median(nbytes) / 1e6),
               table_gb=K * REC / 1e9)
    print(json.dumps(res), flush=True)
    (B.OUT / 'disk_replay.json').write_text(json.dumps(res, indent=1))
    f.unlink()


if __name__ == '__main__':
    main()
