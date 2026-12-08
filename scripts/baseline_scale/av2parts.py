"""Parts of one Argoverse 2 sequence while its raw sweeps are on disk (docs/baseline_scale.md section 4).

  av2parts.py sc --seq S              Scan Context, the sequence and its mirror image (processor)
  av2parts.py bev --seq S             BEVPlace++ global descriptors (float32), the sequence and its mirror image (GPU);
                                      no local features: they are computed on demand for the first candidates
                                      (fullscale.py run, two passes)
  av2parts.py extract --seq S --k K --n N    our landmarks (U, the NCLT sensor values) of frames K::N into U's
                                      landmark cache (processor)
  av2parts.py check --seq S           every part of the sequence is written (exit code 1 if not)

Part names as the plan (mapsize.part_name): av2_<seq>_<n> and av2_<seq>_m_<n>.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullscale as F  # noqa: E402

MS, Pa = F.MS, F.Pa


def names(seq):
    n = Pa.source('av2').n(seq)
    return f'av2_{seq}_{n}', f'av2_{seq}_m_{n}', n


def cmd_sc(a):
    D = Pa.source('av2')
    tm = MS.table_method('sc')
    for name, mir in zip(names(a.seq)[:2], (False, True)):
        wd = MS.OUT / 'parts' / 'sc' / name
        if not (wd / 'sc.npy').exists():
            t0 = time.perf_counter()
            tm.part(wd, D, a.seq, np.arange(D.n(a.seq)), mir, 'av2')
            print(f'sc {name}: {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_bev(a):
    D = Pa.source('av2')
    tm = MS.TableBEV()
    for name, mir in zip(names(a.seq)[:2], (False, True)):
        wd = MS.OUT / 'parts' / 'bevplace' / name
        if (wd / '.done').exists():
            continue
        wd.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        n = D.n(a.seq)
        G = np.lib.format.open_memmap(wd / 'G.tmp.npy', 'w+', np.float32, (n, 8192))
        pend, row = [], 0
        for i in range(n):
            pend.append(tm.front(MS.scan_of(D, a.seq, i, mir))[0])
            if len(pend) == 8 or i == n - 1:
                g, _ = tm.bp.describe(pend, tm.bp.WEIGHTS)
                G[row:row + len(pend)] = g.float().cpu().numpy()
                row += len(pend)
                pend = []
        G.flush()
        del G
        (wd / 'G.tmp.npy').replace(wd / 'G.npy')
        np.save(wd / 'off.npy', np.zeros(n + 1, np.int64))           # no stored local features (on demand)
        np.save(wd / 'kp.npy', np.zeros((0, 2), np.int16))
        np.save(wd / 'desc.npy', np.zeros((0, 128), np.float16))
        (wd / 'ondemand').write_text('local features computed on demand from the sweep')
        (wd / '.done').write_text('ok')
        print(f'bev {name}: {n} entries, {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_extract(a):
    sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
    import lc as L
    D = Pa.source('av2')
    m = L.unified('ours_u', 'nclt')
    ex = m.m.extract
    t0 = time.perf_counter()
    k = 0
    for i in range(a.k, D.n(a.seq), a.n):
        uid = D.uid(a.seq, i)
        if ex.path(uid).exists():
            continue
        ex(L._frame(uid, D.scan(a.seq, i)))
        k += 1
    print(f'extract {a.seq} {a.k}/{a.n}: {k} frames, {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_check(a):
    sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
    import lc as L
    D = Pa.source('av2')
    n1, n2, n = names(a.seq)
    ok = all((MS.OUT / 'parts' / 'sc' / x / 'sc.npy').exists() for x in (n1, n2))
    ok &= all((MS.OUT / 'parts' / 'bevplace' / x / '.done').exists() for x in (n1, n2))
    ex = L.unified('ours_u', 'nclt').m.extract
    miss = sum(not ex.path(D.uid(a.seq, i)).exists() for i in range(n))
    print(f'check {a.seq}: sc+bev {ok}, landmarks missing {miss} of {n}', flush=True)
    sys.exit(0 if ok and miss == 0 else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sc', 'bev', 'extract', 'check'])
    ap.add_argument('--seq', required=True)
    ap.add_argument('--k', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    a = ap.parse_args()
    {'sc': cmd_sc, 'bev': cmd_bev, 'extract': cmd_extract, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
