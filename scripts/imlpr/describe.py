"""ImLPR descriptors of the scans listed by ``rows.py plan``, in the ImLPR environment (data/work/envs/imlpr).

  describe.py run --data mulran --seqs DCC01,DCC02 [--variant beam|inv] [--minutes 12] [--part 250] [--workers 4]

Reads OUT/plan/<data>_<seq>.npz (frames, paths of the raw scans), writes OUT/desc/<data>[_<variant>]/<seq>/part_<k>.npz
(frames, G = descriptors float32 (n, 8448), t_img = time from the file content in memory to the network input on one
processor thread, t_net = network time per scan, batch 1, with the wait for the GPU). Resumable: existing parts are kept. Stops starting new parts after
--minutes (one GPU-lock hold) and exits with code 3 when parts remain, 0 when the listed sequences are done. Workers:
processes that build the images (one thread each); the main process runs the network. No ground truth is read.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import riv  # noqa: E402

OUT = riv.MAIN / 'data' / 'work' / 'demos' / 'imlpr'
_SET = {}


def _init(data, variant):
    os.environ['OMP_NUM_THREADS'] = '1'
    _SET.update(data=data, variant=variant)


def _image(path):
    """Network input of one scan and the time from the file content in memory (the file read not counted)."""
    data = _SET['data']
    a = riv.load_raw(data, path)
    s, inten = riv.settings(data, _SET['variant'])
    t0 = time.perf_counter()
    p, refl, ring = riv.parse(data, a, inten)
    x = riv.net_input(riv.riv(p, refl, ring, workers=1, **s))
    return x, time.perf_counter() - t0


def desc_dir(data, variant, seq, root=None):
    return Path(root or OUT / 'desc') / (data + (f'_{variant}' if variant else '')) / seq


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    net = riv.load_model(a.weights)
    for _ in range(3):                                  # warm-up: the first calls of a process are slow
        riv.describe(np.zeros((3, riv.H_NET, riv.W_IMG + 2 * riv.PAD), np.float32), net)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    todo = []
    for seq in a.seqs.split(','):
        z = np.load(OUT / 'plan' / f'{a.data}_{seq}.npz')
        frames, paths = z['frames'], z['paths']
        d = desc_dir(a.data, a.variant, seq, a.out)
        frames, paths = frames[:a.limit or None], paths[:a.limit or None]
        d.mkdir(parents=True, exist_ok=True)
        for k in range(0, len(frames), a.part):
            f = d / f'part_{k // a.part:04d}.npz'
            if not f.exists():
                todo.append((seq, f, frames[k:k + a.part], paths[k:k + a.part]))
    print(f'{len(todo)} parts to do', flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.data, a.variant)) as pool:
        for n, (seq, f, frames, paths) in enumerate(todo):
            if time.perf_counter() - t_start > 60 * a.minutes:
                print(f'time budget used: {len(todo) - n} parts left', flush=True)
                return 3
            G, ti, tn = [], [], []
            for x, t_img in pool.imap(_image, [str(p) for p in paths], chunksize=2):
                t0 = time.perf_counter()
                g = riv.describe(x, net)
                torch.cuda.synchronize()
                tn.append(time.perf_counter() - t0)
                G.append(g[0].float().cpu().numpy())
                ti.append(t_img)
            tmp = f.with_suffix('.tmp.npz')
            np.savez(tmp, frames=np.asarray(frames), G=np.stack(G).astype(np.float32), t_img=np.asarray(ti),
                     t_net=np.asarray(tn))
            tmp.rename(f)
            print(f'{seq} {f.name}: {len(frames)} scans, image {1e3 * np.median(ti):.0f} ms, network '
                  f'{1e3 * np.median(tn):.1f} ms (median), {time.perf_counter() - t_start:.0f} s', flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--seqs', required=True)
    ap.add_argument('--variant', default='', help="development variant (riv.VARIANTS): KITTI '' or 'beam' (rows), NCLT '' or "
                    "'inv' (intensity 255 - i)")
    ap.add_argument('--minutes', type=float, default=12.0)
    ap.add_argument('--part', type=int, default=250)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--weights', default=str(riv.WEIGHTS), help="'' = random weights (pipeline test only)")
    ap.add_argument('--out', default='', help='descriptor root (default OUT/desc; tests elsewhere)')
    ap.add_argument('--limit', type=int, default=0, help='first n frames of each sequence (tests)')
    a = ap.parse_args()
    sys.exit(cmd_run(a))


if __name__ == '__main__':
    main()
