"""The kernel v3_nbsum from the sources of a git revision against the working tree, on every input it can see
(docs/scale_cpu3d.md): the PTX check (cpu_ptx_check.py) finds one kernel of the vote3d module, v3_nbsum, whose integer
instructions differ after the move of its loop body into item_math.cuh (v3_nbkey). The floating-point work of a
neighbour key depends only on the rotation cell of the top bin (the translation fields are integers), so this script
runs both builds on every rotation cell of the cube (4 faces x n^3) with translation fields at the ends and in the
middle of their range (the fields wrap), with and without z, for the cell sizes 10 and 15 deg, and compares the rows,
their lengths and the sums.

    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_nbsum_check.py --rev 62f7405
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
CUDA = 'src/ellipse_recog/gpu/cuda'


def source(rev: str | None) -> str:
    from ellipse_recog.gpu import kernels as K

    def read(name):
        if rev is None:
            return (ROOT / CUDA / name).read_text()
        return subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:{CUDA}/{name}'], capture_output=True, text=True,
                              check=True).stdout
    return (K._table('PERM', K.PERM) + K._table('COMBO', K.COMBO) + read('item_math.cuh') + read('backend.cu')
            + read('vote3d.cu'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rev', default='62f7405')
    a = ap.parse_args()
    import cupy as cp
    from ellipse_recog.cpu.engine import v3_all_rotation_keys
    from ellipse_recog.gpu.vote3d_config import layout_array, parse_options
    mods = {k: cp.RawModule(code=source(r), options=('--std=c++17', '--fmad=true')) for k, r in (('old', a.rev),
                                                                                                    ('new', None))}
    rng = np.random.default_rng(0)
    xm = np.array([[0.0, 0.0, 0.0], [9000.0, 46000.0, 50.0]])          # a freeway-sized box
    total, bad = 0, 0
    for z in (0.0, 3.0):
        for step in (10.0, 15.0):
            opt = parse_options(dict(bins='quat', border='nbsum', vote_z=z, rot_step_deg=step))
            lay = layout_array(xm, {'cell': 3.0, 'yaw_step_deg': 10.0}, opt)[0]
            bx, by, bz = int(lay[5]), int(lay[6]), int(lay[7])
            trs = [(0, 0, 0), ((1 << bx) - 1, (1 << by) - 1, (1 << bz) - 1 if bz else 0), (5, 7, 3)]
            for tr in trs:
                keys = np.sort(v3_all_rotation_keys(lay, tr))
                S = 1024 if bz else 256
                ub = cp.asarray(keys)
                votes = cp.asarray(rng.integers(1, 50, len(keys)).astype(np.int64))
                tidx = cp.arange(len(keys), dtype=cp.int64)
                out = {}
                for k, m in mods.items():
                    nbk = cp.empty((len(keys), S), dtype=cp.int64)
                    nbn = cp.empty(len(keys), dtype=cp.int32)
                    nbv = cp.empty(len(keys), dtype=cp.int64)
                    m.get_function('v3_nbsum')((len(keys),), (256,), (tidx, np.int32(len(keys)), ub, votes,
                                                                       np.int32(len(keys)), cp.asarray(lay), np.int32(S),
                                                                       nbk, nbn, nbv))
                    out[k] = (nbk.get(), nbn.get(), nbv.get())
                same = all(np.array_equal(x, y) for x, y in zip(out['old'], out['new']))
                total += 1
                bad += not same
                print(f'z {z} step {step} tr {tr}: {len(keys)} top bins, rows equal {same}')
    print(f'{total - bad} of {total} cases equal')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
