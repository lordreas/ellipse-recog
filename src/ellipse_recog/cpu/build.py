"""Build of the CPU engine: one shared library from ``cpp/engine.cpp`` (docs/scale_cpu.md).

g++ (or clang++ with ``CXX``), ``-O3 -fopenmp -ffp-contract=off``: no fused multiply-add the source does not write, so
every expression is rounded as the CUDA kernels compiled with ``--fmad=false`` round it. The per-item maths is
``gpu/cuda/item_math.cuh`` (the file the kernels compile). The library is rebuilt when a source or a flag changes
(the name carries a hash of both); outputs go to ``_build/`` next to this file (not in git).

Variants: ``arch`` = ``native`` (this machine; AVX-512 on the Ryzen 9800X3D), ``avx2`` (x86-64-v3: AVX2 and FMA, the
typical lab processor) or ``avx512`` (x86-64-v4); ``simd`` = ``none`` (plain C++, step A) or ``ispc`` (the lookup loop
in ISPC, step B; needs the ``ispc`` compiler, see ``ispc_path``).

    env -u PYTHONPATH uv run python -m ellipse_recog.cpu.build [--arch avx2] [--simd ispc]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPP = HERE / 'cpp'
HEADER_DIR = HERE.parent / 'gpu' / 'cuda'
OUT = HERE / '_build'
ARCH = {'native': ['-march=native'], 'avx2': ['-march=x86-64-v3'], 'avx512': ['-march=x86-64-v4']}
ISPC_TARGET = {'native': 'avx512skx-x16', 'avx2': 'avx2-i32x8', 'avx512': 'avx512skx-x16'}
FLAGS = ['-O3', '-fopenmp', '-ffp-contract=off', '-fno-math-errno', '-std=c++17', '-fPIC', '-shared',
         '-Wall', '-Wno-unknown-pragmas']


def ispc_path() -> str | None:
    """The ISPC compiler: $ISPC, else ``ispc`` on the PATH, else the release binary in ``external/ispc/bin``."""
    if os.environ.get('ISPC'):
        return os.environ['ISPC']
    found = shutil.which('ispc')
    if found:
        return found
    local = HERE.parents[2] / 'external' / 'ispc' / 'bin' / 'ispc'
    return str(local) if local.exists() else None


def _sources(simd: str) -> list[Path]:
    src = [CPP / 'engine.cpp', HEADER_DIR / 'item_math.cuh']
    if simd == 'ispc':
        src.append(CPP / 'lookup.ispc')
    return src


def library(arch: str = 'native', simd: str = 'none', force: bool = False, log=print) -> Path:
    """Path of the shared library of this variant, built if missing or outdated."""
    if arch not in ARCH or simd not in ('none', 'ispc'):
        raise ValueError(f'arch {arch!r} (known: {sorted(ARCH)}), simd {simd!r} (none, ispc)')
    cxx = os.environ.get('CXX', 'g++')
    flags = FLAGS + ARCH[arch] + [f'-I{HEADER_DIR}']
    h = hashlib.sha1()
    for p in _sources(simd):
        h.update(p.read_bytes())
    h.update(' '.join([cxx] + flags + [ISPC_TARGET[arch] if simd == 'ispc' else '']).encode())
    OUT.mkdir(parents=True, exist_ok=True)
    lib = OUT / f'engine_{arch}_{simd}_{h.hexdigest()[:10]}.so'
    if lib.exists() and not force:
        return lib
    cmd = [cxx] + flags
    objs = []
    if simd == 'ispc':
        ispc = ispc_path()
        if not ispc:
            raise RuntimeError('ISPC not found: set $ISPC or put the release binary in external/ispc/bin/ispc')
        obj = OUT / f'lookup_{arch}_{h.hexdigest()[:10]}.o'
        hdr = OUT / 'lookup_ispc.h'
        icmd = [ispc, str(CPP / 'lookup.ispc'), '-O3', '--pic', f'--target={ISPC_TARGET[arch]}', '--opt=disable-fma', '--wno-perf',
                '-o', str(obj), '-h', str(hdr)]
        log(' '.join(icmd))
        subprocess.run(icmd, check=True)
        cmd += ['-DUSE_ISPC', f'-I{OUT}']
        objs.append(str(obj))
    cmd += [str(CPP / 'engine.cpp')] + objs + ['-o', str(lib)]
    log(' '.join(cmd))
    subprocess.run(cmd, check=True)
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='native', choices=sorted(ARCH))
    ap.add_argument('--simd', default='none', choices=['none', 'ispc'])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    print(library(a.arch, a.simd, a.force))


if __name__ == '__main__':
    main()
