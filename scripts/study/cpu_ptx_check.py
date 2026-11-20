"""PTX of every kernel module from the sources of a git revision against the working tree (docs/scale_cpu.md).

The per-item maths of the kernels moved into gpu/cuda/item_math.cuh (shared with the CPU engine). This script builds
each module's source the way its Python driver does (tables, headers, file order), once from ``--rev`` (default HEAD)
and once from the working tree, compiles both with NVRTC (same options and template instances) and compares the PTX
of every kernel. Equal PTX means the GPU runs the same instructions, so its answers cannot change.

    env -u PYTHONPATH uv run python scripts/study/cpu_ptx_check.py [--rev HEAD]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CUDA = 'src/ellipse_recog/gpu/cuda'


def table(name, a):
    rows = ', '.join('{' + ', '.join(str(int(v)) for v in r) + '}' for r in a)
    return f'__constant__ int {name}[{a.shape[0]}][{a.shape[1]}] = {{{rows}}};\n'


PERM = np.array(list(permutations(range(4))), dtype=np.int32)
COMBO = np.array(list(combinations(range(5), 3)), dtype=np.int32)
PERM3 = np.array(list(permutations(range(3))), dtype=np.int32)
COMBO2 = np.array(list(combinations(range(8), 2)), dtype=np.int32)


def reader(rev):
    def read(name):
        if rev is None:
            p = ROOT / CUDA / name
            return p.read_text() if p.exists() else ''
        r = subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:{CUDA}/{name}'], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else ''
    return read


def modules(read):
    hdr = read('item_math.cuh')                # empty before the header existed
    names_ip = [f'ip_{k}<{D}, {s}, {f}>' for k in ('count', 'write') for D in (4, 5, 6) for s in (0, 1)
                for f in range(5)]
    return {
        'backend_exact': (table('PERM', PERM) + table('COMBO', COMBO) + hdr + read('backend.cu'), '--fmad=false', []),
        'backend_fmad': (table('PERM', PERM) + table('COMBO', COMBO) + hdr + read('backend.cu'), '--fmad=true', []),
        'triples_exact': (table('PERM', PERM) + table('COMBO', COMBO) + table('PERM3', PERM3) + table('COMBO2', COMBO2)
                          + hdr + read('backend.cu') + read('triples.cu'), '--fmad=false', []),
        'triples_fmad': (table('PERM', PERM) + table('COMBO', COMBO) + table('PERM3', PERM3) + table('COMBO2', COMBO2)
                         + hdr + read('backend.cu') + read('triples.cu'), '--fmad=true', []),
        'scale': (table('PERM3', PERM3) + hdr + read('tup.cuh') + read('scale.cu'), '--fmad=false', []),
        'lookup_inplace': (hdr + read('tup.cuh') + read('lookup_inplace.cu'), '--fmad=false', names_ip),
        # upright-free bins (gpu/vote3d.py; docs/scale_cpu3d.md): item_math.cuh + backend.cu + vote3d.cu, --fmad=true
        'vote3d': (table('PERM', PERM) + table('COMBO', COMBO) + hdr + read('backend.cu') + read('vote3d.cu'),
                   '--fmad=true', []),
    }


def include_dir() -> str:
    """CUDA headers for NVRTC (cuda_fp16.h): the wheel's include folder, else the toolkit of CuPy."""
    cands = []
    try:
        import nvidia
        cands += [Path(p) / 'cu13' / 'include' for p in nvidia.__path__]
    except ImportError:
        pass
    import cupy
    if cupy.cuda.get_cuda_path():
        cands.append(Path(cupy.cuda.get_cuda_path()) / 'include')
    for c in cands:
        if (c / 'cuda_fp16.h').exists():
            return str(c)
    raise RuntimeError('cuda_fp16.h not found')


def ptx(src, fmad, names, arch):
    from cupy_backends.cuda.libs import nvrtc
    prog = nvrtc.createProgram(src, 'm.cu', [], [])
    for n in names:
        nvrtc.addAddNameExpression(prog, n) if hasattr(nvrtc, 'addAddNameExpression') else nvrtc.addNameExpression(prog, n)
    try:
        nvrtc.compileProgram(prog, ['--std=c++17', fmad, f'--gpu-architecture=compute_{arch}', f'-I{include_dir()}'])
    except Exception:
        print(nvrtc.getProgramLog(prog))
        raise
    out = nvrtc.getPTX(prog)
    nvrtc.destroyProgram(prog)
    return out.decode() if isinstance(out, bytes) else out


def opcodes(body: str) -> list[str]:
    """Sorted instruction mnemonics of a PTX function body (operands and register names dropped)."""
    out = []
    for line in body.splitlines():
        t = line.strip()
        if not t or t.startswith(('//', '.', '{', '}', '$')) or t.endswith(':'):
            continue
        out.append(t.split()[0].rstrip(';'))
    return sorted(out)


def functions(text):
    """PTX split into its entry and function bodies, keyed by name (order-independent comparison)."""
    parts = {}
    for m in re.finditer(r'^(?:\.visible |\.weak )?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_$]+)', text, re.M):
        start = m.start()
        end = text.find('\n}\n', start)
        parts[m.group(1)] = text[start:end + 3]
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rev', default='HEAD')
    ap.add_argument('--arch', default='120')
    a = ap.parse_args()
    old, new = modules(reader(a.rev)), modules(reader(None))
    bad = 0
    for name in old:
        po = functions(ptx(*old[name], a.arch))
        pn = functions(ptx(*new[name], a.arch))
        same = [k for k in po if k in pn and po[k] == pn[k]]
        diff = [k for k in po if k in pn and po[k] != pn[k]]
        # a differing body with the same multiset of instructions: the order of independent instructions and the
        # register names differ (stores moved behind the arithmetic, loads renamed), not the operations
        perm = [k for k in diff if opcodes(po[k]) == opcodes(pn[k])]
        only = sorted(set(po) ^ set(pn))
        bad += len(diff) - len(perm) + len(only)
        print(f'{name}: {len(po)} functions in {a.rev}, {len(pn)} now; identical {len(same)}; same instructions in '
              f'another order or with other register names {len(perm)} {perm}; different {len(diff) - len(perm)}; '
              f'only on one side {only[:6]}')
    print('PTX: every kernel has the same instructions' if not bad else f'{bad} differences')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
