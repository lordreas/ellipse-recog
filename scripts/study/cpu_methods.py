"""Write the CPU methods into the kernel configs (docs/scale_cpu.md): ``ours_cpu_<x>`` = the section of
``ours_gpu_<x>`` with ``method = "ours_cpu"`` and a ``cpu`` table (cpu.engine.CPU_DEFAULTS), so both run the same
method values. Variants for the CPU study: the stored float32 descriptor (``_store``), the lookup that counts, then
writes (``_cw``), the lookup loop in ISPC (``_ispc``). Idempotent: sections that exist are replaced.

    env -u PYTHONPATH uv run python scripts/study/cpu_methods.py
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ['configs/boreas/freeway_gpu.toml', 'configs/boreas/kernels_gs.toml']
VARIANTS = {   # cpu method: (gpu method, cpu options)
    'ours_cpu_tri_comb': ('ours_gpu_tri_comb', {}),
    'ours_cpu_quad_comb': ('ours_gpu_quad_comb', {}),
    'ours_cpu_tri_comb_store': ('ours_gpu_tri_comb', {'store': True}),
    'ours_cpu_quad_comb_store': ('ours_gpu_quad_comb', {'store': True}),
    'ours_cpu_tri_comb_cw': ('ours_gpu_tri_comb', {'lookup_mode': 'countwrite'}),
    'ours_cpu_quad_comb_cw': ('ours_gpu_quad_comb', {'lookup_mode': 'countwrite'}),
    'ours_cpu_tri_comb_ispc': ('ours_gpu_tri_comb', {'simd': 'ispc'}),
    'ours_cpu_quad_comb_ispc': ('ours_gpu_quad_comb', {'simd': 'ispc'}),
}
HEADER = ('# ---- CPU engine of the combined variants (docs/scale_cpu.md; written by scripts/study/cpu_methods.py): the '
          'values of\n# the GPU section, method ours_cpu, options in [cpu]\n')


def value(v) -> str:
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, list):
        return '[' + ', '.join(value(x) for x in v) + ']'
    return repr(v)


def section(name: str, d: dict, prefix: str = '') -> str:
    path = f'{prefix}.{name}' if prefix else name
    out = [f'[{path}]']
    subs = []
    for k, v in d.items():
        if isinstance(v, dict):
            subs.append((k, v))
        else:
            out.append(f'{k} = {value(v)}')
    text = '\n'.join(out) + '\n'
    for k, v in subs:
        text += section(k, v, path)
    return text


def main():
    for cfg in CONFIGS:
        p = ROOT / cfg
        text = p.read_text()
        data = tomllib.loads(text)['methods']
        # drop earlier CPU sections (from the header to the end of the last ours_cpu table)
        k = text.find(HEADER)
        if k >= 0:
            text = text[:k].rstrip('\n') + '\n'
        blocks = []
        for name, (src, opt) in VARIANTS.items():
            d = dict(data[src])
            d['method'] = 'ours_cpu'
            d['cpu'] = dict(opt)
            if not opt:
                d['cpu'] = {'threads': 8}
            blocks.append(section(f'methods.{name}', d))
        text += '\n' + HEADER + '\n'.join(blocks)
        p.write_text(text)
        new = tomllib.loads(p.read_text())['methods']
        for name, (src, _) in VARIANTS.items():
            a = {k: v for k, v in new[name].items() if k not in ('method', 'cpu')}
            b = {k: v for k, v in new[src].items() if k != 'method'}
            assert a == b, (cfg, name)
        print(f'{cfg}: {", ".join(VARIANTS)}')


if __name__ == '__main__':
    sys.exit(main())
