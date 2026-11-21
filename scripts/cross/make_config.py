"""Write configs/cross/cross.toml: the two reference methods copied unchanged from their source configs.

    env -u PYTHONPATH uv run python scripts/cross/make_config.py
"""
from __future__ import annotations

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCES = {'v3_quat_nb_q': ('configs/boreas/vote3d_gs.toml', 'v3_quat_nb_q'),
           'ours_gpu_tri_comb': ('configs/boreas/kernels_gs.toml', 'ours_gpu_tri_comb'),
           'v3_quat_nb_q8': ('configs/boreas/cpu3d_gs.toml', 'v3_quat_nb_q8')}      # the quad reference from 2026-11-20
OUT = REPO / 'configs' / 'cross' / 'cross.toml'


def source(name: str) -> dict:
    path, m = SOURCES[name]
    return tomllib.loads((REPO / path).read_text())['methods'][m]


def _value(v) -> str:
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, list):
        return '[' + ', '.join(_value(x) for x in v) + ']'
    return repr(v)


def _emit(prefix: str, d: dict, out: list[str]) -> None:
    out.append(f'[{prefix}]')
    out += [f'{k} = {_value(v)}' for k, v in d.items() if not isinstance(v, dict)]
    for k, v in d.items():
        if isinstance(v, dict):
            _emit(f'{prefix}.{k}', v, out)


def main():
    lines = ['# Reference methods of the cross-dataset runs (docs/cross_dataset.md), copied unchanged from',
             '# configs/boreas/vote3d_gs.toml (v3_quat_nb_q), configs/boreas/kernels_gs.toml (ours_gpu_tri_comb) and',
             '# configs/boreas/cpu3d_gs.toml (v3_quat_nb_q8, the 8-byte quads, the quad reference from 2026-11-20)',
             '# by scripts/cross/make_config.py. scripts/cross/cross.py checks at load that every value equals the',
             '# source; only gpu.gpu_memory_gb (the allocator limit of the process, not a value of the method) is set per',
             '# run (--gpu-gb).', '']
    for name in SOURCES:
        _emit(f'methods.{name}', source(name), lines)
        lines.append('')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines))
    cfg = tomllib.loads(OUT.read_text())['methods']
    for name in SOURCES:
        assert cfg[name] == source(name), name
    print(OUT.read_text())


if __name__ == '__main__':
    main()
