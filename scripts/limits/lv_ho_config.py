"""Configs of the held-out run of the object check (lead's task of 2026-11-25, approved by the user):
configs/limits/lv_ho_gs.toml (Glen Shields, map `outbound`; run with --split test) and configs/limits/lv_ho_fw.toml
(freeway, its own map). Each holds the reference block `ours_gpu_tri_comb` of limits_gs.toml / limits_fw.toml
unchanged and `ours_gpu_tri_comb_lv2o3` = the same block plus `engine.extra.levels` exactly as frozen at 01:30 on
2026-11-25 (VARIANTS['lv2o3'] of lv_make_config.py: mode objcheck, rule compact3, key_tol 0.8; shape 1.2 m and
orientation 15 deg from core/levels.LIDAR_DEFAULTS; ratio = the decision's nfa_ratio 3).

The only other change: on the freeway the GPU allocator cap `gpu.gpu_memory_gb` is 6 instead of 8 for both methods
(the lead's limit of 6 GB for all processes of the agent). The cap is read only by torch's
set_per_process_memory_fraction; it enters no computation (the stored freeway runs peak at 0.55 GB).

After writing, the script reads every file back and checks: the reference block equals its source block (freeway:
except the cap), and the object-check block equals the reference block plus `engine.extra.levels`.

    env -u PYTHONPATH uv run python scripts/limits/lv_ho_config.py
"""
from __future__ import annotations

import copy
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lv_make_config import VARIANTS  # noqa: E402

REF = 'ours_gpu_tri_comb'
OBJ = 'ours_gpu_tri_comb_lv2o3'
SETS = {'gs': ('limits_gs.toml', None), 'fw': ('limits_fw.toml', 6.0)}


def block(lines: list[str], name: str) -> list[str]:
    """The lines of [methods.<name>] and its sub-tables."""
    a = lines.index(f'[methods.{name}]')
    b = a + 1
    while b < len(lines) and not (lines[b].startswith('[') and not lines[b].startswith(f'[methods.{name}.')):
        b += 1
    while lines[b - 1].strip() == '':
        b -= 1
    return lines[a:b]


def main():
    for key, (src_name, cap) in SETS.items():
        src = (ROOT / 'configs' / 'limits' / src_name).read_text().splitlines()
        run = src[src.index('[run]'):src.index(f'[methods.{REF}]')]
        while run[-1].strip() == '':
            run.pop()
        ref = block(src, REF)
        if cap is not None:
            ref = [f'gpu_memory_gb = {cap}' if x.startswith('gpu_memory_gb') else x for x in ref]
        obj = [x.replace(f'methods.{REF}', f'methods.{OBJ}') for x in ref]
        at = obj.index(f'[methods.{OBJ}.landmark_params]')
        lev = [f'[methods.{OBJ}.engine.extra.levels]'] + \
              [f'{k} = "{v}"' if isinstance(v, str) else f'{k} = {v}' for k, v in VARIANTS['lv2o3'].items()]
        obj = obj[:at] + lev + obj[at:]
        head = ['# Held-out run of the object check (docs/sat_levels.md; 2026-11-25). Written by',
                '# scripts/limits/lv_ho_config.py: the reference block of ' + src_name + ' unchanged'
                + ('' if cap is None else f' (GPU allocator cap {cap} GB instead of 8)')
                + ' and the object check as frozen at 01:30.', '']
        out = ROOT / 'configs' / 'limits' / f'lv_ho_{key}.toml'
        out.write_text('\n'.join(head + run + [''] + ref + [''] + obj) + '\n')
        # read back and compare
        s, o = tomllib.loads('\n'.join(src)), tomllib.loads(out.read_text())
        want = copy.deepcopy(s['methods'][REF])
        if cap is not None:
            want['gpu']['gpu_memory_gb'] = cap
        assert o['methods'][REF] == want, f'{out.name}: reference block differs'
        want_obj = copy.deepcopy(want)
        want_obj['engine']['extra']['levels'] = dict(VARIANTS['lv2o3'])
        assert o['methods'][OBJ] == want_obj, f'{out.name}: object-check block differs'
        assert o['run'] == s['run'], f'{out.name}: [run] differs'
        print(f'{out.relative_to(ROOT)}: reference = {src_name} block' + ('' if cap is None else f' (cap {cap})')
              + f'; {OBJ} = reference + levels {VARIANTS["lv2o3"]}')


if __name__ == '__main__':
    main()
