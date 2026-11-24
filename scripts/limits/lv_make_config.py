"""Write configs/limits/lv_gs.toml (brief "levels"): ours_gpu_tri_comb of limits_gs.toml unchanged plus
engine.extra.levels, one method per variant below (core/levels.py; values set by analogy to the level-1 rule).

    env -u PYTHONPATH uv run python scripts/limits/lv_make_config.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    'lv2a': dict(mode='alone', rule='compact2', take=8),
    'lv2f': dict(mode='fallback', rule='compact2', take=8),
    'lv2a3': dict(mode='alone', rule='compact3', take=8),
    'lv2f3': dict(mode='fallback', rule='compact3', take=8),
    'lv2a3c4': dict(mode='alone', rule='compact3', take=8, cap=4096),
    'lv2f3c4': dict(mode='fallback', rule='compact3', take=8, cap=4096),
    'lv2a3c4f': dict(mode='alone', rule='compact3', take=8, cap=4096, lookup='inplace:fmt=f32'),
    'lv2f3c4f': dict(mode='fallback', rule='compact3', take=8, cap=4096, lookup='inplace:fmt=f32'),
    'lv2a3asc': dict(mode='alone', rule='compact3', take=8, order='span_asc'),
    'lv2a3rnd': dict(mode='alone', rule='compact3', take=8, order='random'),
    'lv2a3c4d3': dict(mode='alone', rule='compact3', take=8, cap=4096, min_dist=3.0),
    'lv2a3c4k': dict(mode='alone', rule='compact3', take=8, cap=4096, key_tol=0.5),
    'lv2f3c4k': dict(mode='fallback', rule='compact3', take=8, cap=4096, key_tol=0.5),
    'lv2ap3': dict(mode='alone', rule='compact3', form='pairs', take=16, min_dist=3.0),
    'lv2fp3': dict(mode='fallback', rule='compact3', form='pairs', take=16, min_dist=3.0),
    'lv2ap3k': dict(mode='alone', rule='compact3', form='pairs', take=16, min_dist=3.0, key_tol=0.5),
    'lv2fp3k': dict(mode='fallback', rule='compact3', form='pairs', take=16, min_dist=3.0, key_tol=0.5),
    # from 01:00 on 2026-11-25: the final fit made upright first (refit 'yaw'); merged = one decision over the groups
    # of level 2 and level 1; objcheck = level 1, its ratio test may pass on the counts of objects (no level-2 lookup)
    'lv2f3c4ky': dict(mode='fallback', rule='compact3', take=8, cap=4096, key_tol=0.5, refit='yaw'),
    'lv2m3c4k': dict(mode='merged', rule='compact3', take=8, cap=4096, key_tol=0.5, refit='yaw'),
    'lv2o3': dict(mode='objcheck', rule='compact3', key_tol=0.8),
    'lv2fp3ky': dict(mode='fallback', rule='compact3', form='pairs', take=16, min_dist=3.0, refit='yaw'),
    'lv2fp3t8y': dict(mode='fallback', rule='compact3', form='pairs', take=8, min_dist=3.0, refit='yaw'),
    'lv2mp3t8y': dict(mode='merged', rule='compact3', form='pairs', take=8, min_dist=3.0, refit='yaw'),
}


def main():
    src = (ROOT / 'configs' / 'limits' / 'limits_gs.toml').read_text().splitlines()
    run = '\n'.join(src[3:11]).replace('kernels_gs', 'levels_gs')
    meth = '\n'.join(src[11:54])
    out = ['# Hash levels (brief "levels", docs/sat_levels.md; 2026-11-24): ours_gpu_tri_comb of limits_gs.toml unchanged,',
           '# plus engine.extra.levels (core/levels.py; off when absent). Written by scripts/limits/lv_make_config.py.',
           '# a = level 2 alone, f = level 2 first with the level-1 vote as the fallback; values not tuned.', '', run, '']
    for name, v in VARIANTS.items():
        m = meth.replace('ours_gpu_tri_comb', f'ours_gpu_tri_comb_{name}')
        lines = m.splitlines()
        at = lines.index(f'[methods.ours_gpu_tri_comb_{name}.landmark_params]')
        lev = [f'[methods.ours_gpu_tri_comb_{name}.engine.extra.levels]'] + \
              [f'{k} = "{x}"' if isinstance(x, str) else f'{k} = {x}' for k, x in v.items()]
        out += lines[:at] + lev + lines[at:] + ['']
    (ROOT / 'configs' / 'limits' / 'lv_gs.toml').write_text('\n'.join(out))


if __name__ == '__main__':
    main()
