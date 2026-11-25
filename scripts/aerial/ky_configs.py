"""Configs of the agent "key" (tune only): a base config of the features work plus the direction key and other values.

    env -u PYTHONPATH uv run python scripts/aerial/ky_configs.py

Writes configs/aerial/ky/<name>.toml: the base file unchanged, with the lines of ``SET`` replaced or appended in the
[engine] / [engine.extra] tables.
"""
from __future__ import annotations

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H25 = 'configs/aerial/ft/c64_h25_f10n10.toml'
H20 = 'configs/aerial/ft/c64_f10n10.toml'
Q4K = 'configs/aerial/ft/c64_q4k_f10n10.toml'
KB = {'dir_key': '"bound"'}
LAY = '"inplace:sub=1,fmt=f32"'
# name: (base, {engine key: value}, {extra key: value})
CONFIGS = {
    'c64_h25_f10n10_kb': (H25, {}, KB),
    'c64_h25_f10n10_kd': (H25, {}, {'dir_key': '"diff"'}),
    'c64_h25_f10n10_kf12': (H25, {}, {'dir_key': '"fixed"', 'dir_key_deg': '12.0'}),
    'c64_h25_f10n10_kf15': (H25, {}, {'dir_key': '"fixed"', 'dir_key_deg': '15.0'}),
    'c64_f10n10_kb': (H20, {}, KB),
    'c64_q4k_f10n10_kb': (Q4K, {}, KB),
    # the lookup layout: stored descriptors and sub-cells (L), with the keys (keyed sub-cells)
    'c64_h25_f10n10_L': (H25, {}, {'lookup': LAY}),
    'c64_h25_f10n10_kbL': (H25, {}, {**KB, 'lookup': LAY}),
    'c64_h25_f10n10_kf15L': (H25, {}, {'dir_key': '"fixed"', 'dir_key_deg': '15.0', 'lookup': LAY}),
    'c64_h25_f10n10_kf12L': (H25, {}, {'dir_key': '"fixed"', 'dir_key_deg': '12.0', 'lookup': LAY}),
    'c64_f10n10_kbL': (H20, {}, {**KB, 'lookup': LAY}),
    'c64_f10n10_L': (H20, {}, {'lookup': LAY}),
    'c64_q4k_f10n10_kbL': (Q4K, {}, {**KB, 'lookup': LAY}),
    'c64_q4k_f10n10_L': (Q4K, {}, {'lookup': LAY}),
    # M3: spend the cheaper lookup on recall (single images, 2.5 m base, layout and bound key)
    'c64_h25_f10n10_kbL_q2k': (H25, {'query_cap': '2048'}, {**KB, 'lookup': LAY}),
    'c64_h25_f10n10_kbL_q4k': (H25, {'query_cap': '4096'}, {**KB, 'lookup': LAY}),
    'c64_h30_f10n10_kbL': (H25, {'hash_radius': '3.0'}, {**KB, 'lookup': LAY}),
    'c64_h25_f15n10_kbL': (H25, {}, {**KB, 'lookup': LAY, 'dir_filter_deg': '15.0'}),
    'c64_h25_f10n10_kbL_t10': (H25, {}, {**KB, 'lookup': LAY, 'query_take': '10'}),
    'c64_h25_f10n10_kbL_t12': (H25, {}, {**KB, 'lookup': LAY, 'query_take': '12'}),
    'c64_h25_f10n10_kbL_t10q2k': (H25, {'query_cap': '2048'}, {**KB, 'lookup': LAY, 'query_take': '10'}),
    'c64_h25_f10n10_kbL_t12q4k': (H25, {'query_cap': '4096'}, {**KB, 'lookup': LAY, 'query_take': '12'}),
    # lead's request (statistics of the agent "dims"): take 12 on BOTH sides (map and query), no query cap
    # (16,384 holds every query triple of an image), tighter tolerances
    'c64_t12nc_h17_f10n10_kbL': (H25, {'take': '12', 'query_cap': '16384', 'hash_radius': '1.7'}, {**KB, 'lookup': LAY}),
    'c64_t12nc_h21_f75n10_kbL': (H25, {'take': '12', 'query_cap': '16384', 'hash_radius': '2.1'},
                                 {**KB, 'lookup': LAY, 'dir_filter_deg': '7.5'}),
    'c64_t12nc_h20_f10n10_kbL': (H25, {'take': '12', 'query_cap': '16384', 'hash_radius': '2.0'}, {**KB, 'lookup': LAY}),
    # t12q4k with today's layout and no key (the old-layout side of the whole-query timing)
    'c64_h25_f10n10_t12q4k_old': (H25, {'query_cap': '4096'}, {'query_take': '12'}),
}


def write(name, base, eng, ext):
    lines = open(os.path.join(REPO, base)).read().splitlines()
    out, table = [f'# Agent key, 2026-11-24 (tune only): {os.path.basename(base)} with {eng} {ext}.'], None
    for ln in lines[1:] if lines and lines[0].startswith('#') else lines:
        m = re.match(r'^\[(.+)\]$', ln.strip())
        if m:
            table = m.group(1)
        k = ln.split('=')[0].strip() if '=' in ln else None
        if table == 'engine' and k in eng:
            ln = f'{k} = {eng[k]}'
        if table == 'engine.extra' and k in ext:
            ln = f'{k} = {ext[k]}'
        out.append(ln)
    have = {ln.split('=')[0].strip() for ln in out if '=' in ln}
    i = out.index('[engine.extra]')
    for k, v in eng.items():
        if k not in have:
            out.insert(i, f'{k} = {v}')
            i += 1
    out += [f'{k} = {v}' for k, v in ext.items() if k not in have]
    os.makedirs(os.path.join(REPO, 'configs/aerial/ky'), exist_ok=True)
    open(os.path.join(REPO, f'configs/aerial/ky/{name}.toml'), 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    for n, (b, e, x) in CONFIGS.items():
        write(n, b, e, x)
        print(n)
