"""Write the reference methods of step 5 (docs/scale_kernels.md) into configs/boreas/kernels_gs.toml and
configs/boreas/freeway_gpu.toml: the triples with the chosen lookup (S1, S7) and the compact pipeline (S2) at the
frozen cap (`ours_gpu_tri_k`), with the decision without a line (`_noline`), the cap lifted to 4 million
(`_cap4m`) and no cap (`_nocap`); the quads with the in-place lookup (`ours_gpu_quad_k`, `_noline`).
Existing blocks of these names are replaced.

    env -u PYTHONPATH uv run python scripts/gpu/kernel_chosen_methods.py "inplace:fmt=none"
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def block(s: str, name: str) -> str:
    i = s.index(f'[methods.{name}]')
    j = s.find('\n# ----', i)
    return s[i:j if j > 0 else len(s)].rstrip('\n') + '\n'


def drop(s: str, name: str) -> str:
    if f'[methods.{name}]' not in s:
        return s
    i = s.index(f'[methods.{name}]')
    j = s.find('\n# ----', i)
    k = s.rfind('\n# ----', 0, i)
    return s[:k] + (s[j:] if j > 0 else '\n')


def main():
    spec = sys.argv[1]
    for p in (ROOT / 'configs/boreas/kernels_gs.toml', ROOT / 'configs/boreas/freeway_gpu.toml'):
        s = p.read_text()
        names = ['ours_gpu_tri_k', 'ours_gpu_tri_k_noline', 'ours_gpu_tri_k_cap4m', 'ours_gpu_tri_k_nocap',
                 'ours_gpu_quad_k', 'ours_gpu_quad_k_noline']
        for n in names:
            s = drop(s, n)
        tri = block(s, 'ours_gpu_tri_s1sub').replace('ours_gpu_tri_s1sub', 'NAME').replace(
            'lookup = "inplace:sub=1"', f'lookup = "{spec}"\ncompact = true')
        quad = block(s, 'ours_gpu_quad_s1sub').replace('ours_gpu_quad_s1sub', 'NAME')
        out = [f'\n# ---- step 5, reference methods: triples with lookup "{spec}" and the compact pipeline (S1, S7, S2);\n'
               '# quads with the in-place lookup (cells 1 x radius); line and decision without a line; lifted caps\n']
        out.append(tri.replace('NAME', 'ours_gpu_tri_k'))
        out.append(tri.replace('NAME', 'ours_gpu_tri_k_noline').replace('vote_dof = "gravity"\n',
                                                                         'vote_dof = "gravity"\ndecision = "nfa"\n'))
        out.append(tri.replace('NAME', 'ours_gpu_tri_k_cap4m').replace('regroup = 1.5\n',
                                                                        'regroup = 1.5\nmax_candidates = 4000000\n'))
        out.append(tri.replace('NAME', 'ours_gpu_tri_k_nocap').replace('regroup = 1.5\n',
                                                                        'regroup = 1.5\nmax_candidates = 0\n'))
        out.append(quad.replace('NAME', 'ours_gpu_quad_k'))
        out.append(quad.replace('NAME', 'ours_gpu_quad_k_noline').replace('map = "engine"\n',
                                                                           'map = "engine"\naccept = "nfa"\n'))
        p.write_text(s.rstrip('\n') + '\n' + ''.join(out))
        print(p, 'written')


if __name__ == '__main__':
    main()
