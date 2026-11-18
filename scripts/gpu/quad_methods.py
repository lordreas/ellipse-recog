"""Write the quad methods of the memory work (docs/scale_quads.md) into configs/boreas/kernels_gs.toml and
configs/boreas/freeway_gpu.toml, derived from ``ours_gpu_quad_s1sub`` (frozen quad values, engine map). Existing
blocks of these names (and the section comment written by this script) are replaced.

- ``ours_gpu_quad_n2`` / ``_n1``: no stored descriptor (``fmt=none``), cells of 2 x / 1 x radius, frozen pipeline;
- ``ours_gpu_quad_c2`` / ``_c1``: the same with the compact pipeline (``compact = true``);
- ``ours_gpu_quad_k2``: the exact reference with the chosen layout ``LOOKUP`` (argument), compact, frozen line;
- ``ours_gpu_quad_stopNN``: the reference with the stop list ``cap_random`` (NN% of the map quads removed);
- ``ours_gpu_quad_comb``: the reference with the stop list ``cap_random`` ``DROP`` (argument), cap of 4 million, the
  decision without a line with the local term (the quad counterpart of ``ours_gpu_tri_comb``);
  ``ours_gpu_quad_comb_alt``: the same with the other cell size (bench only);
- ``ours_gpu_quad_k8``, ``ours_gpu_quad_comb8``: ``_k2`` and ``_comb`` with 8-byte map quads (``idx=16``, exact);
- ``ours_gpu_quad_k2_nocap``, ``ours_gpu_quad_n2_cap4m``: working memory beyond the frozen cap (measurement only).

    env -u PYTHONPATH uv run python scripts/gpu/quad_methods.py "inplace:fmt=none" 0.2
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEAD = '# ---- quads with the memory work (docs/scale_quads.md)'


def block(s: str, name: str) -> str:
    i = s.index(f'[methods.{name}]')
    j = s.find('\n# ----', i)
    return s[i:j if j > 0 else len(s)].rstrip('\n') + '\n'


def main():
    spec = sys.argv[1] if len(sys.argv) > 1 else 'inplace:fmt=none'
    drop = sys.argv[2] if len(sys.argv) > 2 else None
    for p in (ROOT / 'configs/boreas/kernels_gs.toml', ROOT / 'configs/boreas/freeway_gpu.toml'):
        s = p.read_text()
        if HEAD in s:                                   # replace the section of an earlier call
            s = s[:s.index(HEAD)].rstrip('\n') + '\n'
        base = block(s, 'ours_gpu_quad_s1sub').replace('ours_gpu_quad_s1sub', 'NAME')
        assert 'lookup = "inplace:sub=1"\n' in base and 'map = "engine"\n' in base

        def make(name, lookup, compact=False, extra_gpu='', vote_extra='', select=None):
            b = base.replace('NAME', name).replace('lookup = "inplace:sub=1"\n', f'lookup = "{lookup}"\n'
                                                   + ('compact = true\n' if compact else '') + extra_gpu)
            if vote_extra:
                b = b.replace('accept_slope = 0.16\n', 'accept_slope = 0.16\n' + vote_extra)
            if select is not None:
                b += f'[methods.{name}.map_select]\nrule = "cap_random"\ndrop = {select}\n'
            return b

        out = [f'\n{HEAD}: no stored descriptor (fmt=none), cells of 2 x (n2, c2) and 1 x\n'
               '# radius (n1, c1), frozen (n) and compact (c) pipeline; k2 = the exact reference of the chosen layout\n'
               f'# ({spec}); stop list variants (cap_random) and the combined quad variant\n']
        out.append(make('ours_gpu_quad_n2', 'inplace:fmt=none'))
        out.append(make('ours_gpu_quad_n1', 'inplace:sub=1,fmt=none'))
        out.append(make('ours_gpu_quad_c2', 'inplace:fmt=none', compact=True))
        out.append(make('ours_gpu_quad_c1', 'inplace:sub=1,fmt=none', compact=True))
        out.append(make('ours_gpu_quad_k2', spec, compact=True))
        for d in ('05', '10', '20', '30'):
            out.append(make(f'ours_gpu_quad_stop{d}', spec, compact=True, select=f'0.{d}'))
        if drop is not None:
            out.append(make('ours_gpu_quad_comb', spec, compact=True, extra_gpu='accept = "nfa"\nnfa_local = true\n',
                            vote_extra='max_candidates = 4000000\n', select=drop))
            # the same with the other cell size (timing and map size only)
            other = 'inplace:sub=1,fmt=none' if 'sub=1' not in spec else 'inplace:fmt=none'
            out.append(make('ours_gpu_quad_comb_alt', other, compact=True,
                            extra_gpu='accept = "nfa"\nnfa_local = true\n', vote_extra='max_candidates = 4000000\n',
                            select=drop))
            # working memory beyond the frozen cap (memory measurement only): the compact reference without a cap and
            # the frozen pipeline with a cap of 4 million (its lookup returns nothing with max_candidates = 0)
            out.append(make('ours_gpu_quad_k2_nocap', spec, compact=True, vote_extra='max_candidates = 0\n'))
            out.append(make('ours_gpu_quad_n2_cap4m', 'inplace:fmt=none', vote_extra='max_candidates = 4000000\n'))
            # item 9: 8-byte map quads (exact): the reference with the line and the combined variant
            out.append(make('ours_gpu_quad_k8', spec + ',idx=16', compact=True))
            out.append(make('ours_gpu_quad_comb8', spec + ',idx=16', compact=True,
                            extra_gpu='accept = "nfa"\nnfa_local = true\n', vote_extra='max_candidates = 4000000\n',
                            select=drop))
        p.write_text(s.rstrip('\n') + '\n' + ''.join(out))
        print(p, 'written')


if __name__ == '__main__':
    main()
