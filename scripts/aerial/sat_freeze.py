"""Write the frozen satellite configs (chosen on the TUNE part, 2026-11-20): ratio rule 1.5 everywhere; eps 0.01 where
it gave zero wrong places and zero not-in-map answers on tune, else 0.001 (scripts/aerial/sat_tune{2,3,4}.sh).

    python3 scripts/aerial/sat_freeze.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tomllib  # noqa: E402

from sweep import dump_toml  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EPS = {  # (base config, strip) -> eps, from the tune runs
    ('sat_quad_known', 0): 0.001, ('sat_quad_known', 3): 0.01,
    ('sat_tri3d_known', 0): 0.01, ('sat_tri3d_known', 3): 0.01,
    ('sat_tri2d_known', 0): 0.001, ('sat_tri2d_known', 3): 0.01,
    ('sat_quad_unknown', 0): 0.001, ('sat_quad_unknown', 3): 0.01,
    ('sat_tri2d_unknown', 0): 0.01, ('sat_tri2d_unknown', 3): 0.01,
}


def main():
    out = f'{REPO}/configs/aerial/sat_final'
    os.makedirs(out, exist_ok=True)
    for (base, strip), eps in EPS.items():
        d = tomllib.load(open(f'{REPO}/configs/aerial/{base}.toml', 'rb'))
        d['engine'].setdefault('extra', {})
        d['engine']['extra']['nfa_ratio'] = 1.5
        d['engine']['extra']['nfa_eps'] = eps
        txt = (f'# FROZEN on the tune part (2026-11-20): {base} with ratio 1.5 and eps {eps} for strip {strip}.\n'
               + dump_toml(d))
        open(f'{out}/{base}_s{strip}.toml', 'w').write(txt)
        print(f'{out}/{base}_s{strip}.toml')


if __name__ == '__main__':
    main()
