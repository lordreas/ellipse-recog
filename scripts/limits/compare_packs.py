"""``compare.py`` summed over the packs of two cross runs (docs/scale_limits.md section 5.3):

    env -u PYTHONPATH uv run python scripts/limits/compare_packs.py limits-e500:v3_quat_nb_q8_cl limits-e500-far:v3_quat_nb_q8_far
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare, load  # noqa: E402

PACKS = ('gs-val', 'fw', 'cc', 'venman', 'd2')


def main():
    (ra, ma), (rb, mb) = (s.split(':') for s in sys.argv[1:3])
    tot = dict(queries=0, same_status=0, same_class=0, answered_both=0, top_count_changed=0, counts_changed=0)
    dmax = 0.0
    for pk in PACKS:
        c = compare(load(f'{ra}/{pk}:{ma}'), load(f'{rb}/{pk}:{mb}'), cross=True)
        print(pk, {k: c[k] for k in tot}, f"{c['max_t_diff_m']:.2e} m", c['differing_status'][:5])
        for k in tot:
            tot[k] += c[k]
        dmax = max(dmax, c['max_t_diff_m'])
    print('all', tot, f'largest pose difference {dmax:.2e} m')


if __name__ == '__main__':
    main()
