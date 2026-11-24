"""Night 2026-11-24 (agent "objects"): found again against chance, one point per object type, with the Harris corners
(the bar: 5,000 per km2) and the same corners thinned to the strongest share (the corner curve). Tune part, truth
side, r = 3 m, uniform chance (diag/ob_study.json of ob_study.py). Plain plot.

    env -u PYTHONPATH uv run python scripts/aerial/ob_plot.py
Output: data/work/demos/aerial/fig/night2/objects_found_again.png
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial'
TYPES = [   # key in ob_study.json, label, marker
    ('ob_rc_roads', 'road centre-line points (road network)', 'o'),
    ('ob_rc_lv5', 'road centre-line points (LoveDA road class)', 'o'),
    ('ob_rj_roads', 'road junctions (road network)', 's'),
    ('ob_rj_roads_s3', 'road junctions, short arms (road network)', 's'),
    ('ob_lj_lv5', 'land-cover junctions (LoveDA, regions >= 25 m2)', '^'),
    ('ob_lj_lv5_m100', 'land-cover junctions (LoveDA, regions >= 100 m2)', '^'),
    ('ob_sj_a0', 'SAM segment junctions (all segments)', 'v'),
    ('ob_sj_a100', 'SAM segment junctions (segments >= 100 m2)', 'v'),
    ('ob_vb_lv5', 'vegetation patches 10-400 m2 (LoveDA forest)', 'D'),
    ('ob_bb_lv5', 'building patches 20-600 m2 (LoveDA building)', 'P'),
]


def main():
    s = json.load(open(f'{OUT}/diag/ob_study.json'))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cur = [k for k in ('harris05_d5k_ow4:0.01', 'harris05_d5k_ow4:0.02', 'harris05_d5k_ow4:0.05',
                       'harris05_d5k_ow4:0.1', 'harris05_d5k_ow4:0.25', 'harris05_d5k_ow4') if k in s]
    xs = [s[k]['radius']['3']['chance_mean'] for k in cur]
    ys = [s[k]['radius']['3']['found_mean'] for k in cur]
    ax.plot(xs, ys, '-', color='0.5', label='Harris corners, strongest share (1% to 100%)')
    h = s['harris05_d5k_ow4']['radius']['3']
    ax.plot([h['chance_mean']], [h['found_mean']], '*', color='k', ms=14, label='Harris corners, 5,000 per km2 (the bar)')
    for k, lab, m in TYPES:
        if k not in s:
            continue
        r = s[k]['radius']['3']
        ax.plot([max(r['chance_mean'], 1e-4)], [r['found_mean']], m, ms=8, label=lab)
    ax.set_xscale('log')
    ax.set_xlabel('chance share (random pose, r = 3 m)')
    ax.set_ylabel('found again (true pose, r = 3 m)')
    ax.set_title('Object landmarks: found again against chance (tune)')
    ax.legend(fontsize=7, loc='upper left')
    ax.set_ylim(0, 0.7)
    os.makedirs(f'{OUT}/fig/night2', exist_ok=True)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig/night2/objects_found_again.png', dpi=150)
    print(f'{OUT}/fig/night2/objects_found_again.png')


if __name__ == '__main__':
    main()
