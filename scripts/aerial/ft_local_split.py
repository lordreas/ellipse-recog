"""Found again against chance (tune, 3 m; diag/sat_<variant>_tune_r3_h650.csv of diag.py) overall and for the three
clusters of frames whose true place misses the pieces agent's list at 625 km2 (616-1241, 6066-6741, from 10266),
with the landmarks per image and the map density (night 2026-11-23, agent features).

    env -u PYTHONPATH uv run python scripts/aerial/ft_local_split.py d_harris05_d5k_z19 d_harris05_l8_z19 ...
"""
import glob
import sys

import numpy as np
import pandas as pd

D = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
CLUSTERS = [(616, 1241), (6066, 6741), (10266, 10 ** 9)]


def main():
    rows = []
    for v in sys.argv[1:]:
        d = pd.read_csv(f'{D}/diag/sat_{v}_tune_r3_h650.csv')
        d = d[d.n > 0]
        inc = np.zeros(len(d), bool)
        for a, b in CLUSTERS:
            inc |= (d.frame >= a) & (d.frame <= b)
        det = v.replace('d_', '', 1).replace('_z19', '')
        nmap = sum(len(np.load(f)['x']) for f in glob.glob(f'{D}/cache/det/sat_z19/{det}/*.npz'))
        for name, sel in (('all', np.ones(len(d), bool)), ('miss clusters', inc), ('other frames', ~inc)):
            s = d[sel]
            rows.append(dict(variant=v, frames=name, queries=len(s), per_image=float(s.n.median()),
                             found_again=float(s.share.mean()), chance=float(s.chance.mean()),
                             found_minus_chance=float((s.share - s.chance).mean()), map_points=nmap))
    t = pd.DataFrame(rows)
    with pd.option_context('display.width', 200):
        print(t.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main()
