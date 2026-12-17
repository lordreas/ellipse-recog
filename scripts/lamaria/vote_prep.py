"""Map-vote positions as the GPS input of OKVIS2-X (rows G4, G5 of docs/lamaria_gnssokvis.md). No truth is read.

  vote_prep.py <row> <V1_gfbc|V1_gfb> --sigma S [--sigma-low S2 --conf-low C] [--every N] [--drop D] <sequence> ...

Input: data/work/demos/lamaria_votetime/runs/<version>/<seq>.csv (t_ns, x, y, th, conf; one row per second, empty
before the first answer; x, y in the truth frame = LV95 minus the fixed offset, the frame of gnss_prep.py).
Height: the vote has none; z = height of the kept GNSS fixes (gnss/<seq>/fixes.csv) interpolated at the vote time,
vertical sigma SIG_V (10 m: wide, and the largest value the robust GPS initialisation accepts).
Horizontal sigma: S; with --sigma-low, S2 where conf < C. Rate: one answer every N s (N = 1: all). --drop D: the
answers of the first D s after the first answer are not used.
Output: data/work/demos/lamaria_gnssokvis/gnss/<seq>/<row>/data.csv in the "cartesian" format of the reader, ending with
the copy of the last row at +1e6 s (see gnss_prep.py), and settings.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = Path('/home/leonard/git/ellipse-recog')
VOTE = MAIN / 'data' / 'work' / 'demos' / 'lamaria_votetime' / 'runs'
OUT = MAIN / 'data' / 'work' / 'demos' / 'lamaria_gnssokvis' / 'gnss'
SIG_V = 10.0


def prep(seq: str, a) -> dict:
    v = pd.read_csv(VOTE / a.version / f'{seq}.csv').dropna(subset=['x', 'y']).reset_index(drop=True)
    g = pd.read_csv(OUT / seq / 'fixes.csv')
    g = g[g.kept == 1]
    t = v.t_ns.to_numpy(np.int64)
    keep = (t - t[0]) * 1e-9 >= a.drop
    keep &= (np.round((t - t[0]) * 1e-9).astype(int) % a.every) == 0
    v = v[keep]
    t = v.t_ns.to_numpy(np.int64)
    z = np.interp(t, g.t_ns.to_numpy(np.int64), g.H.to_numpy(float))
    sh = np.full(len(v), a.sigma)
    if a.sigma_low is not None:
        sh[v.conf.to_numpy(float) < a.conf_low] = a.sigma_low
    rows = [f'{ti},{x:.4f},{y:.4f},{zi:.4f},{s:.3f},{s:.3f},{SIG_V:.3f}'
            for ti, x, y, zi, s in zip(t, v.x, v.y, z, sh)]
    rows.append(rows[-1].replace(str(t[-1]), str(t[-1] + 10**15), 1))
    o = OUT / seq / a.row
    o.mkdir(parents=True, exist_ok=True)
    (o / 'data.csv').write_text('#timestamp [ns],x,y,z,sigma_x,sigma_y,sigma_z\n' + '\n'.join(rows) + '\n')
    st = dict(row=a.row, version=a.version, sigma=a.sigma, sigma_low=a.sigma_low, conf_low=a.conf_low, every=a.every,
              drop=a.drop, sigma_v=SIG_V, n=len(v))
    (o / 'settings.json').write_text(json.dumps(st))
    return dict(seq=seq, **st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('row')
    ap.add_argument('version', choices=['V1_gfbc', 'V1_gfb'])
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--sigma', type=float, default=2.0)
    ap.add_argument('--sigma-low', type=float, default=None)
    ap.add_argument('--conf-low', type=float, default=0.5)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--drop', type=float, default=0.0)
    a = ap.parse_args()
    for s in a.seqs:
        print(prep(s, a))


if __name__ == '__main__':
    main()
