"""Vote over time: figures of a 60 s part of a walk (truth only for drawing).

  vt_figs.py --tag T --gnss TG --win seq:t0_s:t1_s:name [...]   -> OUT/fig/<name>.png

Map: cadastral buildings (grey) and the LiDAR building mask (light outline); the registered path (tag T), the GNSS-only
vote path (tag TG), the GNSS fixes and the truth. Axes in the G frame (LV95 minus the fixed offset).
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vt_common as V  # noqa: E402
import vt_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--gnss', required=True)
    ap.add_argument('--win', nargs='+', required=True)
    ap.add_argument('--title', nargs='+', required=True)
    a = ap.parse_args()
    od = V.OUT / 'fig'
    od.mkdir(parents=True, exist_ok=True)
    Mc = V.mask_cad()
    for w, title in zip(a.win, a.title):
        seq, t0, t1, name = w.split(':')
        o = V.Odo(seq)
        d = pd.read_csv(V.OUT / 'runs' / a.tag / f'{seq}.csv')
        g = pd.read_csv(V.OUT / 'runs' / a.gnss / f'{seq}.csv')
        ts0 = o.t[0] + int(float(t0) * 1e9)
        ts1 = o.t[0] + int(float(t1) * 1e9)
        m = (d.t_ns >= ts0) & (d.t_ns <= ts1)
        tt = d.t_ns[m].to_numpy(np.int64)
        pg, _, ok = E.truth_at(seq, o, tt)
        tf, Pf, _ = V.fixes(seq)
        fm = (tf >= ts0) & (tf <= ts1)
        allp = np.r_[pg[ok], d[m][['x', 'y']].dropna().to_numpy(), g[m][['x', 'y']].dropna().to_numpy()]
        lo, hi = allp.min(0) - 15, allp.max(0) + 15
        x0, y0 = np.floor(lo / V.RES) * V.RES
        n = int(np.ceil((hi - lo).max() / V.RES)) + 2
        C = V.crop_mask(Mc, x0, y0, n)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(C, origin='lower', extent=(x0, x0 + n * V.RES, y0, y0 + n * V.RES), cmap='Greys', vmin=0, vmax=2.5,
                  interpolation='nearest')
        ax.plot(pg[ok, 0], pg[ok, 1], '-', color='black', lw=2.0, label='truth')
        ax.plot(Pf[fm, 0], Pf[fm, 1], '.', color='tab:orange', ms=4, label='GNSS fixes')
        ax.plot(g.x[m], g.y[m], '-', color='tab:orange', lw=1.5, label='GNSS-only vote')
        ax.plot(d.x[m], d.y[m], '-', color='tab:blue', lw=1.8, label='vote with map (GNSS, facade lines, free space, wall cells)')
        ax.set_xlim(lo[0], lo[0] + (hi - lo).max())
        ax.set_ylim(lo[1], lo[1] + (hi - lo).max())
        ax.set_aspect('equal')
        ax.set_xlabel('East (m, LV95 minus offset)')
        ax.set_ylabel('North (m, LV95 minus offset)')
        ax.set_title(title.replace('_', ' '))
        ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        fig.savefig(od / f'{name}.png', dpi=130)
        plt.close(fig)
        print(od / f'{name}.png')


if __name__ == '__main__':
    main()
