"""Corner density of the maps (agent "maps", docs/aerial_maps.md): corners per km2 of every chunk core of the front-end,
the share of chunks whose window reached the density cap, the land (valid pixel) share, the tiles absent; density
maps and the per-chunk density histograms of all maps. No query, no truth.

    env -u PYTHONPATH uv run python scripts/aerial/maps_stats.py --area vpair            # one map: JSON + density maps
    env -u PYTHONPATH uv run python scripts/aerial/maps_stats.py --hist vpair hkairport:8750 ...   # histograms
(``area:half`` for a square box; AMtown is drawn from its stored box landmarks, 2,460 km2.)
Output: data/work/demos/aerial/maps/<area>/stats_<tag>.json, data/work/demos/aerial/maps/fig/*.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bigmap_frontend as B  # noqa: E402

from ellipse_recog.aerial import mapdef as MD  # noqa: E402

FIG = f'{MD.OUT}/maps/fig'
DETS = {'harris05_d5k': ('5k', 5000.0, 'big_d_harris05_d5k_z19'),
        'harris05_d12k_ow4': ('12k', 12000.0, 'big_d_harris05_d12k_ow4_z19')}
LABEL = {'amtown': 'AMtown', 'vpair': 'VPAIR', 'hkairport': 'HKairport', 'hkisland': 'HKisland'}
COLOR = {'amtown': '#2a78d6', 'vpair': '#eb6834', 'hkairport': '#1baf7a', 'hkisland': '#eda100'}
CHUNK_KM2 = B.CORE * B.CORE / 1e6
CELL = 8                                               # chunks per side of a cell of the figures (960 m)


def chunk_counts(md, half):
    """{det: (ij (n, 2), core points (n,))} of the chunks whose core lies inside the box, and the stats records."""
    e0, n0, e1, n1 = md.box_for(half)
    inside = [ij for ij in md.chunk_list(half)
              if md.chunk_box(*ij)[0] >= e0 and md.chunk_box(*ij)[2] <= e1 and md.chunk_box(*ij)[1] >= n0
              and md.chunk_box(*ij)[3] <= n1]
    if md.name == 'amtown':                            # stored box landmarks (shift added back), no stats records
        out = {}
        for det, (_, _, mname) in DETS.items():
            x = np.load(f'{md.pieces}/landmarks_{mname}_{md.tag(half)}.npy') + md.shift()
            ij = np.floor((x - np.asarray(md.chunk_origin)) / B.CORE).astype(np.int64)
            key = ij[:, 0] * 100000 + ij[:, 1]
            u, c = np.unique(key, return_counts=True)
            cnt = dict(zip(u.tolist(), c.tolist()))
            ii = np.array(inside)
            out[det] = (ii, np.array([cnt.get(int(i) * 100000 + int(j), 0) for i, j in inside]))
        return out, {}
    st = B.read_stats(md)
    ii = np.array([ij for ij in inside if ij in st])
    out = {det: (ii, np.array([st[tuple(ij)]['d'][det][0] for ij in ii])) for det in DETS}
    return out, {tuple(ij): st[tuple(ij)] for ij in ii}


def summary(area, half):
    md = MD.get(area)
    e0, n0, e1, n1 = md.box_for(half)
    cc, st = chunk_counts(md, half)
    s = dict(map=md.name, tag=md.tag(half), box=[e0, n0, e1, n1], km2=round((e1 - e0) * (n1 - n0) / 1e6, 2),
             chunks_inside=int(len(next(iter(cc.values()))[0])))
    if st:
        valid = np.array([r['valid'] for r in st.values()])
        s['land_share'] = round(float(valid.mean()), 4)              # valid pixels of the windows (tiles present)
        s['chunks_without_land'] = int((valid == 0).sum())
        absent = {tuple(t) for r in st.values() for t in r['absent']}
        s['tiles_absent'] = len(absent)
    for det, (key, dens, _) in DETS.items():
        ij, n = cc[det]
        d = n / CHUNK_KM2
        row = dict(points_in_inside_chunks=int(n.sum()), per_km2=round(float(d.mean()), 1),
                   per_km2_quantiles_5_25_50_75_95=[round(float(v), 0) for v in np.percentile(d, [5, 25, 50, 75, 95])],
                   share_chunks_below_half_cap=round(float((d < 0.5 * dens).mean()), 4))
        _, dc, nch = cells(ij, n)
        dc = dc[nch == CELL * CELL]
        if len(dc):
            row.update(cells_960m=int(len(dc)),
                       cells_per_km2_quantiles_5_25_50_75_95=[round(float(v), 0) for v in
                                                              np.percentile(dc, [5, 25, 50, 75, 95])],
                       share_cells_below_80pct_of_cap=round(float((dc < 0.8 * dens).mean()), 4),
                       share_cells_below_half_cap=round(float((dc < 0.5 * dens).mean()), 4))
        if st:
            rec = [st[tuple(c)]['d'][det] for c in ij]
            win, cap = np.array([r[1] for r in rec]), np.array([r[2] for r in rec])
            valid = np.array([st[tuple(c)]['valid'] for c in ij])
            land = valid > 0
            row['share_chunks_cap_reached'] = round(float((win >= cap)[land].mean()), 4) if land.any() else 0.0
            row['per_km2_of_land'] = round(float(n.sum() / max((valid * CHUNK_KM2).sum(), 1e-9)), 1)
        s[key] = row
    return s, cc


def cells(ij, n, k: int = CELL):
    """Corners per km2 of cells of k x k chunks (960 m): (cell index (m, 2) from the lowest chunk, density (m,))."""
    c = (ij - ij.min(0)) // k
    key = c[:, 0] * 100000 + c[:, 1]
    u, inv = np.unique(key, return_inverse=True)
    pts = np.bincount(inv, weights=n)
    nch = np.bincount(inv)
    return np.c_[u // 100000, u % 100000], pts / (nch * CHUNK_KM2), nch


def density_map(area, half, cc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    md = MD.get(area)
    os.makedirs(FIG, exist_ok=True)
    out = []
    for det, (key, dens, _) in DETS.items():
        ij, n = cc[det]
        i0, j0 = ij.min(0)
        c, d, _ = cells(ij, n)
        img = np.full(tuple(c.max(0) + 1)[::-1], np.nan)
        img[c[:, 1], c[:, 0]] = d
        E0, N0 = md.chunk_origin
        s = CELL * B.CORE
        ext = [(E0 + i0 * B.CORE) / 1e3, (E0 + i0 * B.CORE + (c[:, 0].max() + 1) * s) / 1e3,
               (N0 + j0 * B.CORE) / 1e3, (N0 + j0 * B.CORE + (c[:, 1].max() + 1) * s) / 1e3]
        w = (ext[1] - ext[0])
        h = (ext[3] - ext[2])
        fig, ax = plt.subplots(figsize=(min(11.0, 2.0 + 7.5 * w / max(w, h)), 1.2 + 7.5 * h / max(w, h)))
        im = ax.imshow(img, origin='lower', extent=ext, cmap='Blues', vmin=0, vmax=1.2 * dens, interpolation='nearest')
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label('corners per km2 (cells of 960 m)')
        ax.set_title(f'{LABEL[md.name]} map: Harris corners per km2, cap {int(dens):,} per km2')
        ax.set_xlabel('east (km, local frame)')
        ax.set_ylabel('north (km, local frame)')
        fig.tight_layout()
        p = f'{FIG}/density_{md.name}_{md.tag(half)}_{key}.png'
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out.append(p)
    return out


def histograms(specs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    data = []
    for sp in specs:
        name, _, h = sp.partition(':')
        half = float(h) if h else (24800.0 if name == 'amtown' else None)
        data.append((name, half, chunk_counts(MD.get(name), half)[0]))
    out = []
    for det, (key, dens, _) in DETS.items():
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        bins = np.linspace(0, 1.5 * dens, 61)
        for name, half, cc in data:
            _, d, nch = cells(*cc[det])
            d = d[nch == CELL * CELL]                  # full cells only
            w = np.full(len(d), 100.0 / max(len(d), 1))
            ax.hist(np.clip(d, 0, bins[-1] - 1), bins=bins, weights=w, histtype='step', lw=2, color=COLOR[name],
                    label=f'{LABEL[name]} ({MD.get(name).tag(half)})')
        ax.axvline(dens, color='#52514e', lw=1, ls='--', label=f'cap {int(dens):,} per km2')
        ax.set_title(f'Map corner density per cell of 960 m, Harris {key} per km2')
        ax.set_xlabel('corners per km2 in a cell of 960 m')
        ax.set_ylabel('share of cells (%)')
        ax.legend(frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        p = f'{FIG}/density_hist_{key}.png'
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out.append(p)
    return out


def _du(paths) -> int:
    n = 0
    for p in paths:
        if os.path.isfile(p):
            n += os.path.getsize(p)
        elif os.path.isdir(p):
            for root, _, files in os.walk(p):
                n += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return n


def products(area, half) -> dict:
    """Counts and disk sizes of the products of one map box (chunks of the box, landmarks, pieces and triples, count
    set, codes)."""
    import glob
    md = MD.get(area)
    t = md.tag(half)
    cl = md.chunk_list(half)
    out = dict(chunks_of_box=len(cl))
    for det in ('harris05_d5k', 'harris05_d5k_ow4', 'harris05_d12k_ow4'):
        fs = [f'{md.bigmap}/{det}/{i}_{j}.npz' for i, j in cl]
        out[f'chunk_files_{det}'] = dict(n=sum(os.path.exists(f) for f in fs), bytes=_du(fs))
    for key, (_, _, mname) in zip(('5k', '12k'), DETS.values()):
        lp = f'{md.pieces}/landmarks_{mname}_{t}.npy'
        row = dict(landmarks=int(np.load(lp, mmap_mode='r').shape[0]) if os.path.exists(lp) else None,
                   landmarks_bytes=_du([lp]))
        for d in sorted(glob.glob(f'{md.pieces}/{mname}_{t}_s5000_m400_*_o200')):
            fs = sorted(glob.glob(f'{d}/[0-9]*.npz'))
            n_tri = 0
            for f in fs:
                with np.load(f) as z:
                    n_tri += int(z['tuples'].shape[0])
            row.update(pieces_dir=d, pieces=len(fs), triples=n_tri, pieces_bytes=_du([d]))
        out[key] = row
    cs = f'{md.g2}/countset_harris05_d12k_ow4_{t}.npz'
    if os.path.exists(cs):
        with np.load(cs) as z:
            out['count_set'] = dict(path=cs, corners=int(z['x'].shape[0]), missing_chunks=int(z['missing']),
                                    bytes=_du([cs]))
    sfx = '' if md.is_amtown else f'_{t}'
    for s in ('h5k', 'h12k', 'h12kbox'):
        p = f'{md.desc}/map/sp50_m32_{s}{sfx}.npy'
        if os.path.exists(p):
            c = np.load(p, mmap_mode='r')
            out[f'codes_{s}'] = dict(path=p, rows=int(c.shape[0]), bytes=_du([p]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default=None)
    ap.add_argument('--half', type=float, default=None)
    ap.add_argument('--hist', nargs='*', default=None, help='area[:half] of every map of the histograms')
    ap.add_argument('--products', action='store_true', help='counts and sizes of the products of the box')
    a = ap.parse_args()
    if a.area and a.products:
        md = MD.get(a.area)
        half = a.half if (a.half or md.box is not None) else 24800.0
        p = products(md, half)
        d = f'{MD.OUT}/maps/{md.name}'
        os.makedirs(d, exist_ok=True)
        json.dump(p, open(f'{d}/products_{md.tag(half)}.json', 'w'), indent=1)
        print(json.dumps(p, indent=1), flush=True)
    elif a.area:
        md = MD.get(a.area)
        half = a.half if (a.half or md.box is not None) else 24800.0
        s, cc = summary(md, half)
        s['figures'] = density_map(md, half, cc)
        d = f'{MD.OUT}/maps/{md.name}'
        os.makedirs(d, exist_ok=True)
        json.dump(s, open(f'{d}/stats_{md.tag(half)}.json', 'w'), indent=1)
        print(json.dumps(s, indent=1), flush=True)
    if a.hist:
        print(histograms(a.hist), flush=True)


if __name__ == '__main__':
    main()
