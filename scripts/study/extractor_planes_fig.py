"""Figures of example scans for docs/extractor_planes.md: large planes, removed points, clusters, corners, lines.

  env -u PYTHONPATH uv run python scripts/study/extractor_planes_fig.py --dataset spires --uid <uid> --out name.png

Left: top view. Right: side view of a slab |y| < ``--slab`` m (a cross-section). The scan is drawn turned by the
ground-truth rotation (display only, so that 'up' is up); the extractors run on the scan frame. Corners of both
variants (support 0.8 m: stars; 1.6 m: diamonds). Output: data/work/demos/extractors/figures/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
sys.path.insert(0, str(REPO / 'src'))
import extractor_planes as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['gs', 'spires', 'spires_sub'])
    ap.add_argument('--uid', required=True)
    ap.add_argument('--half', type=float, default=40.0, help='half width of the top view, m')
    ap.add_argument('--slab', type=float, default=4.0, help='half width of the slab of the side view, m')
    ap.add_argument('--zlim', type=float, nargs=2, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ellipse_recog.landmarks.planes import find_planes
    M, Q = E.items(a.dataset)
    rows = Q[Q['uid'] == a.uid] if (Q['uid'] == a.uid).any() else M[M['uid'] == a.uid]
    row = rows.iloc[0].to_dict()
    pts, T, up = E.load(a.dataset, row)
    pc, co = E._extractors(a.dataset)
    co16 = E._extractors(a.dataset, relaxed=True)[1]
    ps = find_planes(pts, pc.params)
    lmc, _, members = pc.run(pts, ps)
    xs = co.run(pts, ps)[2][0]
    xs16, lines = co16.run(pts, ps)[2][0], co.run(pts, ps)[2][4]
    if up is not None:
        ref = E.objects_levelled(pts, E.level_rotation(up))[0]
    else:
        from ellipse_recog.landmarks.base import Landmarks
        ref = Landmarks.load(E.work_root() / 'landmarks' / E.GS_REF_CACHE / a.uid[:2] / f'{a.uid}.npz').xyz
    R = T[:3, :3]

    def turn(x):
        return np.asarray(x, np.float64).reshape(-1, 3) @ R.T

    v, cx, ck, ck16, ro = turn(ps.v), turn(lmc.xyz), turn(xs), turn(xs16), turn(ref)
    ln = lines @ R.T if len(lines) else lines
    fig, axes = plt.subplots(1, 2, figsize=(20, 9.5), gridspec_kw=dict(width_ratios=[1, 1.3]))
    h = a.half
    zl = a.zlim or (v[:, 2].min() - 0.5, min(v[:, 2].max(), v[:, 2].min() + 25) + 0.5)
    for ax, side in zip(axes, (False, True)):
        i0, i1 = (0, 2) if side else (0, 1)
        sel = (np.abs(v[:, 0]) < h) & (np.abs(v[:, 1]) < h)

        def win(x):
            ok = (np.abs(x[:, 0]) < h) & (np.abs(x[:, 1]) < h)
            return ok & (np.abs(x[:, 1]) < a.slab) if side else ok

        if side:
            sel &= np.abs(v[:, 1]) < a.slab
        s0 = 1.5 if side else 0.5
        rest = sel & ~ps.removed
        ax.scatter(v[rest, i0], v[rest, i1], s=s0, c='0.5', lw=0, label='kept')
        rem = sel & ps.removed & (ps.plane < 0)
        ax.scatter(v[rem, i0], v[rem, i1], s=s0, c='0.82', lw=0, label='removed: on or near a large surface')
        on = sel & (ps.plane >= 0)
        ax.scatter(v[on, i0], v[on, i1], s=2 * s0, c=ps.plane[on] % 20, cmap='tab20', lw=0)
        cl = sel & (members >= 0)
        ax.scatter(v[cl, i0], v[cl, i1], s=2 * s0, c='k', lw=0, label='points of kept clusters')
        w = win(cx)
        ax.scatter(cx[w, i0], cx[w, i1], s=22, marker='x', c='r', lw=1.1, label=f'cluster landmarks ({len(cx)})')
        w = win(ro)
        ax.scatter(ro[w, i0], ro[w, i1], s=34, marker='o', facecolors='none', edgecolors='tab:green', lw=1.0,
                   label=f"today's objects ({len(ro)})")
        for seg in ln:
            if side and np.abs(seg[:, 1]).min() > a.slab:
                continue
            ax.plot(seg[:, i0], seg[:, i1], '-', c='tab:blue', lw=1.8)
        w = win(ck16)
        ax.scatter(ck16[w, i0], ck16[w, i1], s=90, marker='D', facecolors='none', edgecolors='m', lw=1.4,
                   label=f'corners, support 1.6 m ({len(ck16)})', zorder=5)
        w = win(ck)
        ax.scatter(ck[w, i0], ck[w, i1], s=160, marker='*', c='m', edgecolors='k', lw=0.5,
                   label=f'corners, support 0.8 m ({len(ck)})', zorder=6)
        ax.set_xlim(-h, h)
        ax.set_ylim(*(zl if side else (-h, h)))
        ax.set_aspect('equal')
        ax.set_title(f'side view of the slab |y| < {a.slab:g} m' if side else 'top view')
        ax.set_xlabel('x, m (scan turned by the true rotation; display only)')
    axes[0].plot([], [], '-', c='tab:blue', label=f'lines of two planes ({len(ln)})')
    axes[0].legend(loc='lower left', fontsize=8, markerscale=1.5, framealpha=0.9)
    fig.suptitle(f"{a.dataset} {row['set']} {a.uid} ({row['sequence']}): {len(ps.plane_n)} large planes (colours), "
                 f"{100 * ps.removed.mean():.0f}% of {len(ps.v)} voxels removed")
    plt.tight_layout()
    out = E.OUT / 'figures' / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=80)
    print(out)


if __name__ == '__main__':
    main()
