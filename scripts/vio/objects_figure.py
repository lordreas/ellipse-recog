"""Figure of one EuRoC object query (item V7): the SAM segments of the last frame of the window with the query
objects, and a top view of the map objects with the query objects at the estimated and the true pose.

Needs the debug file of ``run_engine.py --debug`` (query in the engine frame, estimate, truth, matches) and the
label images of ``objects_extract.py``.

Usage: env -u PYTHONPATH uv run python scripts/vio/objects_figure.py <debug npz> [<debug npz> ...]
Output: data/work/demos/euroc/figures/objects_<query>__<map>.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402


def main():
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        name = Path(path).stem
        seq, t_end = name.split('@')[0], int(name.split('@')[1].split('__')[0])
        L = np.load(E.WORK / 'objects' / f'{seq}_labels.npz')
        k = int(np.searchsorted(L['t_ns'], t_end, side='right')) - 1     # last labelled frame in the window
        lab, R1, P1 = L['labels'][k], L['R1'], L['P1']
        cam = E.camera(seq, 0)
        m0 = cv2.initUndistortRectifyMap(cam['K'], cam['dist'], R1, P1, tuple(cam['size']), cv2.CV_32FC1)
        img = cv2.remap(cv2.imread(str(E.DATA / seq / 'mav0' / 'cam0' / 'data' / f'{L["t_ns"][k]}.png'), 0), *m0,
                        cv2.INTER_LINEAR)
        col = np.random.default_rng(3).integers(60, 255, (256, 3))
        col[0] = 0
        over = (0.55 * np.repeat(img[..., None], 3, 2) + 0.45 * col[lab]).astype(np.uint8)
        over[lab == 0] = np.repeat(img[..., None], 3, 2)[lab == 0]
        # query objects (engine frame) -> body frame at t_end -> frame of the labelled image (final trajectory)
        Tq = z['T_query_to_body']
        xb = z['q_x'] @ Tq[:3, :3].T + Tq[:3, 3]
        ex = E.load_export(seq, 'okvis')
        T_WS_end = E.interp_poses(ex['traj_t'], ex['traj_T'], np.array([t_end]))[0]
        T_WS_k = E.interp_poses(ex['traj_t'], ex['traj_T'], np.array([L['t_ns'][k]]))[0]
        T_CW = E.inv(T_WS_k @ cam['T_SC'])
        xc = E.apply(T_CW @ T_WS_end, xb) @ R1.T
        front = xc[:, 2] > 0.1
        uv = (xc[:, :2] / np.where(front, xc[:, 2], 1)[:, None]) * P1[0, 0] + P1[:2, 2]
        matched = np.zeros(len(xb), bool)
        if len(z['matches']):
            matched[z['matches'][:, 0]] = True
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
        ax[0].imshow(over)
        h, w = lab.shape
        vis = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        for m, c, lbl in ((matched, '#1a9850', 'matched'), (~matched, '#d73027', 'not matched')):
            s = vis & m
            ax[0].scatter(uv[s, 0], uv[s, 1], s=40, c=c, edgecolors='white', linewidths=0.8, label=lbl)
        ax[0].set_xlim(0, w)
        ax[0].set_ylim(h, 0)
        ax[0].axis('off')
        ax[0].set_title(f'{seq}, last frame of the 3 s window: SAM segments and query objects in view', fontsize=9)
        ax[0].legend(loc='lower right', fontsize=8)
        mx = z['map_x']
        est = z['q_x'] @ z['est_R'].T * float(z['est_s']) + z['est_t'] if np.isfinite(z['est_R']).all() else None
        tru = z['q_x'] @ z['true_R'].T + z['true_t'] if np.isfinite(z['true_R']).all() else None
        ax[1].scatter(mx[:, 0], mx[:, 1], s=6, c='#9e9e9e', label=f'map objects ({len(mx)})')
        if tru is not None:
            ax[1].scatter(tru[:, 0], tru[:, 1], s=60, facecolors='none', edgecolors='#2166ac', linewidths=1.2,
                          label='query at the true pose')
        if est is not None:
            ax[1].scatter(est[:, 0], est[:, 1], s=14, c=np.where(matched, '#1a9850', '#d73027'),
                          label='query at the estimate')
        ax[1].set_aspect('equal')
        ax[1].set_xlabel('x [m]')
        ax[1].set_ylabel('y [m]')
        ax[1].legend(loc='best', fontsize=8)
        acc = 'accepted' if bool(z['accepted']) else 'not accepted'
        ax[1].set_title(f'map {str(z["map"])}: {int(z["count"])} of {int(z["n"])} query objects matched, {acc}',
                        fontsize=9)
        fig.tight_layout()
        out = E.WORK / 'figures' / f'objects_{name}.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print('wrote', out)


if __name__ == '__main__':
    main()
