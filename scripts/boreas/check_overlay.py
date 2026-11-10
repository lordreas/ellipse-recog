"""M1 check: project de-skewed LiDAR onto the paired image for slow and fast frames.

Writes side-by-side JPGs (raw scan | de-skewed scan) to WORK_ROOT/checks/overlay/.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from ellipse_recog.boreas.paths import MAP_SEQUENCE, work_root
from ellipse_recog.boreas.sequence import Sequence


def project(points, T_cam_lidar, K, shape):
    pc = points @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    ok = pc[:, 2] > 1.0
    uvw = pc[ok] @ K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    return uv[inside], pc[ok][inside, 2]


def draw(img, uv, depth):
    out = img.copy()
    col = cv2.applyColorMap(np.clip(255 * (1 - np.log(depth) / np.log(80)), 0, 255).astype(np.uint8)[:, None],
                            cv2.COLORMAP_JET)[:, 0]
    for (u, v), c in zip(uv.astype(int)[::2], col[::2]):
        cv2.circle(out, (u, v), 2, tuple(int(x) for x in c), -1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', default=MAP_SEQUENCE)
    ap.add_argument('--n', type=int, default=3)
    args = ap.parse_args()
    seq = Sequence(args.sequence, require_complete=False)
    out = work_root() / 'checks' / 'overlay'
    out.mkdir(parents=True, exist_ok=True)
    speed = seq.lidar.speed
    avail = np.array([seq.pairing[i] >= 0 and seq.has_frame(int(s)) for i, s in enumerate(seq.lidar.stamps)])
    for tag, sel in (('slow', speed < 2), ('fast', speed > 12)):
        idx = np.flatnonzero(sel & avail)
        if not len(idx):
            print(tag, 'no frames on disk yet')
            continue
        for i in idx[np.linspace(0, len(idx) - 1, args.n).astype(int)]:
            stamp = int(seq.lidar.stamps[i])
            rec = seq.record(stamp)
            raw = seq.load_scan_raw(stamp)[:, :3]
            img = cv2.cvtColor(rec.frame.image, cv2.COLOR_RGB2BGR)
            a = draw(img, *project(raw, seq.T_cam_lidar, seq.K, img.shape))
            b = draw(img, *project(rec.frame.points, seq.T_cam_lidar, seq.K, img.shape))
            both = np.concatenate([a, b], axis=1)
            dt = (rec.camera_stamp - stamp) / 1e3
            cv2.putText(both, f'{tag} {speed[i]:.1f} m/s, image-scan {dt:+.0f} ms | left raw, right de-skewed',
                        (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
            path = out / f'{args.sequence}_{tag}_{stamp}.jpg'
            cv2.imwrite(str(path), cv2.resize(both, None, fx=0.4, fy=0.4))
            print(path)


if __name__ == '__main__':
    main()
