"""Are the EuRoC rooms V1 and V2 the same physical room? Align the two Leica scans (``pointcloud0/data.ply``,
frame G of each room) by a heading grid + gated ICP and report the share of V2 scan points within 5 cm of the
V1 scan, against the same share at the other headings. Writes data/work/demos/euroc/frames/rooms.json with
T_G1_G2 (p_G1 = T p_G2) when the alignment holds.

Then the alignment is refined with the VIO landmarks of all V1 and V2 sequences (gated ICP) and the share of
V2 landmarks within 0.05 / 0.1 / 0.2 m of V1 landmarks is reported against moved copies
(data/work/demos/euroc/frames/rooms_<source>.json).

Usage: env -u PYTHONPATH uv run python scripts/vio/rooms.py --source standin [--skip-scan]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from frames import load_ply  # noqa: E402


def icp(a_tree, a, b, T, radii=(1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.05, 0.05)):
    for r in radii:
        p = E.apply(T, b)
        d, j = a_tree.query(p, distance_upper_bound=r)
        ok = np.isfinite(d)
        if ok.sum() < 100:
            break
        T = E.rigid_fit(b[ok], a[j[ok]])
    return T


def refine_with_landmarks(source: str, T12: np.ndarray, min_obs: int = 5) -> dict:
    """Gated ICP of the V2 landmarks (all V2 sequences, each in G2 by its own fit) onto the V1 landmarks,
    from the scan alignment; then per pair the share within 0.05 / 0.1 / 0.2 m against moved copies."""
    from frames import fit_world, landmarks_G, random_moves, share_within
    L = {}
    for s in [x for x in E.SEQS if x[:2] in ('V1', 'V2')]:
        try:
            ex = E.load_export(s, source)
        except (FileNotFoundError, IndexError, StopIteration):
            continue
        L[s] = landmarks_G(ex, fit_world(ex, s)['T_WG'], min_obs)
    A = np.concatenate([v for k, v in L.items() if k.startswith('V1')])
    B = np.concatenate([v for k, v in L.items() if k.startswith('V2')])
    tree = cKDTree(A)
    T = T12.copy()
    for r in (0.4, 0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.08):
        d, j = tree.query(E.apply(T, B), distance_upper_bound=r)
        ok = np.isfinite(d)
        T = E.rigid_fit(B[ok], A[j[ok]])
    pairs = []
    for a in [k for k in L if k.startswith('V1')]:
        for b in [k for k in L if k.startswith('V2')]:
            Lb = E.apply(T, L[b])
            sh = share_within(L[a], Lb, (0.05, 0.1, 0.2))
            ch = np.array([share_within(L[a], m, (0.05, 0.1, 0.2)) for m in random_moves(Lb, 20)])
            pairs.append(dict(map=a, other=b, share=sh, chance_mean=ch.mean(0).tolist(), chance_max=ch.max(0).tolist()))
            print(f'{b} in {a}: share {np.round(sh, 3).tolist()}, chance {ch.mean(0).round(3).tolist()} max '
                  f'{ch.max(0).round(3).tolist()}', flush=True)
    return dict(T_G1_G2=T.tolist(), move_from_scan_m=float(np.linalg.norm(T[:3, 3] - T12[:3, 3])),
                move_from_scan_deg=E.rot_angle_deg(T[:3, :3].T @ T12[:3, :3]), pairs=pairs)


def room_transform(source: str) -> np.ndarray | None:
    """T_G1_G2 (V2 ground-truth frame into V1's), landmark-refined for this export source, else the scan fit."""
    for f in (E.WORK / 'frames' / f'rooms_{source}.json', E.WORK / 'frames' / 'rooms.json'):
        if f.exists():
            d = json.loads(f.read_text())
            return np.array(d.get('landmarks', d)['T_G1_G2'])
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='standin')
    ap.add_argument('--skip-scan', action='store_true')
    args = ap.parse_args()
    if args.skip_scan and (E.WORK / 'frames' / 'rooms.json').exists():
        T12 = np.array(json.loads((E.WORK / 'frames' / 'rooms.json').read_text())['T_G1_G2'])
    else:
        T12 = np.array(scan_fit()['T_G1_G2'])
    res = refine_with_landmarks(args.source, T12)
    (E.WORK / 'frames' / f'rooms_{args.source}.json').write_text(json.dumps(dict(landmarks=res), indent=1))
    print('landmark refinement moved the scan fit by', round(res['move_from_scan_m'], 3), 'm',
          round(res['move_from_scan_deg'], 2), 'deg')


def scan_fit():
    A = load_ply(E.DATA / 'V1_01_easy' / 'mav0' / 'pointcloud0' / 'data.ply', step=10)
    B = load_ply(E.DATA / 'V2_01_easy' / 'mav0' / 'pointcloud0' / 'data.ply', step=10)
    tree = cKDTree(A)
    rng = np.random.default_rng(0)
    Bs = B[rng.choice(len(B), 20000, replace=False)]
    out = []
    for yaw in np.arange(0, 360, 15):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        T0 = E.se3(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), A.mean(0) - np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ B.mean(0))
        T = icp(tree, A, Bs, T0)
        d, _ = tree.query(E.apply(T, Bs))
        out.append((float((d <= 0.05).mean()), float(np.median(d)), yaw, T))
        print(f'start heading {yaw:5.0f}: within 5 cm {out[-1][0]:.3f}, median {out[-1][1]:.3f} m, '
              f'final heading {np.degrees(np.arctan2(T[1, 0], T[0, 0])):.1f}, t {np.round(T[:3, 3], 3)}', flush=True)
    out.sort(key=lambda r: -r[0])
    best = out[0]
    res = dict(best_within_5cm=best[0], best_median=best[1], T_G1_G2=best[3].tolist(),
               others_within_5cm=[r[0] for r in out[1:]],
               tilt_deg=float(np.degrees(np.arccos(np.clip(best[3][2, 2], -1, 1)))))
    dst = E.WORK / 'frames' / 'rooms.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'others_within_5cm'}, indent=1))
    return res


if __name__ == '__main__':
    main()
