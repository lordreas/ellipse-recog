"""The one wrong answer of the lifted cap: geometry of the matches at the wrong place and at the true place."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, 'src')
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.eval.runner import load_results
from ellipse_recog.core import decision as D
W = work_root(); R = W / 'runs'
uid = '4f2b5e4efc7b677e'
rid, m = 'scale-k-fw-tri-k-cap4m', 'ours_gpu_tri_k_cap4m'
z = np.load(R / rid / 'debug' / m / f'{uid}.npz', allow_pickle=True)
q = z['q_landmarks'].astype(float)
d = load_results(R / rid); r = d[d['uid'] == uid].iloc[0]
gt = np.asarray(r['gt'], float).reshape(4, 4); est = np.asarray(r['est'], float).reshape(4, 4)
mp = sorted(W.glob('**/freeway/ours-681279b46ff1/landmarks.npz'))[0]
lm = np.load(mp, allow_pickle=True); print(mp, lm.files)
xm = lm['xyz'].astype(float)
tree = cKDTree(xm)
def at(T, name):
    p = q @ T[:3, :3].T + T[:3, 3]
    dd, ii = tree.query(p, distance_upper_bound=0.8)
    ok = np.isfinite(dd)
    dens = np.array([len(x) for x in tree.query_ball_point(T[:3, 3], 80.0)]) if False else len(tree.query_ball_point(T[:3, 3], 80.0))
    print(f'-- {name}: matched {ok.sum()} of {len(q)}; map objects within 80 m of the pose {dens}; matched distance median {np.median(dd[ok]) if ok.any() else np.nan:.2f}')
    return ok, p, dd, ii
ok_e, pe, de, ie = at(est, 'estimated (wrong) pose')
ok_g, pg, dg, ig = at(gt, 'true pose')
print('query objects: range from sensor', np.round(np.percentile(np.linalg.norm(q[:, :2], axis=1), [0, 25, 50, 75, 100]), 1))
# geometry of the matched query objects (query frame): principal directions
for name, ok in [('wrong', ok_e), ('true', ok_g)]:
    if ok.sum() < 3: continue
    x = q[ok, :2]; c = x.mean(0); u, s, vt = np.linalg.svd(x - c)
    print(f'{name}: matched objects in the query frame: centre {np.round(c, 1)}, std along / across principal axis {np.round(s / np.sqrt(len(x)), 1)}, axis {np.round(vt[0], 2)}, z range {np.round([q[ok, 2].min(), q[ok, 2].max()], 1)}')
x = q[:, :2]; c = x.mean(0); u, s, vt = np.linalg.svd(x - c)
print(f'all query objects: std along / across {np.round(s / np.sqrt(len(x)), 1)}, axis {np.round(vt[0], 2)}')
al = (q[:, :2] - c) @ vt[0]; ac = (q[:, :2] - c) @ vt[1]
print('across-coordinate histogram of all query objects (2 m bins):')
h, e = np.histogram(ac, bins=np.arange(np.floor(ac.min()), ac.max() + 2, 2.0))
print(' '.join(f'{a:.0f}:{b}' for a, b in zip(e[:-1], h) if b))
print('across-coordinate histogram of the wrongly matched ones:')
h2, _ = np.histogram(ac[ok_e], bins=e); print(' '.join(f'{a:.0f}:{b}' for a, b in zip(e[:-1], h2) if b))
print('along coordinates of the wrongly matched ones (sorted):', np.round(np.sort(al[ok_e]), 1))
print('spacing along (sorted diffs) of all query objects with across in the densest 2 m bin:')
k = np.argmax(h); sel = (ac >= e[k]) & (ac < e[k + 1]); print(np.round(np.diff(np.sort(al[sel])), 1))
# chance table
ch = np.load(W / 'demos/scale/kernels/chance/freeway-ours-681279b46ff1-r0.8.npz')
tab = dict(key=ch['key'], p=ch['p'], cell=float(ch['cell']), origin=ch['origin'], default=float(ch['default']))
for name, T in [('wrong', est), ('true', gt)]:
    p = D.chance_at(tab, T[:3, 3]); print(f'chance p at the {name} pose: {p:.4f}; expected chance matches {p * len(q):.1f}')
print('p table percentiles', np.round(np.percentile(tab['p'], [50, 90, 99, 100]), 4))
# how far is the query from the map drive, and from map objects
print('nearest map object to the true position', np.round(tree.query(gt[:3, 3])[0], 1), 'm')
# empirical: counts under shifts of the wrong pose along the matched structure's axis (map frame)
ax = est[:2, :2] @ vt[0]
print('counts with the wrong pose shifted along the structure axis (m: count):')
out = []
for sft in np.arange(-60, 61, 2.0):
    T = est.copy(); T[:2, 3] += sft * ax
    p = q @ T[:3, :3].T + T[:3, 3]; dd, _ = tree.query(p, distance_upper_bound=0.8)
    out.append(f'{sft:.0f}:{np.isfinite(dd).sum()}')
print(' '.join(out))
np.savez(Path(sys.argv[1]), q=q, est=est, gt=gt, ok_e=ok_e, ok_g=ok_g, xm_e=xm[np.linalg.norm(xm[:, :2] - est[:2, 3], axis=1) < 120], xm_g=xm[np.linalg.norm(xm[:, :2] - gt[:2, 3], axis=1) < 120])
