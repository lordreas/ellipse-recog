"""Figure: the wrong answer of the lifted cap (FC 4f2b5e4efc7b677e): a band of map objects matches at every shift."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
sys.path.insert(0, 'src')
from ellipse_recog.boreas.paths import work_root
W = work_root()
z = np.load(sys.argv[1])
q, est, gt = z['q'], z['est'], z['gt']
xm = np.load(W / 'maps/freeway/ours-681279b46ff1/landmarks.npz')['xyz'].astype(float)
tree = cKDTree(xm)
def count(T):
    p = q @ T[:3, :3].T + T[:3, 3]
    d, i = tree.query(p, distance_upper_bound=0.8)
    ok = np.isfinite(d)
    return p, ok, len(np.unique(i[ok]))
# direction of the road at each pose: principal axis of the map objects within 80 m
def road_axis(T):
    x = xm[tree.query_ball_point(T[:3, 3], 80.0)][:, :2]
    u, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return vt[0]
INK, MUTED, MAP, HIT, MISS = '#1f2328', '#6b7280', '#b8bcc4', '#1f6feb', '#d1242f'
fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
sh = np.arange(-60, 60.5, 1.0)
curves = {}
for a, T, name in [(ax[0], est, 'Answer (3.2 km from the truth)'), (ax[1], gt, 'True place')]:
    p, ok, c = count(T)
    axis = road_axis(T)
    R = np.array([[axis[0], axis[1]], [-axis[1], axis[0]]])           # rotate the road onto the x axis of the plot
    c0 = T[:2, 3]
    loc = xm[tree.query_ball_point(np.r_[c0, T[2, 3]], 110.0)]
    m2 = (loc[:, :2] - c0) @ R.T
    p2 = (p[:, :2] - c0) @ R.T
    a.scatter(m2[:, 0], m2[:, 1], s=5, c=MAP, linewidths=0, label='map objects')
    a.scatter(p2[~ok, 0], p2[~ok, 1], s=16, facecolors='none', edgecolors=MISS, linewidths=0.9, label=f'query objects without a map object ({(~ok).sum()})')
    a.scatter(p2[ok, 0], p2[ok, 1], s=18, c=HIT, linewidths=0, label=f'query objects with a map object within 0.8 m ({ok.sum()})')
    a.plot(0, 0, marker='+', color=INK, ms=12, mew=1.6)
    a.set_xlim(-100, 100); a.set_ylim(-70, 70); a.set_aspect('equal')
    a.set_title(name, loc='left', fontsize=11, color=INK)
    a.set_xlabel('along the road, m', color=MUTED); a.set_ylabel('across the road, m', color=MUTED)
    a.legend(loc='upper left', bbox_to_anchor=(0.0, -0.16), fontsize=8, frameon=False, handletextpad=0.3)
    cs = []
    for s in sh:
        Ts = T.copy(); Ts[:2, 3] += s * axis
        cs.append(count(Ts)[2])
    curves[name] = np.array(cs)
a = ax[2]
a.plot(sh, curves['Answer (3.2 km from the truth)'], color=MISS, lw=2)
a.plot(sh, curves['True place'], color=HIT, lw=2)
a.axvspan(-5, 5, color='#000000', alpha=0.05, lw=0)
a.text(8, 59, 'pose of the answer, shifted', color=MISS, fontsize=9.5)
a.text(20, 3, 'true pose, shifted', color=HIT, fontsize=9.5)
a.set_xlabel('shift of the pose along the road, m', color=MUTED); a.set_ylabel(f'query objects matched (of {len(q)})', color=MUTED)
a.set_title('Count against a shift of the pose', loc='left', fontsize=11, color=INK)
a.set_ylim(0, 64)
for a in ax:
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    a.tick_params(colors=MUTED, labelsize=8); a.grid(True, color='#e5e7eb', lw=0.6); a.set_axisbelow(True)
fig.suptitle('Freeway, far carriageway, candidate cap 4 million: the one wrong answer. A band of map objects matches at every shift along the road.', x=0.01, ha='left', fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = W / 'demos' / 'vote_study' / 'wrong_cap4m.png'
fig.savefig(out, dpi=140)
print(out, {k: (int(v.max()), int(v[len(v) // 2])) for k, v in curves.items()})
print('true pose curve', curves['True place'][::6])
