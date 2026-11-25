"""Plain example figures of the cross-dataset LiDAR demo (one heading, axis labels, a legend; no other text): the joint
map `all5bu` of five LiDAR datasets (docs/cross_dataset.md) and one lookup per dataset.

    # 1. the method on the chosen queries (GPU; the cached joint map, the reference run's config)
    OMP_NUM_THREADS=1 scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \\
        scripts/cross/example_figs.py lookup
    # 2. the figures and the data file of the banner (processor only)
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/cross/example_figs.py figs

Queries: one found query per dataset of the reference run `ref2-cross-all5bu` (method `ours_gpu_tri_comb`): the found
query with the median top count (Glen Shields: test split; freeway: sets other than FN, answered in the freeway map).
The failure: the Christ Church hall query that the quad reference `v3_quat_nb_q8` answers in Venman. ``lookup`` runs the
method of the run on these queries alone (the query landmarks only, as ``cross.py run``) to get what the result rows do
not store: the matched query landmarks of the answer. It checks that the answer equals the stored one. Ground truth is
used only to choose the queries, to mark the true pose and to print the error.

Output in data/work/demos/cross/fig/example/: cross_1_map.png, cross_lookup_<name>.png, banner_example.npz (Glen
Shields; positions in metres in the joint frame, query in the sensor frame: x forward, y left), lookups/<name>.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'cross'))
from ellipse_recog.cross import data as D  # noqa: E402
from ellipse_recog.cross import joint as J  # noqa: E402
from ellipse_recog.viz.style import MPL  # noqa: E402

MAP = 'joint:all5bu'
RUN = D.RUNS / 'ref2-cross-all5bu'
FIG = D.CROSS / 'fig' / 'example'
LOOK = FIG / 'lookups'
TRI, QUAD = 'ours_gpu_tri_comb', 'v3_quat_nb_q8'
# dataset (part member of the joint map) -> legend name, colour (none of the role colours of viz/style.py)
DS = {'gs': ('Boreas Glen Shields', '#CC79A7'), 'fw': ('Boreas freeway', '#999933'),
      'cc': ('Oxford Spires Christ Church', '#882255'), 'venman': ('Wild-Places Venman', '#117733'),
      'd2': ('DigiForests D2', '#44AA99')}
SHORT = {'gs': 'Glen Shields', 'fw': 'freeway', 'cc': 'Christ Church', 'venman': 'Venman', 'd2': 'DigiForests D2'}
DRAW = ('fw', 'gs', 'cc', 'venman', 'd2')  # drawing order: Glen Shields over the freeway where both maps hold a road
# example name -> pack, method, rule
EXAMPLES = {
    'glen_shields': ('gs-test', TRI, lambda r: r['cls'] == 'found' and r['ans_part'] == 'gs'),
    'freeway': ('fw', TRI, lambda r: r['cls'] == 'found' and r['set'] != 'FN' and r['ans_part'] == 'fw'),
    'venman': ('venman', TRI, lambda r: r['cls'] == 'found'),
    'd2': ('d2', TRI, lambda r: r['cls'] == 'found'),
    'wrong_dataset': ('cc', QUAD, lambda r: r['cls'] == 'wrong' and r['ans_part'] != r['dataset']),
}
BANNER = 'glen_shields'
SAMPLE, FLOOR = 60000, 3000            # banner: map landmarks at most, and at least per dataset (all if fewer)


def rows_of(pack: str, method: str) -> list[dict]:
    return [json.loads(s) for s in (RUN / 'results' / pack / f'{method}.jsonl').read_text().splitlines() if s.strip()]


def pick(name: str) -> dict:
    """The stored result row of the example: the found query with the median top count (ties by uid)."""
    pack, method, rule = EXAMPLES[name]
    rows = sorted((r for r in rows_of(pack, method) if rule(r)), key=lambda r: (r['top_count'], r['uid']))
    return rows[len(rows) // 2]


def yaw(R) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def block(R) -> np.ndarray:
    L = np.eye(4)
    L[:3, :3] = R
    return L


# ---- 1. the method on the chosen queries (GPU) ----------------------------------------------------------------------
def cmd_lookup(a):
    import torch
    import cross as CR
    from ellipse_recog.api import make_method
    from ellipse_recog.landmarks.base import Landmarks
    LOOK.mkdir(parents=True, exist_ok=True)
    cfg = CR.methods_config()
    wd = CR.map_dir(MAP)
    regions = J.Regions(wd)
    man = json.loads((RUN / 'manifest.json').read_text())
    todo = [n for n in (a.names or EXAMPLES) if a.force or not (LOOK / f'{n}.npz').exists()]
    for method in (TRI, QUAD):
        names = [n for n in todo if EXAMPLES[n][1] == method]
        if not names:
            continue
        p = json.loads(json.dumps(cfg[method]))
        p['gpu']['gpu_memory_gb'] = float(a.gpu_gb)
        m = make_method(p.pop('method'), p)
        m.name = method
        m.load_map(wd)
        ref_cfg = man['methods'][method]['config']                   # the method's values in the run
        now = json.loads(json.dumps(m.config(), default=str))
        diff = sorted(k for k in set(ref_cfg) | set(now) if k != 'gpu' and ref_cfg.get(k) != now.get(k))
        gdiff = sorted(k for k in set(ref_cfg['gpu']) | set(now['gpu'])
                       if k != 'gpu_memory_gb' and ref_cfg['gpu'].get(k) != now['gpu'].get(k))
        print(f'{method}: map loaded; config against the run {RUN.name}: differs in {diff + gdiff or "nothing"}')
        provider = {}
        m.extract = lambda frame: provider[frame.uid]          # the query landmarks only; no ground truth
        for name in names:
            row = pick(name)
            pack = EXAMPLES[name][0]
            P = D.Pack.load(pack)
            i = int(np.flatnonzero(P.uid == row['uid'])[0])
            x = P.landmarks(i)
            provider[row['uid']] = Landmarks(x, np.ones(len(x), np.float32), np.zeros(len(x), np.float32), {},
                                             'objects')
            est = m.localize(CR._frame(row['uid']), None)
            torch.cuda.synchronize()
            dbg = est.debug
            L = block(P.R_in[i])
            T_in = np.asarray(est.T_map_lidar, np.float64)                 # input frame -> joint map
            T_sensor = T_in @ L
            d_ref = np.abs(T_sensor - np.asarray(row['est']).reshape(4, 4)).max()
            G = regions.G(D.DATASETS[pack].map)
            Tg = G @ P.T_gt[i]                                             # truth, sensor -> joint map (evaluation)
            cls, te, re = CR.classify(T_sensor, Tg)
            hit = np.asarray(dbg['q_inlier'], bool)
            np.savez(LOOK / f'{name}.npz', uid=row['uid'], pack=pack, method=method, set=row['set'], x=x,
                     R_in=P.R_in[i], hit=hit, T_in=T_in, T_true_in=Tg @ L.T, te=te, re=re, cls=cls,
                     group_t=np.asarray(dbg['group_t'], np.float64), group_count=np.asarray(dbg['group_count']),
                     group_yaw=np.asarray(dbg['group_yaw']), group_votes=np.asarray(dbg['group_votes']),
                     ans_part=regions.of(T_in[:3, 3])[0], true_part=D.DATASETS[pack].map, d_ref=d_ref)
            print(f'{name}: {pack} {row["uid"]} set {row["set"]}: {cls}, {te:.3f} m, {re:.3f} deg, answer in '
                  f'{regions.of(T_in[:3, 3])[0]}; {int(hit.sum())} of {len(x)} matched (stored top count '
                  f'{row["top_count"]}); largest difference to the stored answer {d_ref:.1e}', flush=True)
            provider.pop(row['uid'], None)
        del m
        torch.cuda.empty_cache()


# ---- 2. figures -----------------------------------------------------------------------------------------------------
def below(ax, ncol=2, y=-0.13, **kw):
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8, frameon=False, **kw)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', FIG / name)


def joint_map():
    """Joint map objects (x, y) and the dataset index of each (order of DS)."""
    from ellipse_recog.landmarks.map import LandmarkMap
    wd = D.JOINT_MAPS / MAP.split(':', 1)[1]
    xy = LandmarkMap.load(wd / 'landmarks.npz').xyz[:, :2]
    ds = np.full(len(xy), -1, np.int64)
    names = list(DS)
    km = {}
    for p in J.placement(wd)['parts']:
        for mb in p.get('members') or [dict(name=p['name'], objects=[0, p['objects'][1] - p['objects'][0]],
                                            km=p['km'])]:
            a0 = p['objects'][0] + mb['objects'][0]
            ds[a0:p['objects'][0] + mb['objects'][1]] = names.index(mb['name'])
            km[mb['name']] = mb['km']
    assert (ds >= 0).all()
    return xy, ds, km, J.placement(wd)


def sample(ds, seed=20261125):
    """Indices of a subsample of the map: every dataset keeps max(FLOOR, its share of SAMPLE) objects (all if fewer);
    the largest dataset fills up to SAMPLE."""
    rng = np.random.default_rng(seed)
    n = np.bincount(ds, minlength=len(DS))
    k = np.minimum(n, np.maximum(FLOOR, np.round(SAMPLE * n / n.sum()).astype(int)))
    big = int(np.argmax(n))
    k[big] = SAMPLE - (k.sum() - k[big])
    idx = [np.sort(rng.choice(np.flatnonzero(ds == d), k[d], replace=False)) for d in range(len(DS))]
    return np.concatenate(idx)


def draw_datasets(ax, xy, ds, km=None, s=0.4, scale=1.0):
    """Map objects in the colour of their dataset (order DRAW), legend entries in the order of DS."""
    names = list(DS)
    for key in DRAW:
        sel = ds == names.index(key)
        ax.scatter(xy[sel, 0] / scale, xy[sel, 1] / scale, s=s, c=DS[key][1], lw=0, rasterized=True)
    for d, (key, (label, col)) in enumerate(DS.items()):
        lab = label if km is None else f'{label} ({km[key]:.2f} km, {int((ds == d).sum()):,} landmarks)'
        ax.plot([], [], 'o', ms=5, c=col, ls='none', label=lab)


def fig_map(xy, ds, km, info):
    names = list(DS)
    fig = plt.figure(figsize=(15, 8.1))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.86, 1.0])
    ax = fig.add_subplot(gs[0, :])
    draw_datasets(ax, xy, ds, km, s=0.6, scale=1000.0)
    ax.set_aspect('equal')
    ax.set_xlabel('joint map: x (km); the datasets are placed side by side, 5 km apart, each turned by its own '
                  'random yaw')
    ax.set_ylabel('y (km)')
    lo, hi = np.array(info['box'][0][:2]) / 1000, np.array(info['box'][1][:2]) / 1000
    ax.set_xlim(lo[0] - 1.0, hi[0] + 1.0)
    ax.set_ylim(lo[1] - 1.0, hi[1] + 1.0)
    below(ax, ncol=3, y=-0.22)
    # one zoom per part: the Glen Shields area of the Boreas part and the three small datasets
    for k, key in enumerate(('gs', 'cc', 'venman', 'd2')):
        a2 = fig.add_subplot(gs[1, k])
        d = names.index(key)
        sel = ds == d
        c = 0.5 * (xy[sel].min(0) + xy[sel].max(0))
        half = 0.5 * np.ptp(xy[sel], 0).max() * 1.06
        win = (np.abs(xy[:, 0] - c[0]) < half) & (np.abs(xy[:, 1] - c[1]) < half)
        s = 0.25 if key == 'gs' else 1.2
        for dd in sorted(np.unique(ds[win]), key=lambda v: v == d):      # the part's own dataset on top
            w = win & (ds == dd)
            a2.scatter(xy[w, 0] - c[0], xy[w, 1] - c[1], s=s, c=DS[names[dd]][1], lw=0, rasterized=True)
        a2.set_xlim(-half, half)
        a2.set_ylim(-half, half)
        a2.set_aspect('equal')
        a2.set_xlabel('Glen Shields area of the Boreas part: x (m)' if key == 'gs' else f'{SHORT[key]} part: x (m)')
        if k == 0:
            a2.set_ylabel('y (m)')
    fig.suptitle(f'One joint map of five LiDAR datasets: {info["km"]:.1f} km of map drives, {len(xy):,} landmarks')
    save(fig, 'cross_1_map.png')


def lookup_data(name, xy, ds):
    z = np.load(LOOK / f'{name}.npz')
    x = z['x'].astype(np.float64)
    T, Tt = z['T_in'], z['T_true_in']
    p = (x @ T[:3, :3].T + T[:3, 3])[:, :2]
    t_est, t_true = T[:2, 3], Tt[:2, 3]
    # window of panel (b): a square around the placed query and the answered position (2% of the query landmarks
    # farthest from the answer may lie outside), a margin of 6 m
    r = np.linalg.norm(p - t_est, axis=1)
    pts = np.vstack([p[r <= np.percentile(r, 98)], t_est])
    c = 0.5 * (pts.min(0) + pts.max(0))
    half = float(min(110.0, 5.0 * math.ceil((0.5 * np.ptp(pts, 0).max() + 6.0) / 5.0)))
    win = np.array([c[0] - half, c[0] + half, c[1] - half, c[1] + half])
    inw = (xy[:, 0] > win[0]) & (xy[:, 0] < win[1]) & (xy[:, 1] > win[2]) & (xy[:, 1] < win[3])
    g = np.asarray(z['group_count']) > 0
    return dict(z=z, q=x[:, :2], hit=z['hit'], p=p, t_est=t_est, head_est=yaw(T[:3, :3]), t_true=t_true,
                head_true=yaw(Tt[:3, :3]), window=win, half=half, map_xy=xy[inw],
                groups_xy=np.asarray(z['group_t'])[g, :2], groups_w=np.asarray(z['group_count'])[g])


def pose_marker(ax, t, head, colour, label, filled=True, ms=13, z=8):
    """A triangle at the position, pointing along the sensor's forward axis."""
    kw = dict(mfc=colour, mec='white', mew=1.0) if filled else dict(mfc='none', mec=colour, mew=2.2)
    ax.plot(*t, marker=(3, 0, math.degrees(head) - 90.0), ms=ms, ls='none', label=label, zorder=z, **kw)


def fig_lookup(name, L, xy, ds, info, sub):
    z = L['z']
    pack, method = str(z['pack']), str(z['method'])
    n, nh = len(L['q']), int(L['hit'].sum())
    hit = L['hit']
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18.5, 5.5), gridspec_kw=dict(width_ratios=[1, 1, 1.9]))
    # (a) the query in its frame
    q = L['q']
    a1.plot(q[hit, 0], q[hit, 1], 'o', ms=5, mfc=MPL['matched'], mec='white', mew=0.5, ls='none',
            label=f'query landmarks, matched ({nh})')
    a1.plot(q[~hit, 0], q[~hit, 1], 'X', ms=6, mfc=MPL['unmatched'], mec='white', mew=0.5, ls='none',
            label=f'query landmarks, not matched ({n - nh})')
    pose_marker(a1, (0.0, 0.0), 0.0, '#333333', 'sensor')
    a1.set_aspect('equal')
    lim = 1.06 * np.abs(q).max()
    a1.set_xlim(-lim, lim)
    a1.set_ylim(-lim, lim)
    a1.set_xlabel('query: forward x (m)' + ('' if np.allclose(z['R_in'], np.eye(3)) else ', levelled frame'))
    a1.set_ylabel('left y (m)')
    below(a1, ncol=1)
    # (b) the joint map around the answer, the query placed by the answered pose; axes relative to the answered position
    c = L['t_est']
    m = L['map_xy'] - c
    p = L['p'] - c
    w = L['window'] - np.repeat(c, 2)
    a2.plot(m[:, 0], m[:, 1], 'o', ms=2.6, mfc=MPL['map'], mec='none', ls='none', label='map landmarks')
    a2.plot(p[hit, 0], p[hit, 1], 'o', ms=5, mfc=MPL['matched'], mec='white', mew=0.5, ls='none',
            label='query, matched')
    a2.plot(p[~hit, 0], p[~hit, 1], 'X', ms=6, mfc=MPL['unmatched'], mec='white', mew=0.5, ls='none',
            label='query, not matched')
    tt = L['t_true'] - c
    far = not (w[0] < tt[0] < w[1] and w[2] < tt[1] < w[3])
    if far:                                   # the truth lies outside the window: legend entry only
        a2.plot([], [], marker='^', ms=11, mfc='none', mec=MPL['truth'], mew=2.2, ls='none',
                label=f'true pose ({np.linalg.norm(tt) / 1000:.1f} km away, outside this window)')
    else:
        pose_marker(a2, tt, L['head_true'], MPL['truth'], 'true pose', filled=False, ms=21, z=8)
    pose_marker(a2, (0.0, 0.0), L['head_est'], MPL['estimate'], 'answered pose', ms=15, z=9)
    a2.set_xlim(w[0], w[1])
    a2.set_ylim(w[2], w[3])
    a2.set_aspect('equal')
    a2.set_xlabel(f'joint map near the answer (in the {SHORT[str(z["ans_part"])]} map): x from the answer (m)')
    a2.set_ylabel('y from the answer (m)')
    below(a2, ncol=1 if far else 2)
    # (c) the whole joint map, the vote groups of this query, the answer and the truth
    draw_datasets(a3, xy[sub], ds[sub], s=0.3, scale=1000.0)
    gw = L['groups_w']
    a3.scatter(L['groups_xy'][:, 0] / 1000, L['groups_xy'][:, 1] / 1000, s=30 + 470 * gw / gw.max(),
               facecolors='none', edgecolors='#222222', lw=1.2, zorder=6)
    a3.scatter([], [], s=120, facecolors='none', edgecolors='#222222', lw=1.2,
               label=f'vote groups of this query ({len(gw)}; size: count, largest {int(gw.max())})')
    a3.plot(*(L['t_true'] / 1000), 'o', ms=16, mfc='none', mec=MPL['truth'], mew=2.4, ls='none', zorder=7,
            label='true place')
    a3.plot(*(L['t_est'] / 1000), '*', ms=15, mfc=MPL['estimate'], mec='#333333', mew=0.7, ls='none', zorder=8,
            label='answered place')
    lo, hi = np.array(info['box'][0][:2]) / 1000, np.array(info['box'][1][:2]) / 1000
    a3.set_xlim(lo[0] - 1.5, hi[0] + 1.5)
    a3.set_ylim(lo[1] - 1.5, hi[1] + 1.5)
    a3.set_aspect('equal')
    a3.set_xlabel('whole joint map: x (km); datasets side by side, 5 km apart')
    a3.set_ylabel('y (km)')
    below(a3, ncol=3, y=-0.3)
    ds_name = SHORT[D.DATASETS[pack].map]
    kind = 'triples' if method == TRI else 'quads'
    if str(z['cls']) == 'found':
        title = (f'One {ds_name} scan in the 65 km joint map ({kind}): found, {float(z["te"]):.2f} m and '
                 f'{float(z["re"]):.2f} deg from the truth')
    else:
        title = (f'The one answer in another dataset: a {ds_name} hall scan answered in Venman ({kind}), '
                 f'{float(z["te"]) / 1000:.1f} km from the truth')
    fig.suptitle(title)
    save(fig, f'cross_lookup_{name}.png')


def cmd_figs(a):
    xy, ds, km, info = joint_map()
    sub = sample(ds)
    fig_map(xy, ds, km, info)
    for name in EXAMPLES:
        if not (LOOK / f'{name}.npz').exists():
            print(f'{name}: no lookup file; run "example_figs.py lookup" first')
            continue
        L = lookup_data(name, xy, ds)
        z = L['z']
        print(f'{name}: {z["pack"]} {z["uid"]} set {z["set"]} ({z["method"]}): {z["cls"]}, {float(z["te"]):.3f} m, '
              f'{float(z["re"]):.3f} deg; {int(L["hit"].sum())} of {len(L["q"])} matched; '
              f'groups {L["groups_w"].tolist()}')
        fig_lookup(name, L, xy, ds, info, sub)
        if name == BANNER:
            np.savez(FIG / 'banner_example.npz', q=L['q'], hit=L['hit'], map_xy=L['map_xy'], p=L['p'],
                     t_est=L['t_est'], head_est=np.float64(L['head_est']), t_true=L['t_true'],
                     head_true=np.float64(L['head_true']), window=L['window'], all_xy=xy[sub],
                     all_ds=ds[sub].astype(np.int64), ds_names=np.array([v[0] for v in DS.values()]),
                     groups_xy=L['groups_xy'], groups_w=L['groups_w'].astype(np.float64))
            print('wrote', FIG / 'banner_example.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['lookup', 'figs'])
    ap.add_argument('--names', nargs='*', help='lookup: these examples only')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    a = ap.parse_args()
    {'lookup': cmd_lookup, 'figs': cmd_figs}[a.cmd](a)


if __name__ == '__main__':
    main()
