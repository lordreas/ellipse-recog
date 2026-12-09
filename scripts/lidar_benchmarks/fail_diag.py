"""Oracle diagnosis of the two false answers of the test runs (docs/map_null.md section 16). Reads the ground truth;
no rule and no value of any method is changed. The block map of the query is built again (U's builder), the query is
run again with the final design (debug output of the engine), and the matched landmarks are found at the wrong and at
the true pose.

  fail_diag.py run --case dcc03|kitti08      GPU: map, query (stored answer reproduced), 50 pose groups, matches
  fail_diag.py report                         neighbours in time, map statistics, figures, diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402
import map_null as M  # noqa: E402

OUT = M.OUT / 'fail_diag'
CASES = {'dcc03': dict(data='mulran', seq='DCC03', frame=2795, method='ours_uf', mode='final', min_views=20,
                       bench='mlc', title='MulRan DCC03 frame 2795, single scan'),
         'kitti08': dict(data='kitti', seq='08', frame=913, method='ours_ufa', mode='final_accrw', min_views=100,
                         bench='klc', title='KITTI 08 frame 913, accumulation')}
R_COUNT = 0.3


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def cmd_run(a):
    import lc as L
    from scipy.spatial import cKDTree
    c = CASES[a.case]
    D = Dm.dataset(c['data'])
    i = c['frame']
    b = i // L.BLOCK
    root = OUT / 'maps' / c['data']
    m = L.unified(c['method'], c['data'])
    OUT.mkdir(parents=True, exist_ok=True)
    wd, nkf = L.block_map(D, root, c['seq'], b, m, [], None, 'ours_u')    # the keyframes of block b (as the run)
    m.load(wd)
    cap = {}
    orig = m.m.localize

    def loc(frame, budget=None):
        est = orig(frame, budget)
        cap['debug'], cap['lm'], cap['T'] = est.debug, m.m.extract(frame), est.T_map_lidar
        cap['views'] = getattr(m.m, 'query_views', None)
        return est
    m.m.localize = loc
    p = D.scan(c['seq'], i)
    acc = None
    if c['method'] == 'ours_ufa':
        acc = L.Accum(m, D, c['seq'], L.odometry(D, L.out_root(c['data']), c['seq']))
    res = {}
    for top in (None, 50):                                     # the run's decision, then the list of 50 scored
        if top:
            m.m.lmrule['top'] = top
        r = acc.query(i, p, D.uid(c['seq'], i)) if acc else m.query(p, D.uid(c['seq'], i))
        d = cap['debug']
        res['top50' if top else 'run'] = dict(
            T=None if r['T'] is None else np.asarray(r['T']).tolist(), lm_score=r['lm_score'], lm_pick=r['lm_pick'],
            lm_margin=r['lm_margin'], lm_t=np.asarray(d.get('lm_t', [])).tolist(),
            group_t=np.asarray(d.get('group_t', [])).tolist(), group_count=np.asarray(d.get('group_count', [])).tolist(),
            group_votes=np.asarray(d.get('group_votes', [])).tolist(), group_yaw=np.asarray(d.get('group_yaw', [])).tolist())
    lm = cap['lm']
    views = cap['views']
    Tg = D.poses(c['seq'])[i]
    z = np.load(wd / 'landmarks.npz')
    kf = z['keyframes'][:, :3, 3]
    out = dict(case=a.case, map=str(wd), map_keyframes=int(nkf), block=int(b), T_true=Tg.tolist(),
               nearest_map_keyframe_m=float(np.min(np.linalg.norm(kf[:, :2] - Tg[:2, 3], axis=1))),
               query_landmarks=int(len(lm.xyz)), query_tag=None if lm.tag is None else np.bincount(lm.tag).tolist(),
               query_views=views, **res)
    tree = cKDTree(z['xyz'])
    x = np.asarray(lm.xyz, np.float64)
    tg = np.zeros(len(x), int) if lm.tag is None else np.asarray(lm.tag, int)
    vid = np.zeros(len(x), int)
    if views:
        for k, (s0, s1) in enumerate(views):
            vid[s0:s1] = k
    for name, T in (('wrong', np.asarray(res['run']['T'])), ('true', Tg)):
        w = x @ T[:3, :3].T + T[:3, 3]
        dist, j = tree.query(w, distance_upper_bound=R_COUNT)
        ok = np.isfinite(dist)
        mt = j[ok]
        xy = w[ok, :2]
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(xy.T)), 0)) if ok.sum() > 2 else [0, 0]
        out[f'match_{name}'] = dict(
            matched=int(ok.sum()), objects=int((ok & (tg == 0)).sum()), corners=int((ok & (tg == 1)).sum()),
            distinct_map_landmarks=int(len(np.unique(mt))), spread_sd_m=[float(ev[-1]), float(ev[0])],
            per_view=np.bincount(vid[ok], minlength=vid.max() + 1).tolist(),
            map_tag=np.bincount(z['tag'][mt].astype(int), minlength=2).tolist() if 'tag' in z.files and len(mt) else None)
        np.save(OUT / f'{a.case}_{name}_world.npy', np.c_[w, tg, ok, vid])
    # map landmarks near the two poses, for the figures
    for name, T in (('wrong', np.asarray(res['run']['T'])), ('true', Tg)):
        sel = np.linalg.norm(z['xyz'][:, :2] - T[:2, 3], axis=1) < 70
        np.save(OUT / f'{a.case}_{name}_map.npy', np.c_[z['xyz'][sel], z['tag'][sel] if 'tag' in z.files else 0])
    # the true place among the pose groups and the scored candidates
    gt = np.asarray(res['top50']['group_t']).reshape(-1, 3)
    dg = np.linalg.norm(gt[:, :2] - Tg[:2, 3], axis=1) if len(gt) else np.array([])
    out['true_group_rank'] = int(np.argmax(dg <= 5.0)) if (dg <= 5.0).any() else None
    out['true_group_count'] = float(np.asarray(res['top50']['group_count'])[out['true_group_rank']]) \
        if out['true_group_rank'] is not None else None
    lt = np.asarray(res['top50']['lm_t']).reshape(-1, 3)
    dl = np.linalg.norm(lt[:, :2] - Tg[:2, 3], axis=1) if len(lt) else np.array([])
    out['true_candidate_rank'] = int(np.argmax(dl <= 5.0)) if (dl <= 5.0).any() else None
    out['true_candidate_test2'] = float(np.asarray(res['top50']['lm_score'])[out['true_candidate_rank']]) \
        if out['true_candidate_rank'] is not None else None
    Tw = np.asarray(res['run']['T'])
    out['wrong_from_true_m'] = float(np.linalg.norm(Tw[:3, 3] - Tg[:3, 3]))
    out['wrong_heading_diff_deg'] = rot_deg(Tg[:3, :3].T @ Tw[:3, :3])
    # nearest map keyframe to the wrong place and its frame
    out['wrong_nearest_map_keyframe_m'] = float(np.min(np.linalg.norm(kf[:, :2] - Tw[:2, 3], axis=1)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.case}.json').write_text(json.dumps(out, indent=1, default=float))
    shutil.rmtree(root, ignore_errors=True)                     # cache: the map is built again when needed
    print(json.dumps({k: v for k, v in out.items() if k not in ('run', 'top50', 'T_true')}, indent=1, default=float))


def neighbours(c):
    """Rows of the stored test runs for the 10 queries before and after: ours single scan, ours accumulation (map
    rules), BEVPlace++ (its threshold)."""
    import u_test_eval as UT
    out = {}
    for meth, mode, mv in (('ours_uf', 'final', None), ('ours_ufa', 'final_accrw', 100)):
        d = M.rule_frame(c['bench'], meth, mode, mv)
        d = d[d['own'] & (d['seq'].astype(str) == c['seq'])].sort_values('frame').reset_index(drop=True)
        k = int(np.flatnonzero(d['frame'].to_numpy() == c['frame'])[0])
        sub = d.iloc[max(0, k - 10):k + 11]
        out[meth] = [dict(frame=int(r['frame']), answered=bool(r['acc']), te=float(r['te']), S=float(r['S']),
                          G=float(r['G']), s=float(r['s']), g=float(r['g'])) for _, r in sub.iterrows()]
    M.set_mode('')
    bv = [x for kind, x in [(None, f) for f in UT.frames(c['bench'], 'bevplace')]]
    import pandas as pd
    d = pd.concat(bv, ignore_index=True)
    d = d[d['own'] & (d['seq'].astype(str) == c['seq'])].sort_values('frame').reset_index(drop=True)
    k = int(np.argmin(np.abs(d['frame'].to_numpy() - c['frame'])))
    sub = d.iloc[max(0, k - 10):k + 11]
    out['bevplace'] = [dict(frame=int(r['frame']), answered=bool(r['acc']), te=float(r['te'])) for _, r in sub.iterrows()]
    return out


def figure(case, name, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q = np.load(OUT / f'{case}_{name}_world.npy')
    mp = np.load(OUT / f'{case}_{name}_map.npy')
    T = q[:, :2].mean(0)
    fig, ax = plt.subplots(figsize=(7, 7))
    for tg, mk, lab in ((0, 'o', 'map objects'), (1, 'x', 'map top-view corners')):
        s = mp[:, 3] == tg
        ax.scatter(mp[s, 0], mp[s, 1], s=10, marker=mk, c='0.65', label=lab, linewidths=0.8)
    for tg, col, lab in ((0, 'tab:blue', 'query objects'), (1, 'tab:orange', 'query top-view corners')):
        s = (q[:, 3] == tg) & (q[:, 4] == 0)
        ax.scatter(q[s, 0], q[s, 1], s=8, c=col, alpha=0.5, label=lab + ', no map landmark within 0.3 m')
        s = (q[:, 3] == tg) & (q[:, 4] == 1)
        ax.scatter(q[s, 0], q[s, 1], s=28, c=col, edgecolors='k', linewidths=0.6, label=lab + ', matched (0.3 m)')
    ax.set_xlim(T[0] - 60, T[0] + 60)
    ax.set_ylim(T[1] - 60, T[1] + 60)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x (m, map frame)')
    ax.set_ylabel('y (m, map frame)')
    ax.legend(loc='lower left', fontsize=7)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def cmd_report(a):
    res = {}
    for case, c in CASES.items():
        r = json.loads((OUT / f'{case}.json').read_text())
        r['neighbours'] = neighbours(c)
        M.set_mode(c['mode'])
        data = c['data']
        key = r['map'].split('/')[-2]
        b = M.bg(data, key)
        tb, tl = M.tail_model(b['best']), M.tail_model(b['lead'])
        r['map_stats'] = dict(key=key, views=int(len(b['best'])), u=tb['u'], sigma=tb['sigma'], m=tb['m'],
                              theta=float(M.level(tb)), lu=tl['u'], lsigma=tl['sigma'], lm=tl['m'],
                              delta=float(M.level(tl)), best_q99=float(np.quantile(b['best'], .99)),
                              best_max=float(b['best'].max()), lead_max=float(b['lead'].max()))
        for name, label in (('wrong', 'answer (wrong place)'), ('true', 'true pose')):
            path = OUT / f'{case}_{name}.png'
            figure(case, name, f"{c['title']}: query landmarks at the {label}", path)
            r[f'figure_{name}'] = str(path)
        res[case] = r
    (OUT / 'diag.json').write_text(json.dumps(res, indent=1, default=float))
    for case, r in res.items():
        print(case, json.dumps({k: v for k, v in r.items() if k not in ('run', 'top50', 'T_true')}, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('run')
    b.add_argument('--case', required=True, choices=tuple(CASES))
    sp.add_parser('report')
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
