"""False-answer audit (docs/fp_audit.md): the false answers of the Boreas Road Trip development routes (city route
Glen Shields and the short road) run again with diagnosis output, beside a sample of right answers.

  rt_diag.py run       GPU: every case again (stored answer checked), five candidates, matched landmarks by kind
  rt_diag.py figures   top views (map landmarks and query landmarks at the answered pose) to docs/figures/fp_audit/

Single scan: the map and query code of scripts/farm_check/rt.py. Accumulated query: the code of the overnight chain
(branch next/boreas-night, scripts/boreas/rt_night.py, imported read-only from its worktree). The ground truth is
read for the evaluation (labels, the true place) only; the query call gets the scan alone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'farm_check'))
import rt as RT  # noqa: E402  (adds lidar_benchmarks and kitti_baselines to the path)
import fp_frames as F  # noqa: E402

NIGHT = next(p for p in (HERE.parents[1] / 'scripts' / 'boreas', Path('/home/leonard/git/ellipse-recog/.claude/worktrees/boreas-night/scripts/boreas'))
             if (p / 'rt_night.py').exists())   # rt_night.py on devel, else the old boreas-night worktree
OUT = F.OUT / 'rt_diag'
FIG = Path('/home/leonard/git/ellipse-recog/docs/figures/fp_audit')
R_COUNT = 0.3          # radius of the count check (m)
N_REF = 120            # right answers per row for the comparison


def cases():
    f = F.load()
    f = f[f['set'].isin(['rt_glen', 'rt_short'])]
    out = []
    for _, r in f[f['lab'] == 'wrong'].iterrows():
        out.append(dict(kind='wrong', set=r['set'], row=r['row'], seq=r['seq'], frame=int(r['frame']),
                        stamp=int(r['stamp']), mkey=r['mkey']))
    rng = np.random.default_rng(0)
    for row in ('ours_uf', 'ours_ufa'):
        g = f[(f['row'] == row) & (f['lab'] == 'found') & (f['set'] == 'rt_glen')]
        for _, r in g.iloc[rng.choice(len(g), N_REF, replace=False)].iterrows():
            out.append(dict(kind='found', set=r['set'], row=r['row'], seq=r['seq'], frame=int(r['frame']),
                            stamp=int(r['stamp']), mkey=r['mkey']))
    return out


def _matches(z, tree, x, tag, T, vid=None):
    w = x @ T[:3, :3].T + T[:3, 3]
    d, j = tree.query(w, distance_upper_bound=R_COUNT)
    ok = np.isfinite(d)
    xy = w[ok, :2]
    ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(xy.T)), 0)) if ok.sum() > 2 else [0.0, 0.0]
    return w, ok, dict(matched=int(ok.sum()), objects=int((ok & (tag == 0)).sum()), corners=int((ok & (tag == 1)).sum()),
                       q_objects=int((tag == 0).sum()), q_corners=int((tag == 1).sum()),
                       distinct=int(len(np.unique(j[ok]))), spread_sd_m=[float(ev[-1]), float(ev[0])],
                       per_view=None if vid is None else np.bincount(vid[ok], minlength=int(vid.max()) + 1).tolist())


def cmd_run(a):
    import lc as L
    from scipy.spatial import cKDTree
    OUT.mkdir(parents=True, exist_ok=True)
    cs = cases()
    if a.only:
        cs = [c for c in cs if c['kind'] == a.only]
    sys.path.insert(0, str(NIGHT))
    import rt_night as N                                  # read-only import; RT.Drive becomes its ListedDrive
    lcm = N.method()
    cap = {}
    orig = lcm.m.localize

    def loc(frame, budget=None):
        est = orig(frame, budget)
        cap['debug'], cap['lm'] = est.debug, lcm.m.extract(frame)
        cap['views'] = getattr(lcm.m, 'query_views', None)
        return est
    lcm.m.localize = loc
    res = []
    loaded = None
    for c in cs:
        R = {'rt_glen_map': 'glen', 'rt_short_map': 'short'}[c['mkey']]
        if loaded != c['mkey']:
            DM, P, wd = N._map_drive(N.routes()[R])
            lcm.load(wd)
            z = np.load(wd / 'landmarks.npz')
            tree = cKDTree(z['xyz'])
            kxy = P[:, :2, 3]
            loaded = c['mkey']
        acc = c['row'] == 'ours_ufa'
        if acc:
            D = N.FullDrive(c['seq'])
            i = D.pos[c['stamp']]
            rel = np.load(N.odo_file(c['seq']))
            q = L.Accum(lcm, N.CachedViews(D, lcm.m.extract), None, rel)
            run = lambda: q.query(int(i), D.scan(None, i), D.uid(None, i))      # noqa: E731
        else:
            D = RT.Drive(c['seq'], RT.selection(c['seq'], RT.Q_STEP))
            i = int(np.flatnonzero(D.stamps == c['stamp'])[0])
            run = lambda: RT.query(lcm, D.uid(None, i), D.scan(None, i))        # noqa: E731
        out = dict(c)
        top0 = lcm.m.lmrule['top']
        for top in (None, 50):
            if top:
                lcm.m.lmrule['top'] = 50
            try:
                r = run()
            finally:
                lcm.m.lmrule['top'] = top0
            d = cap['debug']
            out['top50' if top else 'run'] = dict(
                T=None if r['T'] is None else np.asarray(r['T']).tolist(), lm_score=r['lm_score'], lm_pick=r['lm_pick'],
                lm_margin=r['lm_margin'], lm_t=np.asarray(d.get('lm_t', np.zeros((0, 3)))).reshape(-1, 3).tolist(),
                lm_order=np.asarray(d.get('lm_order', [])).tolist(),
                group_votes=np.asarray(d.get('group_votes', [])).tolist()[:50],
                group_count=np.asarray(d.get('group_count', [])).tolist()[:50],
                group_t=np.asarray(d.get('group_t', [])).reshape(-1, 3)[:50].tolist(),
                vote_total=float(d.get('vote_total', np.nan)))
        Tg = D.S.gt_T_map_lidar(int(c['stamp']))          # evaluation only
        lm = cap['lm']
        x = np.asarray(lm.xyz, np.float64)
        tag = np.zeros(len(x), int) if lm.tag is None else np.asarray(lm.tag, int)
        views = cap['views'] if acc else None
        vid = None
        if views:
            vid = np.zeros(len(x), int)
            for k, (s0, s1) in enumerate(views):
                vid[s0:s1] = k
        T = np.asarray(out['run']['T'])
        out['T_true'] = Tg.tolist()
        out['nearest_map_kf_m'] = float(np.min(np.hypot(*(kxy - Tg[:2, 3]).T)))
        out['answer_nearest_map_kf_m'] = float(np.min(np.hypot(*(kxy - T[:2, 3]).T)))
        out['te'] = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
        for name, TT in (('answer', T), ('true', Tg)):
            w, ok, m = _matches(z, tree, x, tag, TT, vid)
            out[f'match_{name}'] = m
            if c['kind'] == 'wrong':
                tagname = f"{c['row']}_{c['seq']}_{c['frame']}_{name}"
                np.save(OUT / f'{tagname}_q.npy', np.c_[w, tag, ok])
                sel = np.hypot(*(z['xyz'][:, :2] - TT[:2, 3]).T) < 80
                np.save(OUT / f'{tagname}_m.npy', np.c_[z['xyz'][sel], z['tag'][sel]])
        lt = np.asarray(out['top50']['lm_t'] or np.zeros((0, 3))).reshape(-1, 3)
        dl = np.hypot(*(lt[:, :2] - Tg[:2, 3]).T) if len(lt) else np.zeros(0)
        out['true_rank_in_50'] = int(np.argmax(dl <= 5.0)) if (dl <= 5.0).any() else None
        res.append(out)
        print(c['kind'], c['row'], c['seq'], c['frame'], 'te %.1f' % out['te'], 'score', out['run']['lm_score'],
              'pick', out['run']['lm_pick'], 'match', out['match_answer'], flush=True)
    (OUT / f'diag{"_" + a.only if a.only else ""}.json').write_text(json.dumps(res, default=float))


def figure(tagname, title, path, T):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q = np.load(OUT / f'{tagname}_q.npy')
    mp = np.load(OUT / f'{tagname}_m.npy')
    c = np.asarray(T)[:2, 3]
    fig, ax = plt.subplots(figsize=(7, 7))
    for tg, mk, lab in ((0, 'o', 'map objects'), (1, 'x', 'map top-view corners')):
        s = mp[:, 3] == tg
        ax.scatter(mp[s, 0], mp[s, 1], s=9, marker=mk, c='0.65', label=lab, linewidths=0.7)
    for tg, col, lab in ((0, 'tab:blue', 'query objects'), (1, 'tab:orange', 'query top-view corners')):
        s = (q[:, 3] == tg) & (q[:, 4] == 0)
        ax.scatter(q[s, 0], q[s, 1], s=7, c=col, alpha=0.45, label=lab + ', no map landmark within 0.3 m')
        s = (q[:, 3] == tg) & (q[:, 4] == 1)
        ax.scatter(q[s, 0], q[s, 1], s=30, c=col, edgecolors='k', linewidths=0.6, label=lab + ', matched (0.3 m)')
    ax.plot([c[0]], [c[1]], marker='^', ms=11, c='tab:red', ls='', label='answered pose')
    ax.set_xlim(c[0] - 60, c[0] + 60)
    ax.set_ylim(c[1] - 60, c[1] + 60)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x (m, map frame)')
    ax.set_ylabel('y (m, map frame)')
    ax.legend(loc='lower left', fontsize=7)
    fig.savefig(path, dpi=80, bbox_inches='tight')
    plt.close(fig)


def cmd_figures(a):
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / 'diag.json').read_text())
    for r in res:
        if r['kind'] != 'wrong':
            continue
        tagname = f"{r['row']}_{r['seq']}_{r['frame']}_answer"
        row = 'single scan' if r['row'] == 'ours_uf' else 'accumulated query'
        route = 'city route' if r['set'] == 'rt_glen' else 'short road'
        figure(tagname, f"{route}, {row}: drive {r['seq']}, query {r['frame']}, at the answer",
               FIG / f"{r['set']}_{r['row']}_{r['seq']}_{r['frame']}.png", r['run']['T'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'figures'])
    ap.add_argument('--only', default='', choices=['', 'wrong', 'found'])
    a = ap.parse_args()
    {'run': cmd_run, 'figures': cmd_figures}[a.cmd](a)


if __name__ == '__main__':
    main()
