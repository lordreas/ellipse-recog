"""Sejong01 -> Sejong02 (MulRan across sessions) tables, landmark counts and the route figure (docs/baseline_scale.md
section 5). Reads the runs of sejong_runs.sh (data/work/demos/lidar_benchmarks/mulran_xs/runs/<method>/), the frozen
MulRan multi-session thresholds of the baselines (mulran_xs/thresholds.json) and, for ours, the map-null decision
with the map-only statistics of the map the query ran against (final: single scan; final_accrw: accumulation, at
least 100 views). Ground truth only here (evaluation).

Form (a), papers' rule: positives = queries with a Sejong01 map entry (1 m) within 5 m; true by place (answer within
5 m) / by pose (2 m, 5 deg), answers A, of them beyond 5 m W. Form (b): all queries, found (2 m, 5 deg) / near / wrong
(beyond 15 m); control answers (Sejong02 against DCC01, DCC02 against Sejong01; every 10th query). R100: recall at 100%
precision with the method's score (ours: min(S, G)).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

RUNS = Dm.OUT / 'mulran_xs' / 'runs'
OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'sejong'
METHODS = ('ours_uf', 'ours_ufa', 'bevplace', 'egonn', 'sc', 'std', 'btc')
NAMES = {'ours_uf': 'Ours, single scan (final design)', 'ours_ufa': 'Ours, accumulation (final design)',
         'bevplace': 'BEVPlace++', 'egonn': 'EgoNN (released weights trained on MulRan Sejong)',
         'sc': 'Scan Context', 'std': 'STD (key frames)', 'btc': 'BTC (key frames)'}
MODE = {'ours_uf': ('final', 20), 'ours_ufa': ('final_accrw', 100)}


def rows(method, name):
    fs = sorted((RUNS / method).glob(name + '.jsonl')) or sorted((RUNS / method).glob(name + '_c*of*.jsonl'))
    out = []
    for f in fs:
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def decide(method, rs, key):
    """(answered, score) per row."""
    if method in MODE:
        import map_null as MN
        mode, mv = MODE[method]
        MN.set_mode(mode)
        b = MN.bg('mulran', key)
        tb, tl = MN.tail_model(b['best']), MN.tail_model(b['lead'])
        ok_views = len(b['best']) >= mv
        out = []
        for r in rs:
            sc, pk, g = r.get('lm_score'), r.get('lm_pick'), r.get('lm_margin')
            if r.get('est') is None or not isinstance(sc, list) or pk is None or g is None or not ok_views:
                out.append((False, -np.inf))
                continue
            S = -np.log10(float(MN.tail_p(float(sc[int(pk)]), tb)))
            G = -np.log10(float(MN.tail_p(float(g), tl)))
            out.append((S >= 3 and G >= 3, min(S, G)))
        return out
    thr = json.loads((Dm.OUT / 'mulran_xs' / 'thresholds.json').read_text())[method]['threshold']
    return [(r.get('est') is not None and r.get('score') is not None and r['score'] > thr,
             r['score'] if r.get('score') is not None else -np.inf) for r in rs]


def errors(D, seq, rs):
    P = D.poses(seq)
    te, re_ = [], []
    for r in rs:
        if r.get('est') is None:
            te.append(np.inf)
            re_.append(np.inf)
            continue
        T = np.asarray(r['est']).reshape(4, 4)
        G = P[int(r['frame'])]
        te.append(float(np.linalg.norm(T[:3, 3] - G[:3, 3])))
        re_.append(float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1)))))
    return np.array(te), np.array(re_)


def r100(score, right, false, denom):
    o = np.argsort(-score, kind='stable')
    f = np.flatnonzero(false[o])
    k = f[0] if len(f) else len(o)
    return 100.0 * right[o][:k].sum() / max(denom, 1)


def main():
    D = Dm.dataset('mulran')
    OUT.mkdir(parents=True, exist_ok=True)
    mpos = D.poses('Sejong01')[D.sampled('Sejong01'), :3, 3]
    from scipy.spatial import cKDTree
    tree = cKDTree(mpos)
    res, labels = {}, {}
    for m in METHODS:
        own = rows(m, 'Sejong02_own')
        if not own:
            continue
        dec = decide(m, own, 'ours_u_Sejong01')
        ans = np.array([a for a, _ in dec])
        sc = np.array([s for _, s in dec])
        te, re_ = errors(D, 'Sejong02', own)
        qpos = D.poses('Sejong02')[[int(r['frame']) for r in own], :3, 3]
        pos = tree.query(qpos)[0] <= 5.0
        found = ans & (te <= 2) & (re_ <= 5)
        wrong = ans & (te > 15)
        near = ans & ~found & ~wrong
        place = ans & (te <= 5)
        c1 = rows(m, 'Sejong02_control')
        c2 = rows(m, 'DCC02_own_ctlSejong01')
        ctl = sum(a for a, _ in decide(m, c1, 'ours_u_DCC01')) if c1 else None
        ctl2 = sum(a for a, _ in decide(m, c2, 'ours_u_Sejong01')) if c2 else None
        t = rows(m, 'Sejong02_own_time')
        res[m] = dict(n=len(own), pos=int(pos.sum()), pa=int((place & pos).sum()), pp=int((found & pos).sum()),
                      A=int((ans & pos).sum()), W=int((ans & pos & ~place).sum()), found=int(found.sum()),
                      near=int(near.sum()), wrong=int(wrong.sum()), control=ctl, n_control=len(c1),
                      control_other=ctl2, n_control_other=len(c2),
                      r100a=r100(sc[pos], (sc[pos] > -np.inf) & (te[pos] <= 5), (sc[pos] > -np.inf) & (te[pos] > 5),
                                 pos.sum()),
                      r100b=r100(sc, (sc > -np.inf) & (te <= 2) & (re_ <= 5), (sc > -np.inf) & (te > 15), len(own)),
                      ms=1e3 * float(np.median([r['wall_s'] for r in t])) if t else None,
                      n_lm=float(np.median([r['n_lm'] for r in own if r.get('n_lm') is not None]))
                      if m in MODE and any(r.get('n_lm') is not None for r in own) else None)
        labels[m] = np.where(found, 0, np.where(near, 1, np.where(wrong, 2, 3)))
        res[m]['qpos'] = qpos[:, :2].tolist()
    # landmarks per scan of ours (single scan) on other MulRan sets
    lm = {}
    for s in ('DCC02', 'Riverside02', 'Sejong02'):
        rs = rows('ours_uf', f'{s}_own')
        v = [r['n_lm'] for r in rs if r.get('n_lm') is not None]
        lm[s] = (float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))) if v else None
    # revisits inside the sequences (loop closure needs an earlier pass more than 90 s before within 3 m)
    rev = {}
    for s in ('Sejong01', 'Sejong02'):
        q = D.sampled(s)
        P, t = D.poses(s)[q, :3, 3], D.times(s)[q]
        tr = cKDTree(P)
        n = 0
        for i in range(len(q)):
            nb = tr.query_ball_point(P[i], 3.0)
            n += any(t[j] < t[i] - 90 for j in nb)
        rev[s] = (n, len(q))
    (OUT / 'sejong.json').write_text(json.dumps(dict(res={k: {a: b for a, b in v.items() if a != 'qpos'}
                                                          for k, v in res.items()}, landmarks=lm, revisits=rev),
                                                indent=1, default=float))
    # figure: route coloured by label, one panel per method
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ms = list(labels)
    fig, axs = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3.6), sharex=True, sharey=True)
    cols = ['tab:green', 'tab:orange', 'tab:red', 'lightgray']
    names = ['found', 'near', 'wrong', 'no answer']
    for ax, m in zip(np.atleast_1d(axs), ms):
        xy = np.asarray(res[m]['qpos'])
        for k in (3, 1, 2, 0):
            s = labels[m] == k
            ax.scatter(xy[s, 0], xy[s, 1], s=1, c=cols[k], label=names[k])
        ax.set_title(NAMES[m].split(' (')[0], fontsize=9)
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
    np.atleast_1d(axs)[0].set_ylabel('y (m)')
    np.atleast_1d(axs)[0].legend(markerscale=6, fontsize=7, loc='best')
    fig.suptitle('MulRan Sejong02 against the Sejong01 map')
    fig.tight_layout()
    fig.savefig(OUT / 'sejong_route.png', dpi=130)
    print(json.dumps(dict(res={k: {a: b for a, b in v.items() if a != 'qpos'} for k, v in res.items()},
                          landmarks=lm, revisits=rev), indent=1, default=float))


if __name__ == '__main__':
    main()
