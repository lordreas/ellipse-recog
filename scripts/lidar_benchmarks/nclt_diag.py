"""NCLT diagnosis (docs/nclt_diagnosis.md): where ours loses on the development sessions, and scanner values.

  nclt_diag.py run --tag T [--set JSON] [--submap K]      map of 2012-01-15 and the fixed development sample
  nclt_diag.py kitti --tag T [--set JSON]                 found again / chance on KITTI 07 (reference, no engine)
  nclt_diag.py control --tag T [--set JSON]               every 10th sample query against a KITTI 00 map

``--set``: JSON merged into the method values of ``ours_gpu_tri_comb`` (configs/boreas/kernels_gs.toml); the
query front-end is the map's extractor (no live_frontend). ``--submap K``: the last K scans joined (variant; query
side with the wheel odometry ``odometry_mu_100hz.csv``, sensor data; map side with the map-builder poses).
Ground truth: map builder and the metrics after the run only. Output: OUT/nclt_diag/<tag>/.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402

ROOT = Dm.OUT / 'nclt_diag'
PER_SESSION = 750


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def method(sets: dict):
    import tomllib
    from ellipse_recog.api import make_method
    p = dict(tomllib.loads(L.CONFIG.read_text())['methods']['ours_gpu_tri_comb'])
    p = merge(copy.deepcopy(p), sets)
    if 'landmark_params' in sets and sets['landmark_params'] is not None and sets.get('replace_params'):
        p['landmark_params'] = sets['landmark_params']
    p.pop('replace_params', None)
    return make_method(p.pop('method'), p)


def sample(D):
    """Fixed development sample: every k-th query of the 1 m rule, about 750 per session (selection only)."""
    out = {}
    for s in D.DEV:
        q = D.sampled(s)
        out[s] = q[::max(1, len(q) // PER_SESSION)]
    return out


class Odo:
    """Wheel odometry of a session (sensor data): pose H_o_b (z down) at a utime, nearest row."""

    def __init__(self, D, s):
        import pandas as pd
        a = pd.read_csv(D.ROOT / s / 'odometry_mu_100hz.csv', header=None).to_numpy()
        self.t, self.a = a[:, 0], a

    def H(self, ut):
        k = int(np.clip(np.searchsorted(self.t, ut), 0, len(self.t) - 1))
        r = self.a[k]
        H = np.eye(4)
        H[:3, :3] = Dm.Nclt.ssc(np.array([r[4]]), np.array([r[5]]), np.array([r[6]]))[0]
        H[:3, 3] = r[1:4]
        return H


def submap(D, s, i, K, odo=None):
    """Scan i joined with the K - 1 scans before it, in the levelled z-up frame of scan i."""
    F, fr = D.F, D.frames(s)
    pts = [D.scan(s, i)]
    for j in range(max(0, i - K + 1), i):
        if odo is None:                                     # map builder: map-session poses
            P = D.poses(s)
            T = np.linalg.inv(P[i]) @ P[j]
            pts.append((D.scan(s, j) @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
        else:                                               # query: odometry between the bodies
            Hb = np.linalg.inv(odo.H(fr['utime'][i])) @ odo.H(fr['utime'][j])
            b = D.raw(s, j) @ Hb[:3, :3].T + Hb[:3, 3]
            pts.append((b @ (F @ fr['R_l_b'][i]).T).astype(np.float32))
    return np.concatenate(pts)


def build(m, D, seq, kf, wd, K):
    from ellipse_recog.api import MapFrame
    P = D.poses(seq)
    ex = m.extract

    def frames():
        for i in kf:
            uid = D.uid(seq, i) + (f'_sm{K}' if K > 1 else '')
            if ex.path(uid).exists():
                pts = np.zeros((0, 3), np.float32)
            else:
                pts = submap(D, seq, int(i), K) if K > 1 else D.scan(seq, int(i))
            yield MapFrame(L._frame(uid, pts), P[i])
    wd.mkdir(parents=True, exist_ok=True)
    m.build_map(frames(), wd)
    xyz = []                                                # map landmarks in the world (found again only)
    for i in kf:
        uid = D.uid(seq, i) + (f'_sm{K}' if K > 1 else '')
        pts = np.zeros((0, 3), np.float32) if ex.path(uid).exists() else D.scan(seq, int(i))   # K = 1 here
        lm = ex(L._frame(uid, pts))
        x = np.asarray(lm.xyz, float).reshape(-1, 3)
        xyz.append(x @ P[i][:3, :3].T + P[i][:3, 3])
    np.save(wd / 'world_landmarks.npy', np.concatenate(xyz).astype(np.float32))
    np.save(wd / 'kf_xyz.npy', P[kf][:, :3, 3])
    np.save(wd / 'kf_per.npy', np.array([len(x) for x in xyz]))
    (wd / '.built').write_text('ok')


def run(a):
    D = Dm.dataset('nclt')
    out = ROOT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    sets = json.loads(a.set or '{}')
    (out / 'config.json').write_text(json.dumps(dict(set=sets, submap=a.submap), indent=1))
    m = method(sets)
    kf = Dm.keyframes(D.poses(D.MAP), np.arange(D.n(D.MAP)), 2.0)
    wd = out / 'map'
    if not (wd / '.built').exists():
        t = time.perf_counter()
        build(m, D, D.MAP, kf, wd, a.submap)
        print(f'map built {time.perf_counter() - t:.0f} s', flush=True)
    m.load_map(wd)
    rows = []
    for s, qs in sample(D).items():
        odo = Odo(D, s) if a.submap > 1 else None
        for i in qs:
            p = submap(D, s, int(i), a.submap, odo) if a.submap > 1 else D.scan(s, int(i))
            t = time.perf_counter()
            est = m.localize(L._frame(D.uid(s, i) + (f'_sm{a.submap}' if a.submap > 1 else ''), p), None)
            d = est.debug
            gt = np.asarray(d.get('group_t', np.zeros((0, 3))))[:5]
            gy = np.asarray(d.get('group_yaw', np.zeros(0)))[:5]
            rows.append(dict(seq=s, frame=int(i), wall=time.perf_counter() - t,
                             est=None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist(),
                             n=int(len(d.get('q_landmarks', []))), q=np.asarray(d.get('q_landmarks', np.zeros((0, 3))))
                             .round(3).tolist(), gt=gt.tolist(), gy=gy.tolist()))
    with open(out / 'rows.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(json.dumps(metrics(D, out)), flush=True)


def found_again(q, T, tree, rng, n_false=20):
    """Share of the query landmarks with a map landmark within 1 m at the true pose, and at 20 false poses
    (turn about the vertical, uniform; horizontal shift 3-20 m)."""
    if not len(q):
        return np.nan, np.nan
    w = q @ T[:3, :3].T + T[:3, 3]
    f = float(np.mean(tree.query(w, distance_upper_bound=1.0)[0] < 1.0))
    c = []
    for _ in range(n_false):
        th, r, ph = rng.uniform(0, 2 * np.pi), rng.uniform(3, 20), rng.uniform(0, 2 * np.pi)
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        w2 = q @ (T[:3, :3] @ Rz).T + T[:3, 3] + np.array([r * np.cos(ph), r * np.sin(ph), 0])
        c.append(np.mean(tree.query(w2, distance_upper_bound=1.0)[0] < 1.0))
    return f, float(np.mean(c))


def yaw(R):
    return np.arctan2(R[1, 0], R[0, 0])


def ok(t, y, T, rad=2.0, deg=5.0):
    e = np.linalg.norm(np.asarray(t)[:2] - T[:2, 3]) if rad else 0
    dy = abs((y - yaw(T[:3, :3]) + np.pi) % (2 * np.pi) - np.pi)
    return np.linalg.norm(np.asarray(t) - T[:3, 3]) <= rad and np.degrees(dy) <= deg, e


def metrics(D, out):
    """Step-1 numbers (ground truth, after the run). Bins of the distance to the map path: <=2, 2-5, 5-15, >15 m."""
    from scipy.spatial import cKDTree
    rows = [json.loads(x) for x in open(out / 'rows.jsonl')]
    wl = np.load(out / 'map' / 'world_landmarks.npy').astype(float)
    kfx = np.load(out / 'map' / 'kf_xyz.npy')
    tree, ktree = cKDTree(wl), cKDTree(kfx[:, :2])
    rng = np.random.default_rng(0)
    per = []
    for r in rows:
        T = D.poses(r['seq'])[r['frame']]
        dmap = float(ktree.query(T[:2, 3])[0])
        fa, ch = found_again(np.asarray(r['q'], float).reshape(-1, 3), T, tree, rng)
        hits = [ok(t, y, T)[0] for t, y in zip(r['gt'], r['gy'])]
        res = 'none'
        if r['est'] is not None:
            E = np.asarray(r['est']).reshape(4, 4)
            dt = np.linalg.norm(E[:3, 3] - T[:3, 3])
            good = ok(E[:3, 3], yaw(E[:3, :3]), T)[0]
            res = 'found' if good else ('near' if dt <= 15 else 'wrong')
        per.append(dict(seq=r['seq'], dmap=dmap, n=r['n'], fa=fa, ch=ch, top1=bool(hits[:1] and hits[0]),
                        top5=any(hits), res=res, wall=r['wall']))

    def agg(sel):
        if not sel:
            return {}
        fa = np.nanmean([p['fa'] for p in sel])
        ch = np.nanmean([p['ch'] for p in sel])
        return dict(q=len(sel), lm_med=float(np.median([p['n'] for p in sel])), found_again=round(100 * fa, 1),
                    chance=round(100 * ch, 1), ratio=round(fa / ch, 2) if ch else None,
                    oracle_top1=round(100 * np.mean([p['top1'] for p in sel]), 1),
                    oracle_top5=round(100 * np.mean([p['top5'] for p in sel]), 1),
                    found=sum(p['res'] == 'found' for p in sel), near=sum(p['res'] == 'near' for p in sel),
                    wrong=sum(p['res'] == 'wrong' for p in sel),
                    accepted_pct=round(100 * np.mean([p['res'] == 'found' for p in sel]), 1),
                    ms_med=round(1000 * float(np.median([p['wall'] for p in sel])), 1))
    kpm = np.load(out / 'map' / 'kf_per.npy')
    res = dict(all=agg(per), map_landmarks_per_view_med=float(np.median(kpm)))
    for s in D.DEV:
        res[s] = agg([p for p in per if p['seq'] == s])
    for lo, hi in ((0, 2), (2, 5), (5, 15), (15, 1e9)):
        res[f'dmap_{lo}_{int(min(hi, 99))}'] = agg([p for p in per if lo <= p['dmap'] < hi])
    (out / 'metrics.json').write_text(json.dumps(res, indent=1))
    return res


def overlay(a):
    """Step 1a: share of query scan points within 0.3 m of the map cloud at the true pose (and at a false pose)."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('nclt')
    P = D.poses(D.MAP)
    ent = D.sampled(D.MAP, 2.0)
    rng = np.random.default_rng(1)
    S = sample(D)
    pick = {s: rng.choice(q, 40, replace=False) for s, q in S.items()}
    res = {}
    kx = P[ent][:, :2, 3]
    kt = cKDTree(kx)
    for s, qs in pick.items():
        vals = []
        for i in qs:
            T = D.poses(s)[i]
            near = ent[kt.query_ball_point(T[:2, 3], 15.0)]
            if not len(near):
                continue
            cloud = np.concatenate([D.scan(D.MAP, int(j))[::2] @ P[j][:3, :3].T + P[j][:3, 3] for j in near[:10]])
            tr = cKDTree(cloud)
            q = D.scan(s, int(i))[::4].astype(float)
            q = q[np.linalg.norm(q[:, :2], axis=1) < 30]
            w = q @ T[:3, :3].T + T[:3, 3]
            Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])          # the same pose turned 90 deg (control)
            w90 = q @ (T[:3, :3] @ Rz).T + T[:3, 3]
            wf = q @ np.diag([1, -1, 1.0]) @ T[:3, :3].T + T[:3, 3]      # mirrored (handedness control)
            vals.append([np.mean(tr.query(x, distance_upper_bound=0.3)[0] < 0.3) for x in (w, w90, wf)])
        v = np.asarray(vals)
        res[s] = dict(q=len(v), true=round(100 * float(np.median(v[:, 0])), 1),
                      turned90=round(100 * float(np.median(v[:, 1])), 1),
                      mirrored=round(100 * float(np.median(v[:, 2])), 1))
    print(json.dumps(res), flush=True)
    (ROOT / 'overlay.json').parent.mkdir(parents=True, exist_ok=True)
    (ROOT / 'overlay.json').write_text(json.dumps(res, indent=1))


def kitti(a):
    """Reference: found again / chance on KITTI 07 (revisits: map = 2 m keyframes older than 100 frames)."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('kitti')
    m = method(json.loads(a.set or '{}'))
    ex = m.extract
    seq = '07'
    P = D.poses(seq)
    kf = Dm.keyframes(P, np.arange(D.n(seq)), 2.0)
    lms = {}
    for i in kf:
        lms[int(i)] = np.asarray(ex(L._frame(D.uid(seq, i), D.scan(seq, int(i)))).xyz, float)
    rng = np.random.default_rng(0)
    fa, ch, n = [], [], []
    for i in range(0, D.n(seq), 5):
        old = [j for j in kf if j < i - 100 and np.linalg.norm(P[j][:3, 3] - P[i][:3, 3]) < 25]
        if not old or min(np.linalg.norm(P[j][:3, 3] - P[i][:3, 3]) for j in old) > 5:
            continue
        w = np.concatenate([lms[int(j)] @ P[j][:3, :3].T + P[j][:3, 3] for j in old])
        q = np.asarray(ex(L._frame(D.uid(seq, i), D.scan(seq, int(i)))).xyz, float)
        f, c = found_again(q, P[i], cKDTree(w), rng)
        fa.append(f), ch.append(c), n.append(len(q))
    r = dict(seq=seq, q=len(fa), lm_med=float(np.median(n)), found_again=round(100 * np.nanmean(fa), 1),
             chance=round(100 * np.nanmean(ch), 1), ratio=round(np.nanmean(fa) / np.nanmean(ch), 2))
    print(json.dumps(r), flush=True)
    (ROOT / a.tag).mkdir(parents=True, exist_ok=True)
    (ROOT / a.tag / 'kitti07.json').write_text(json.dumps(r, indent=1))


def control(a):
    """Every 10th sample query against a KITTI 00 map built with the same values (2 m keyframes, ground-truth poses
    of the map builder). Every answer is a control answer."""
    D, K = Dm.dataset('nclt'), Dm.dataset('kitti')
    m = method(json.loads(a.set or '{}'))
    wd = ROOT / a.tag / f'control_kitti00_{a.tag}' / 'map'      # own parent: own _landmark_maps cache
    if a.tag == 'xsref':                    # harness check: the stored run's method object and part A map
        o = L.OursLC('cuda')
        m = o.m
        b = (K.n('00') + L.BLOCK - 1) // L.BLOCK - 1
        wd = L.out_root('kitti') / 'maps' / 'ours' / f'00_b{b:03d}' / 'map'
    if a.tag == 'xsref2':                   # harness check: my CPU-front-end method on the part A map
        b = (K.n('00') + L.BLOCK - 1) // L.BLOCK - 1
        wd = L.out_root('kitti') / 'maps' / 'ours' / f'00_b{b:03d}' / 'map'
    if not (wd / '.built').exists():
        kf = Dm.keyframes(K.poses('00'), np.arange(K.n('00')), 2.0)
        build(m, K, '00', kf, wd, 1)
    m.load_map(wd)
    n, ans = 0, 0
    for s, qs in sample(D).items():
        odo = Odo(D, s) if a.submap > 1 else None
        for i in qs[::10]:
            p = submap(D, s, int(i), a.submap, odo) if a.submap > 1 else D.scan(s, int(i))
            est = m.localize(L._frame(D.uid(s, i) + (f'_sm{a.submap}' if a.submap > 1 else ''), p), None)
            n += 1
            ans += est.T_map_lidar is not None
    r = dict(queries=n, control_answers=int(ans))
    print(json.dumps(r), flush=True)
    (ROOT / a.tag / 'control.json').write_text(json.dumps(r, indent=1))


def stats(a):
    """Detector statistics at the true pose (evaluation quantity, round 11 of docs/spires_tls_bench.md) per session:
    sigma = median offset of the pairs within 1 m / 1.538 (objects, 3-D) or / 1.177 (corners, 2-D); p_d = (share
    within 3 sigma - clutter share) / (1 - clutter share), clutter share at the 20 false poses of ``found_again``."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('nclt')
    m = method(json.loads(a.set))
    ex = m.extract
    z = np.load(ROOT / a.tag / 'map' / 'landmarks.npz')
    trees = {}
    for t, two in ((0, False), (1, True)):
        x = z['xyz'][z['tag'] == t].astype(float)
        trees[t] = cKDTree(x[:, :2] if two else x)
    rng = np.random.default_rng(0)
    out = {}
    for s, qs in sample(D).items():
        d = {0: [], 1: []}
        f = {0: [], 1: []}
        for i in qs:
            lm = ex(L._frame(D.uid(s, i), D.scan(s, int(i))))
            T = D.poses(s)[i]
            for t, two in ((0, False), (1, True)):
                q = np.asarray(lm.xyz, float)[np.asarray(lm.tag) == t]
                if not len(q):
                    continue
                w = q @ T[:3, :3].T + T[:3, 3]
                d[t].append(trees[t].query(w[:, :2] if two else w)[0])
                for _ in range(5):
                    th, r, ph = rng.uniform(0, 2 * np.pi), rng.uniform(3, 20), rng.uniform(0, 2 * np.pi)
                    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
                    w2 = q @ (T[:3, :3] @ Rz).T + T[:3, 3] + np.array([r * np.cos(ph), r * np.sin(ph), 0])
                    f[t].append(trees[t].query(w2[:, :2] if two else w2)[0])
        res = {}
        for t, name, k in ((0, 'objects', 1.538), (1, 'corners', 1.177)):
            dd, ff = np.concatenate(d[t]), np.concatenate(f[t])
            sig = float(np.median(dd[dd <= 1.0]) / k)
            share, clut = float(np.mean(dd <= 3 * sig)), float(np.mean(ff <= 3 * sig))
            res[name] = dict(sigma=round(sig, 3), p_d=round((share - clut) / (1 - clut), 3), two_d=bool(t),
                             share=round(share, 3), clutter=round(clut, 3))
        out[s] = res
    print(json.dumps(out), flush=True)
    (ROOT / a.tag / 'stats.json').write_text(json.dumps(out, indent=1))


def lmrun(a):
    """All queries (1 m rule) of --qseqs and every 10th against a KITTI 00 map; the debug of option lmrule stored
    (score per top group, pick, positions, margin) so that thresholds are applied after the run."""
    D, K = Dm.dataset('nclt'), Dm.dataset('kitti')
    m = method(json.loads(a.set))
    out = ROOT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(set=json.loads(a.set)), indent=1))
    qs = {s: D.sampled(s) for s in a.qseqs.split(',')}

    def one(f, s, i):
        est = m.localize(L._frame(D.uid(s, i), D.scan(s, int(i))), None)
        d = est.debug
        r = dict(seq=s, frame=int(i), est=None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel()
                 .tolist(), vote_t=np.asarray(d['group_t'])[:1].tolist() if 'group_t' in d else [],
                 vote_yaw=np.asarray(d['group_yaw'])[:1].tolist() if 'group_yaw' in d else [])
        if 'lm_score' in d:
            r.update(score=np.asarray(d['lm_score']).tolist(), pick=int(d['lm_pick']), margin=float(d['lm_margin']),
                     t=np.asarray(d['lm_t']).tolist())
        f.write(json.dumps(r) + '\n')
    for kind in a.kinds.split(','):
        name = f'{"_".join(qs)}_{kind}.jsonl'
        if (out / name).exists():
            continue
        if kind == 'own':
            wd = out / 'map'
            if not (wd / '.built').exists():
                build(m, D, D.MAP, Dm.keyframes(D.poses(D.MAP), np.arange(D.n(D.MAP)), 2.0), wd, 1)
        else:
            wd = out / f'control_kitti00_{a.tag}' / 'map'
            if not (wd / '.built').exists():
                build(m, K, '00', Dm.keyframes(K.poses('00'), np.arange(K.n('00')), 2.0), wd, 1)
        m.load_map(wd)
        with open(out / (name + '.part'), 'w') as f:
            for s, q in qs.items():
                for i in (q if kind == 'own' else q[::10]):
                    one(f, s, i)
        (out / (name + '.part')).rename(out / name)
        print(kind, 'done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'kitti', 'control', 'overlay', 'metrics', 'stats', 'lmrun'])
    ap.add_argument('--tag', default='car')
    ap.add_argument('--set', default='')
    ap.add_argument('--submap', type=int, default=1)
    ap.add_argument('--qseqs', default='2012-05-26,2012-08-20')
    ap.add_argument('--kinds', default='own,control', help='lmrun: own and / or control (control map: KITTI 00)')
    a = ap.parse_args()
    if a.cmd == 'metrics':
        print(json.dumps(metrics(Dm.dataset('nclt'), ROOT / a.tag)))
        return
    dict(run=run, kitti=kitti, control=control, overlay=overlay, stats=stats, lmrun=lmrun)[a.cmd](a)


if __name__ == '__main__':
    main()
