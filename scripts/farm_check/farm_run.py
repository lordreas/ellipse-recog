"""Farm-loop check (docs/farm_check.md): the frozen final design (docs/map_null.md section 13) and its accumulation
row (section 15) on one straight rural road of the Boreas Road Trip, drives 2025-08-13 09-01 (queries) and 10-12.

  farm_run.py odo      scan-to-scan GICP odometry of the 09-01 stretch (no ground truth; the accumulation uses it)
  farm_run.py test1    map = 2 m keyframes of the 10-12 stretch; map-only statistics (single and accumulated views);
                  queries = every 5th 09-01 scan of the stretch + the keyframe scan, single scan and accumulation
  farm_run.py test2    map = the 09-01 stretch scans at least 100 frames (10 s) older than the query (block maps of 100
                  frames as the loop-closure runs); map-only statistics per block (views of the block and the earlier
                  blocks); queries = every scan of the stretch, single scan and accumulation
  farm_run.py lmstat   landmarks per scan (stretch against freeway), ground share

Ground truth: map poses and the evaluation only (the query rows store the truth for the evaluation; the method never
reads it). Scans: de-skewed to the paired image time and the pose ``Sequence.gt_T_map_lidar`` (freeway pipeline).
Outputs: data/work/demos/farm_check/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('BOREAS_ROOT', '/home/leonard/git/ellipse-recog/data/boreas')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
LB = HERE.parent / 'lidar_benchmarks'
sys.path.insert(0, str(LB))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import map_null as MN  # noqa: E402

OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/farm_check')
SEQ = {'09-01': 'boreas-2025-08-13-09-01', '10-12': 'boreas-2025-08-13-10-12'}
KEY_STAMP = 1755090882861847
EPS_LOG = 3.0                    # -log10 1e-3 (frozen map rule)
MIN_SINGLE, MIN_ACC = MN.MIN_VIEWS, MN.ACC_FORM['min_views']     # 20 / 100 views


class Stretch:
    """The downloaded scans of one drive's stretch; index = position in the stretch table."""
    name = 'boreas_rt'

    def __init__(self, key):
        from ellipse_recog.boreas.sequence import Sequence
        self.key, self.seqname = key, SEQ[key]
        self.S = Sequence(self.seqname, require_complete=False)
        self.tab = pd.read_csv(OUT / 'sel' / f'stretch_{key}.csv')
        self.stamps = self.tab['GPSTime'].to_numpy(np.int64)
        self._P = None

    def n(self, s=None):
        return len(self.stamps)

    def scan(self, s, i):
        p = self.S.deskewed_scan(int(self.stamps[i]))[:, :3].astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def uid(self, s, i):
        return f'farmck_{self.key}_{int(self.stamps[i])}'

    def poses(self, s=None):          # ground truth: map builder and evaluation only
        if self._P is None:
            self._P = np.stack([self.S.gt_T_map_lidar(int(t)) for t in self.stamps])
        return self._P

    def times(self, s=None):
        return self.stamps * 1e-6

    def index(self, stamp):
        return int(np.where(self.stamps == stamp)[0][0])


def odometry(D, repair=True):
    """Scan-to-scan GICP odometry of the stretch; initial guess: repair A on the reference times of the scans (paired
    camera stamps; lc.StepGuess, file rel_a_<key>.npy); ``repair=False``: the previous step (before 2026-12-25)."""
    f = OUT / 'odo' / (f'rel_a_{D.key}.npy' if repair else f'rel_{D.key}.npy')
    if f.exists():
        return np.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    t = L.boreas_ref_times(D.S, D.stamps) if repair else None
    rel = np.tile(np.eye(4), (D.n(), 1, 1))
    t0 = time.perf_counter()
    L.odo_chain(lambda j: D.scan(None, j), range(1, D.n()), rel, t, 4, repair)  # one implementation (lc.odo_chain)
    np.save(f, rel)
    (f.parent / f'{f.stem.replace("rel", "odo", 1)}.json').write_text(
        json.dumps(dict(scans=D.n(), s=time.perf_counter() - t0, repair='A' if repair else None)))
    return rel


def raw_fn(lcm, D, kf):
    ex = lcm.m.extract

    def raw(j):
        return ex(L._frame(D.uid(None, int(kf[j])), D.scan(None, int(kf[j]))))
    return raw


def map_stats(lcm, D, kf, wd, tag, start=0):
    """Map-only step on the views start.. of the map in wd (loaded): single views (mode final) and accumulated raw
    views (mode final_accr). Returns the file_rule arrays of both (accumulated: window exclusion)."""
    out = {}
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    try:
        for mode, accum in (('final', False), ('final_accr', 'raw')):
            f = OUT / 'stats' / f'{tag}_{mode}.npz'
            if not f.exists():
                MN.run_views(lcm.m, wd, f, start, tag=f'farm_{tag}', accum=accum,
                             raw=raw_fn(lcm, D, kf) if accum else None)
            z = np.load(f)
            out[mode] = MN.file_rule(z, window=(mode == 'final_accr'))
    finally:
        lcm.m.lmrule['top'] = top
    return out


def tails(parts, third=False):
    """Tail models of best and lead from the file_rule arrays of one or more map-only files; ``third``: also the tail
    of the object count (third test F of the final design; raises if the files carry no object count)."""
    from ellipse_recog.core import map_statistics as MS
    best = np.concatenate([p['best'] for p in parts])
    lead = np.concatenate([p['lead'] for p in parts])
    ok = np.isfinite(best)
    tb, tl = MN.tail_model(best[ok]), MN.tail_model(lead[ok])
    out = dict(V=int(ok.sum()), tb=tb, tl=tl, theta=float(MN.level(tb)), delta=float(MN.level(tl)),
               best_q50=float(np.median(best[ok])), best_max=float(best[ok].max()), lead_max=float(lead[ok].max()))
    if third:
        out['to'] = MS.object_tail(dict(best=best[ok], obj=np.concatenate([p['obj'] for p in parts])[ok]))
    return out


def decide(r, st, min_views):
    """Decision of one query: (s, g, S, G, answer). With the object tail in ``st`` (tails(..., third=True)): the
    final design with the third test F (decide3)."""
    return decide3(r, st, min_views)[:5]


def decide3(r, st, min_views):
    """(s, g, S, G, answer, O, F, Fc): two tests, and the third test (Fc >= 3, calibrated) when ``st`` holds the
    object tail ('to')."""
    from ellipse_recog.core import map_statistics as MS
    s = -np.inf if r.get('lm_score') is None or r.get('lm_pick') is None else float(r['lm_score'][int(r['lm_pick'])])
    g = -np.inf if r.get('lm_margin') is None else float(r['lm_margin'])
    if st['V'] < min_views or r.get('T') is None:
        return s, g, 0.0, 0.0, False, 0.0, 0.0, 0.0
    if 'to' in st:
        o = MS.pick_value(r.get('lm_obj'), r.get('lm_pick'))
        S, G, O, F, Fc, ok = (float(x[0]) for x in MS.decide_f(np.array([s]), np.array([g]), np.array([o]),
                                                           st['tb'], st['tl'], st['to']))
        return s, g, S, G, bool(ok), O, F, Fc
    S = float(-np.log10(MN.tail_p(np.array([s]), st['tb'])[0]))
    G = float(-np.log10(MN.tail_p(np.array([g]), st['tl'])[0]))
    return s, g, S, G, bool(S >= EPS_LOG and G >= EPS_LOG), 0.0, 0.0, 0.0


def evaluate(T, Tg, path_xy, path_s):
    """Pose error; error along / across the road (tangent of the query drive's true path at the query)."""
    T, Tg = np.asarray(T).reshape(4, 4), np.asarray(Tg)
    d = T[:3, 3] - Tg[:3, 3]
    te = float(np.linalg.norm(d))
    re = float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))
    k = int(np.argmin(np.hypot(*(path_xy - Tg[:2, 3]).T)))
    a, b = path_xy[max(k - 5, 0)], path_xy[min(k + 5, len(path_xy) - 1)]
    u = (b - a) / np.linalg.norm(b - a)
    along, across = float(d[:2] @ u), float(u[0] * d[1] - u[1] * d[0])
    ka = int(np.argmin(np.hypot(*(path_xy - T[:2, 3]).T)))          # path position of the answer (query drive)
    return dict(te=te, re=re, along=along, across=across, s_answer=float(path_s[ka]),
                d_answer_path=float(np.hypot(*(path_xy[ka] - T[:2, 3]))))


def label(e, acc):
    if not acc:
        return 'none'
    if e['te'] <= 2.0 and e['re'] <= 5.0:
        return 'found'
    return 'near' if e['te'] <= 15.0 else 'wrong'


def query_row(m, acc_obj, D, i, st1, sta, Pq, path_xy, path_s, **extra):
    p = D.scan(None, int(i))
    rows = []
    for meth, ask, st, mv in (('single', lambda: m.query(p, D.uid(None, i)), st1, MIN_SINGLE),
                              ('acc', lambda: acc_obj.query(int(i), p, D.uid(None, i)), sta, MIN_ACC)):
        t0 = time.perf_counter()
        r = ask()
        wall = time.perf_counter() - t0
        s, g, S, G, ok = decide(r, st, mv)
        row = dict(method=meth, frame=int(i), stamp=int(D.stamps[i]), s_query=float(path_s[i]), wall_s=wall,
                   count=s, lead=g, S=S, G=G, accept=ok, theta=st['theta'], delta=st['delta'], views=st['V'],
                   n_lm=r.get('n_lm'), q_views=r.get('views', 1),
                   counts5=[float(v) for v in (r.get('lm_score') or [])][:5], **extra)
        T = r.get('T')
        row['est'] = None if T is None else [float(v) for v in np.asarray(T).ravel()]
        if T is not None:
            row.update(evaluate(T, Pq[i], path_xy, path_s))
        row['label'] = label(row, ok) if T is not None else 'none'
        rows.append(row)
    return rows


def cmd_odo(a):
    odometry(Stretch('09-01'))


def query_side():
    D = Stretch('09-01')
    Pq = D.poses()                        # evaluation only
    xy = Pq[:, :2, 3]
    s = D.tab['s'].to_numpy(float)
    return D, Pq, xy, s


def cmd_test1(a):
    DM = Stretch('10-12')
    D, Pq, xy, s = query_side()
    lcm = L.unified('ours_uf', 'boreas')
    kf = Dm.keyframes(DM.poses(), np.arange(DM.n()), 2.0)
    wd = OUT / 'maps' / 'm1012' / 'map'
    t0 = time.perf_counter()
    if not (wd / '.built').exists():
        lcm.build(DM, None, kf, wd)
    lcm.load(wd)
    t_map = time.perf_counter() - t0
    fr = map_stats(lcm, DM, kf, wd, 'm1012')
    st1, sta = tails([fr['final']]), tails([fr['final_accr']])
    acc = L.Accum(lcm, D, None, odometry(D))
    ik = D.index(KEY_STAMP)
    q = sorted(set(range(0, D.n(), 5)) | {ik})
    rows = []
    for i in q:
        rows += query_row(lcm, acc, D, i, st1, sta, Pq, xy, s, key=bool(i == ik))
    (OUT / 'test1.jsonl').write_text(''.join(json.dumps(r, default=L._js) + '\n' for r in rows))
    meta = dict(map_keyframes=int(len(kf)), map_build_load_s=t_map,
                single={k: v for k, v in st1.items() if k not in ('tb', 'tl')},
                acc={k: v for k, v in sta.items() if k not in ('tb', 'tl')})
    (OUT / 'test1_meta.json').write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps(meta, default=float), flush=True)


def cmd_test2(a):
    D, Pq, xy, s = query_side()
    lcm = L.unified('ours_uf', 'boreas')
    acc = L.Accum(lcm, D, None, odometry(D))
    P = D.poses()                          # map builder of the own-session map (ground-truth map poses)
    n, B = D.n(), L.BLOCK
    rows, group, prev_nk, wd_prev = [], [], 0, None
    log = []
    for b in range((n + B - 1) // B):
        lim = B * (b - 1)                  # at least 100 frames (10 s at 10 Hz) older than every query of the block
        frames = np.arange(B * b, min(n, B * (b + 1)))
        if lim <= 0:
            for i in frames:
                for meth in ('single', 'acc'):
                    rows.append(dict(method=meth, frame=int(i), stamp=int(D.stamps[i]), s_query=float(s[i]),
                                     label='none', est=None, accept=False, block=b, map_keyframes=0))
            continue
        kf = Dm.keyframes(P, np.arange(lim), 2.0)
        if len(kf) != prev_nk:
            wd = OUT / 'maps' / f'own_b{b:03d}' / 'map'
            t0 = time.perf_counter()
            if not (wd / '.built').exists():
                lcm.build(D, None, kf, wd)
            lcm.load(wd)
            fr = map_stats(lcm, D, kf, wd, f'own_b{b:03d}', start=prev_nk)
            group.append(fr)
            log.append(dict(block=b, keyframes=int(len(kf)), s=time.perf_counter() - t0))
            wd_prev, prev_nk = wd, len(kf)        # block maps stay (figure); about 1 GB in all
        st1 = tails([g['final'] for g in group])
        sta = tails([g['final_accr'] for g in group])
        for i in frames:
            rows += query_row(lcm, acc, D, i, st1, sta, Pq, xy, s, block=b, map_keyframes=int(len(kf)),
                              map_end_s=float(s[kf[-1]]), key=bool(D.stamps[i] == KEY_STAMP))
        print(f'block {b}: {len(kf)} keyframes, V {st1["V"]}/{sta["V"]}, theta {st1["theta"]:.1f}/{sta["theta"]:.1f}, '
              f'answers so far {sum(r["accept"] for r in rows)}', flush=True)
    (OUT / 'test2.jsonl').write_text(''.join(json.dumps(r, default=L._js) + '\n' for r in rows))
    (OUT / 'test2_meta.json').write_text(json.dumps(log, indent=1))


def ground_share(p):
    """Share of points within 0.3 m of the ground (lowest point per 2 m cell, cells with a 0.5 m low quantile)."""
    ij = np.floor(p[:, :2] / 2.0).astype(np.int64)
    k = ij[:, 0] * 100003 + ij[:, 1]
    order = np.argsort(k)
    ks, zs = k[order], p[order, 2]
    u, start = np.unique(ks, return_index=True)
    low = np.minimum.reduceat(zs, start)
    g = low[np.searchsorted(u, k)]
    return float(np.mean(p[:, 2] - g < 0.3))


def classify(lm, p):
    """Coarse kind of every landmark: corner (top-view corner: building or wall edge), pole (object, footprint at
    most 0.8 m, height above the local ground at least 2 m), tree / bush (other objects at least 2 m high), low object
    (below 2 m)."""
    out = []
    tag = np.zeros(len(lm), int) if lm.tag is None else np.asarray(lm.tag)
    for x, sz, t in zip(np.asarray(lm.xyz), np.asarray(lm.size), tag):
        if t == 1:
            out.append('corner')
            continue
        r = np.hypot(*(p[:, :2] - x[:2]).T)
        near = p[r < max(0.5 * sz, 0.3) + 0.2]
        ring = p[(r > 2.0) & (r < 5.0)]
        if not len(near):
            out.append('low object')
            continue
        g = np.quantile(ring[:, 2], 0.05) if len(ring) > 20 else near[:, 2].min()
        h = near[:, 2].max() - g
        out.append('low object' if h < 2.0 else ('pole' if sz <= 0.8 else 'tree / bush'))
    return out


def cmd_lmstat(a):
    from ellipse_recog.boreas.sequence import Sequence
    lcm = L.unified('ours_uf', 'boreas')
    ex = lcm.m.extract
    rows = []
    D = Stretch('09-01')
    for i in range(0, D.n(), 20):
        p = D.scan(None, i)
        lm = ex(L._frame(D.uid(None, i), p))
        rows.append(dict(set='farm road (09-01 stretch)', frame=i, **_lmrow(lm, p)))
    # freeway: the same pipeline on every 40th scan of the 2025-08-13-11-52 drive with a paired image time
    fw = Sequence('boreas-2025-08-13-11-52', require_complete=False)
    st = fw.lidar.stamps
    have = [t for t in st[::40] if fw.scan_path(int(t)).exists() and fw.pairing[fw.lidar_index(int(t))] >= 0][:150]
    for t in have:
        p = fw.deskewed_scan(int(t))[:, :3].astype(np.float32)
        p = p[np.linalg.norm(p, axis=1) > 1.0]
        lm = ex(L._frame(f'farmck_fw1152_{int(t)}', p))
        rows.append(dict(set='freeway (2025-08-13-11-52)', frame=int(t), **_lmrow(lm, p)))
    f = pd.DataFrame(rows)
    f.to_csv(OUT / 'lmstat.csv', index=False)
    print(f.groupby('set')[['landmarks', 'objects', 'corners', 'pole', 'tree / bush', 'low object', 'ground']]
          .median().to_string(), flush=True)


def _lmrow(lm, p):
    c = classify(lm, p)
    tag = np.zeros(len(lm), int) if lm.tag is None else np.asarray(lm.tag)
    return dict(landmarks=len(lm), objects=int((tag == 0).sum()), corners=int((tag == 1).sum()),
                pole=c.count('pole'), **{'tree / bush': c.count('tree / bush'), 'low object': c.count('low object')},
                ground=ground_share(p), points=len(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['odo', 'test1', 'test2', 'lmstat'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'odo': cmd_odo, 'test1': cmd_test1, 'test2': cmd_test2, 'lmstat': cmd_lmstat}[a.cmd](a)


if __name__ == '__main__':
    main()
