"""Boreas Road Trip drives (docs/boreas_rt.md): the frozen final design (docs/map_null.md section 13, single scan,
thresholds from the map) per route: one map drive (2 m keyframes) and query drives with one scan every 5 m.

  rt.py plan              selections and sizes of every route (bucket listing), OUT/plan.json
  rt.py fetch R           download the scans of route R if the disk budget allows (else OUT/R/skipped.txt)
  rt.py run R             map, map-only statistics, queries, evaluation of route R; one line in the status file
  rt.py report            tables (docs) and route figures

Data roots: drives that exist on the T9 root stay there; new drives go to data/datasets/boreas_rt/<sequence>/.
Ground truth: map poses (map builder) and the evaluation only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
sys.path.insert(0, str(HERE))

MAIN = Path('/home/leonard/git/ellipse-recog')
T9 = MAIN / 'data' / 'boreas'                          # link to /media/leonard/T9/ellipse-recog/boreas
INT = MAIN / 'data' / 'datasets' / 'boreas_rt'
OUT = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt'
POSES = OUT / 'poses'
STATUS = MAIN / 'data' / 'work' / 'demos' / '_status' / 'boreas_rt.md'
KF_STEP, Q_STEP = 2.0, 5.0
INT_MAX_GB, INT_MIN_FREE_GB, T9_MAX_GB = 80.0, 45.0, 20.0
EPS_LOG = 3.0

ROUTES = {
    'farm': dict(name='Farm loop', map='2025-08-13-10-12',
                 queries=['2025-08-13-09-01', '2025-08-13-09-46', '2025-07-18-15-12'],
                 control_map='2025-07-18-16-24'),
    'short': dict(name='Short road', map='2024-12-04-14-28', queries=['2024-12-04-14-38', '2024-12-04-14-34']),
    'glen': dict(name='Glen Shields, 2020 map', map='2020-11-26-13-58',
                 queries=['2024-12-03-10-24', '2025-02-15-16-58', '2025-09-22-13-16', '2024-12-10-12-07']),
    'l0806': dict(name='Loop of 2025-08-06', map='2025-08-06-06-33', queries=['2025-08-06-12-20']),
    'l1204': dict(name='Loop of 2024-12-04', map='2024-12-04-11-45', queries=['2024-12-04-12-34']),
    'l0718': dict(name='Loop of 2025-07-18', map='2025-07-18-10-00', queries=['2025-07-18-11-53']),
}
ORDER = list(ROUTES)


def _route_drives(n, drop=()):
    t = pd.read_csv(OUT / 'rt_sequences.csv')
    return [x for x in t.loc[t['route'] == n, 'seq'] if x not in drop]


FREEWAY = ('2025-07-18-16-24', '2025-08-13-07-54', '2025-08-13-11-52')


def routes2():
    """Second chain (addendum of 2026-12-16, 21:00): every remaining drive; the maps of the first chain are reused
    (key), new routes get their own map."""
    R1 = ROUTES
    done = lambda r: [R1[r]['map']] + R1[r]['queries']                       # noqa: E731
    return {
        'l1204': dict(name='Loop of 2024-12-04', map='2024-12-04-11-45', queries=_route_drives(2, ('2024-12-04-11-45',))),
        'l0718': dict(name='Loop of 2025-07-18', map='2025-07-18-10-00', queries=_route_drives(4, ('2025-07-18-10-00',))),
        'farm_more': dict(name='Farm loop', map=R1['farm']['map'], key='rt_farm_map',
                          queries=_route_drives(5, done('farm'))),
        'short_more': dict(name='Short road', map=R1['short']['map'], key='rt_short_map',
                           queries=_route_drives(3, done('short'))),
        'l0806_more': dict(name='Loop of 2025-08-06', map=R1['l0806']['map'], key='rt_l0806_map',
                           queries=_route_drives(6, done('l0806'))),
        'glen_more': dict(name='Glen Shields, 2020 map', map=R1['glen']['map'], key='rt_glen_map',
                          queries=_route_drives(1, done('glen') + list(FREEWAY))),
    }


ORDER2 = ['l1204', 'l0718', 'farm_more', 'short_more', 'l0806_more', 'glen_more']
T9_MIN_FREE_GB = 60.0


def seqname(s):
    return s if s.startswith('boreas-') else f'boreas-{s}'


def root_of(s):
    """T9 or internal root where the drive is; a new drive: RT_NEW_ROOT (T9 in the second chain, else internal)."""
    if (T9 / seqname(s)).exists():
        return T9
    if (INT / seqname(s)).exists():
        return INT
    return T9 if os.environ.get('RT_NEW_ROOT') == 'T9' else INT


def pose_table(s):
    f = POSES / f'{seqname(s)}.csv'
    if not f.exists():
        f = root_of(s) / seqname(s) / 'applanix' / 'lidar_poses.csv'
    return pd.read_csv(f)


def step_select(xyz, step):
    keep, acc = [0], 0.0
    d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    for i, v in enumerate(d, 1):
        acc += v
        if acc >= step:
            keep.append(i)
            acc = 0.0
    return np.asarray(keep)


def selection(s, step, only_present=False):
    """Stamps of one scan every `step` m of travel (lidar pose rows). only_present: among the scans on disk."""
    t = pose_table(s)
    st = t['GPSTime'].to_numpy(np.int64)
    xyz = t[['easting', 'northing', 'altitude']].to_numpy()
    if only_present:
        d = root_of(s) / seqname(s) / 'lidar'
        have = {int(p.stem) for p in d.glob('*.bin')}
        m = np.array([x in have for x in st])
        st, xyz = st[m], xyz[m]
    return st[step_select(xyz, step)]


def drive_items(r):
    """(sequence, step, kind) of every drive of a route."""
    R = ROUTES[r]
    out = [(R['map'], KF_STEP, 'map')] + [(q, Q_STEP, 'query') for q in R['queries']]
    return out


def cmd_plan(a):
    from ellipse_recog.boreas.download import list_bucket
    plan = {}
    for r in ORDER:
        rows = []
        for s, step, kind in drive_items(r):
            st = selection(s, step)
            root = root_of(s)
            have = sum((root / seqname(s) / 'lidar' / f'{x}.bin').exists() for x in st)
            L = dict(list_bucket(seqname(s) + '/'))
            sz = [L.get(f'{seqname(s)}/lidar/{x}.bin', 0) for x in st]
            miss = [z for x, z in zip(st, sz) if not (root / seqname(s) / 'lidar' / f'{x}.bin').exists()]
            meta = 0 if (root / seqname(s) / 'applanix' / 'camera_poses.csv').exists() else \
                sum(v for k, v in L.items() if k.split('/')[1] in ('applanix', 'calib'))
            rows.append(dict(seq=s, kind=kind, root='T9' if root == T9 else 'internal', scans=int(len(st)),
                             on_disk=int(have), new_gb=(sum(miss) + meta) / 1e9,
                             mb_per_scan=float(np.mean(sz)) / 1e6 if len(sz) else 0.0))
        plan[r] = rows
        print(r, json.dumps(rows), flush=True)
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=1))


def used_gb():
    tot = sum(f.stat().st_size for f in INT.rglob('*') if f.is_file()) if INT.exists() else 0
    led = OUT / 'ledger.json'
    t9 = json.loads(led.read_text()).get('t9_bytes', 0) if led.exists() else 0
    return tot / 1e9, t9 / 1e9


def cmd_fetch(a):
    r = a.route
    d = OUT / r
    d.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / 'plan.json').read_text())[r]
    need_int = sum(x['new_gb'] for x in plan if x['root'] == 'internal')
    need_t9 = sum(x['new_gb'] for x in plan if x['root'] == 'T9')
    ui, ut = used_gb()
    free_int = shutil.disk_usage(MAIN).free / 1e9
    free_t9 = shutil.disk_usage(T9).free / 1e9
    why = []
    if ui + need_int > INT_MAX_GB:
        why.append(f'internal budget: used {ui:.1f} + need {need_int:.1f} > {INT_MAX_GB} GB')
    if free_int - need_int < INT_MIN_FREE_GB:
        why.append(f'internal free {free_int:.1f} - need {need_int:.1f} < {INT_MIN_FREE_GB} GB')
    if ut + need_t9 > T9_MAX_GB:
        why.append(f'T9 budget: used {ut:.1f} + need {need_t9:.1f} > {T9_MAX_GB} GB')
    if free_t9 - need_t9 < 20.0 and need_t9 > 0:
        why.append(f'T9 free {free_t9:.1f} - need {need_t9:.1f} < 20 GB (download margin)')
    if why:
        (d / 'skipped.txt').write_text('\n'.join(why) + '\n')
        print('SKIP', r, why, flush=True)
        return
    INT.mkdir(parents=True, exist_ok=True)
    for s, step, kind in drive_items(r):
        root = root_of(s)
        st = selection(s, step)
        csv = d / f'first_{s}.csv'
        pd.DataFrame(dict(sequence=seqname(s), lidar_stamp=st, camera_stamp=0)).to_csv(csv, index=False)
        before = shutil.disk_usage(T9).free if root == T9 else None
        rc = subprocess.call([sys.executable, str(MAIN / 'scripts' / 'boreas' / 'download.py'), '--sequences', seqname(s),
                              '--root', str(root), '--first', str(csv), '--only', '--no-images', '--workers', '16',
                              '--log', str(d / 'download.log')], env={**os.environ, 'BOREAS_ROOT': str(root)})
        if root == T9:
            led = OUT / 'ledger.json'
            L = json.loads(led.read_text()) if led.exists() else {}
            L['t9_bytes'] = L.get('t9_bytes', 0) + max(0, before - shutil.disk_usage(T9).free)
            led.write_text(json.dumps(L))
        print(r, s, 'download exit', rc, flush=True)
    (d / 'fetched.txt').write_text(time.strftime('%F %T') + '\n')


def cmd_fetch2(a):
    """Second chain: per drive, all new scans to the T9, LiDAR only; stop when the T9 would fall below 60 GB free
    (then this and every later drive is missing: OUT/stop.txt)."""
    from ellipse_recog.boreas.download import list_bucket
    r = a.route
    R = routes2()[r]
    d = OUT / r
    d.mkdir(parents=True, exist_ok=True)
    got, miss = [], []
    items = [(R['map'], KF_STEP)] + [(q, Q_STEP) for q in R['queries']]
    for s, step in items:
        if (OUT / 'stop.txt').exists():
            miss.append(s)
            continue
        root = root_of(s)
        st = selection(s, step)
        L = dict(list_bucket(seqname(s) + '/'))
        need = sum(L.get(f'{seqname(s)}/lidar/{x}.bin', 0) for x in st
                   if not (root / seqname(s) / 'lidar' / f'{x}.bin').exists())
        if not (root / seqname(s) / 'applanix' / 'camera_poses.csv').exists():
            need += sum(v for k, v in L.items() if k.split('/')[1] in ('applanix', 'calib'))
        free_t9 = shutil.disk_usage(T9).free
        free_int = shutil.disk_usage(MAIN).free
        if root == INT and need > 0:
            miss.append(s)
            print('SKIP (would write to the internal disk)', s, flush=True)
            continue
        if free_t9 - need < T9_MIN_FREE_GB * 1e9 or free_int < INT_MIN_FREE_GB * 1e9:
            (OUT / 'stop.txt').write_text(f'{time.strftime("%F %T")} {r} {s}: T9 free {free_t9 / 1e9:.1f} GB, need '
                                          f'{need / 1e9:.1f} GB, internal free {free_int / 1e9:.1f} GB\n')
            miss.append(s)
            continue
        csv = d / f'first_{s}.csv'
        pd.DataFrame(dict(sequence=seqname(s), lidar_stamp=st, camera_stamp=0)).to_csv(csv, index=False)
        rc = subprocess.call([sys.executable, str(MAIN / 'scripts' / 'boreas' / 'download.py'), '--sequences', seqname(s),
                              '--root', str(root), '--first', str(csv), '--only', '--no-images', '--workers', '32',
                              '--log', str(d / 'download.log')], env={**os.environ, 'BOREAS_ROOT': str(root)})
        print(r, s, f'{need / 1e9:.1f} GB', 'download exit', rc, flush=True)
        (got if rc == 0 else miss).append(s)
    if R['map'] in miss:
        (d / 'skipped.txt').write_text(f'map drive not downloaded; missing drives: {", ".join(miss)}\n')
    else:
        (d / 'fetched.txt').write_text(json.dumps(dict(fetched=got, missing=miss)))


# ---- run -------------------------------------------------------------------------------------------------------
class Drive:
    """Selected scans of one drive (index = position in the selection)."""
    name = 'boreas_rt'

    def __init__(self, s, stamps):
        from ellipse_recog.boreas.sequence import Sequence
        self.s = s
        self.S = Sequence(seqname(s), root=root_of(s), require_complete=False)
        ok = [t for t in stamps if (self.S.path / 'lidar' / f'{t}.bin').exists()]
        pr = self.S.pairing
        idx = np.searchsorted(self.S.lidar.stamps, ok)
        self.stamps = np.asarray([t for t, i in zip(ok, idx) if i < len(pr) and self.S.lidar.stamps[i] == t
                                  and pr[i] >= 0], np.int64)
        self.dropped = len(stamps) - len(self.stamps)
        self._P = None

    def n(self, s=None):
        return len(self.stamps)

    def scan(self, s, i):
        p = self.S.deskewed_scan(int(self.stamps[i]))[:, :3].astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def uid(self, s, i):
        return f'rt_{self.s}_{int(self.stamps[i])}'

    def poses(self, s=None):
        if self._P is None:
            self._P = np.stack([self.S.gt_T_map_lidar(int(t)) for t in self.stamps])
        return self._P


def yaw(T):
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


def query(lcm, frame_uid, p):
    import lc as L
    from run_kitti import _num
    est = lcm.m.localize(L._frame(frame_uid, p), None)
    d = est.debug
    return dict(T=est.T_map_lidar, lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                lm_pick=int(d['lm_pick']) if d.get('lm_pick') is not None else None,
                lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                lm_t=np.asarray(d['lm_t']).reshape(-1, 3).tolist() if 'lm_t' in d else None,
                n_lm=int(d['n']) if 'n' in d else None, count=_num(d.get('count')),
                frontend_s=est.timing.get('frontend_s'), backend_s=est.timing.get('backend_s'))


def build_map(lcm, s, stamps, key):
    import farm_run as FR
    D = Drive(s, stamps)
    wd = OUT / 'maps' / key / 'map'
    t0 = time.perf_counter()
    if not (wd / '.built').exists():
        lcm.build(D, None, np.arange(D.n()), wd)
    t_build = time.perf_counter() - t0
    lcm.load(wd)
    f = OUT / 'stats' / f'{key}_final.npz'
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    t1 = time.perf_counter()
    try:
        if not f.exists():
            import map_null as MN
            MN.run_views(lcm.m, wd, f, 0, tag=f'rt_{key}', accum=False)
    finally:
        lcm.m.lmrule['top'] = top
    t_stats = time.perf_counter() - t1
    import map_null as MN
    st = FR.tails([MN.file_rule(np.load(f))])
    P = D.poses()
    return D, P, st, dict(keyframes=int(D.n()), dropped=int(D.dropped), build_s=t_build, stats_s=t_stats,
                          V=st['V'], theta=st['theta'], delta=st['delta'])


def eval_row(r, Tg, P, kxy, kyaw, st, kind):
    from farm_run import decide3
    s, g, S, G, ok, O, F, Fc = decide3(r, st, 20)     # with the object tail in st: the third test (Fc)
    dk = np.hypot(*(kxy - Tg[:2, 3]).T)
    k = int(np.argmin(dk))
    dy = np.degrees(np.abs((yaw(Tg) - kyaw[k] + np.pi) % (2 * np.pi) - np.pi))
    row = dict(count=s, lead=g, S=S, G=G, O=O, F=F, Fc=Fc, third='to' in st, accept=ok, d_map=float(dk[k]), dyaw_map=float(dy),
               direction='same' if dy < 90 else 'opposite', kind=kind)
    T = r.get('T')
    if T is not None:
        T = np.asarray(T)
        d = T[:3, 3] - Tg[:3, 3]
        row['te'] = float(np.linalg.norm(d))
        row['re'] = float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1))))
        c, sn = np.cos(yaw(Tg)), np.sin(yaw(Tg))
        row['along'], row['across'] = float(c * d[0] + sn * d[1]), float(-sn * d[0] + c * d[1])
        da = np.hypot(*(kxy - T[:2, 3]).T)
        row['ans_d_map'] = float(da.min())
        row['ans_dyaw_query'] = float(np.degrees(np.abs((yaw(T) - yaw(Tg) + np.pi) % (2 * np.pi) - np.pi)))
        row['est'] = T.ravel().tolist()
        if r.get('lm_t'):
            lt = np.asarray(r['lm_t'])
            row['true_in_list'] = bool((np.hypot(*(lt[:, :2] - Tg[:2, 3]).T) <= 5.0).any())
            row['true_in_top5'] = bool((np.hypot(*(lt[:5, :2] - Tg[:2, 3]).T) <= 5.0).any())
    lab = 'none'
    if ok:
        lab = 'found' if row['te'] <= 2 and row['re'] <= 5 else ('near' if row['te'] <= 15 else 'wrong')
    row['label'] = lab
    return row


def run_queries(lcm, mapkey, st, P, out, queries, kind):
    import farm_run as FR
    kxy, kyaw = P[:, :2, 3], yaw(P)
    rows = []
    for q in queries:
        f = OUT / 'runs' / f'{mapkey}__{q}.jsonl'
        if f.exists():
            rows += [json.loads(x) for x in f.read_text().splitlines()]
            continue
        D = Drive(q, selection(q, Q_STEP))
        Pq = D.poses()
        rq = []
        for i in range(D.n()):
            p = D.scan(None, i)
            t0 = time.perf_counter()
            r = query(lcm, D.uid(None, i), p)
            wall = time.perf_counter() - t0
            row = dict(map=mapkey, seq=q, i=i, stamp=int(D.stamps[i]), wall_s=wall, n_lm=r['n_lm'],
                       frontend_s=r['frontend_s'], backend_s=r['backend_s'],
                       truth=Pq[i].ravel().tolist(), **eval_row(r, Pq[i], P, kxy, kyaw, st, kind))
            if i % 10 == 0:                     # landmark kinds (coarse rule of docs/farm_check.md)
                from ellipse_recog.landmarks.base import Landmarks
                lm = Landmarks.load(lcm.m.extract.path(D.uid(None, i)))
                c = FR.classify(lm, p)
                row['kinds'] = {k: c.count(k) for k in ('corner', 'pole', 'tree / bush', 'low object')}
                row['ground'] = FR.ground_share(p)
            rq.append(row)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(''.join(json.dumps(x, default=float) + '\n' for x in rq))
        rows += rq
        print(f'{mapkey} {q}: {len(rq)} queries ({D.dropped} dropped), answers {sum(x["accept"] for x in rq)}',
              flush=True)
    return rows


def summarize(rows):
    f = pd.DataFrame(rows)
    out = []
    for (q, kind, dr), g in f.groupby(['seq', 'kind', 'direction']):
        c = g['label'].value_counts()
        pos = g['d_map'] <= 5.0
        out.append(dict(seq=q, kind=kind, direction=dr, queries=len(g), found=int(c.get('found', 0)),
                        near=int(c.get('near', 0)), wrong=int(c.get('wrong', 0)), none=int(c.get('none', 0)),
                        positives=int(pos.sum()),
                        recall=float(((g['label'] == 'found') & pos).sum() / max(pos.sum(), 1)),
                        n_lm=float(g['n_lm'].median()), wall_ms=float(1e3 * g['wall_s'].median())))
    return out


def status_line(text):
    with open(STATUS, 'a') as fh:
        fh.write(text + '\n')


def cmd_run(a):
    import lc as L
    r = a.route
    R = routes2()[r] if a.second else ROUTES[r]
    d = OUT / r
    if a.second and (d / 'fetched.txt').exists():
        f = json.loads((d / 'fetched.txt').read_text())
        R = dict(R, queries=[q for q in R['queries'] if q in f['fetched']])
        res_missing = f['missing']
        if a.drives:                       # compute these drives only (short GPU-lock holds); no summary
            R = dict(R, queries=[q for q in R['queries'] if q in a.drives.split(',')])
    else:
        res_missing = []
    if (d / 'skipped.txt').exists():
        status_line(f'- {time.strftime("%H:%M")} {r}: skipped ({(d / "skipped.txt").read_text().strip()})')
        return
    lcm = L.unified('ours_uf', 'boreas')
    rf = d / 'result.json'
    res = json.loads(rf.read_text()) if rf.exists() else {}
    rows = []
    if a.part in ('own', 'all'):
        key = R.get('key', f'rt_{r}_map')
        D, P, st, meta = build_map(lcm, R['map'], selection(R['map'], KF_STEP), key)
        res['map'] = meta
        res['missing_drives'] = res_missing
        rows = run_queries(lcm, key, st, P, d, R['queries'], 'own')
        if a.drives:
            return
        (d / 'rows_own.json').write_text(json.dumps(rows, default=float))
    elif (d / 'rows_own.json').exists():
        rows = json.loads((d / 'rows_own.json').read_text())
    if a.part == 'own' and R.get('control_map'):
        rf.write_text(json.dumps(res, indent=1, default=float))
        return
    if R.get('control_map') and a.part in ('control', 'all'):
        # control: the freeway map drive, keyframes at 2 m among the scans on disk (the full drive is not on disk)
        D2, P2, st2, meta2 = build_map(lcm, R['control_map'], selection(R['control_map'], KF_STEP, only_present=True),
                                       f'rt_{r}_control')
        res['control_map'] = meta2
        rows += run_queries(lcm, f'rt_{r}_control', st2, P2, d, R['queries'], 'control')
    res['summary'] = summarize(rows)
    (d / 'result.json').write_text(json.dumps(res, indent=1, default=float))
    for x in res['summary']:
        status_line(f'- {time.strftime("%H:%M")} {r} {x["kind"]} {x["seq"]} {x["direction"]}: {x["queries"]} queries, '
                    f'found / near / wrong / none {x["found"]} / {x["near"]} / {x["wrong"]} / {x["none"]}, '
                    f'recall (map within 5 m) {100 * x["recall"]:.1f}% of {x["positives"]}')
    meta = res['map']
    if res.get('missing_drives'):
        status_line(f'  {r} drives not downloaded (disk limit): {", ".join(res["missing_drives"])}')
    status_line(f'  {r} map {meta["keyframes"]} keyframes, level {meta["theta"]:.1f} / lead {meta["delta"]:.1f}'
                + (f'; control map {res["control_map"]["keyframes"]} keyframes, level {res["control_map"]["theta"]:.1f}'
                   if 'control_map' in res else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'fetch', 'fetch2', 'run'])
    ap.add_argument('--second', action='store_true', help='routes of the second chain (routes2)')
    ap.add_argument('--drives', default='', help='second chain: compute these query drives only (comma list)')
    ap.add_argument('route', nargs='?', default='')
    ap.add_argument('--part', default='all', choices=('all', 'own', 'control'))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'plan': cmd_plan, 'fetch': cmd_fetch, 'fetch2': cmd_fetch2, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
