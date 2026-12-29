"""M31 (docs/proof/deskew_check.md): how much the Road Trip single-scan results of the frozen final design depend on
the de-skew of the query scans. Evaluation only; no change under src/.

Route: freeway (map 2025-07-18-16-24, the stored map with 2 m keyframes). Query drives: 2025-08-13-11-52 (same
direction as the map drive) and 2025-08-13-07-54 (opposite). Sample: every K-th query of the stored 5 m selection whose scan is on the T9 (K = 1 and 4).

Query variants (the map stays as stored):
  i    as stored: Sequence.deskewed_scan (constant body rate of the Applanix row of the scan, to the paired camera time)
  ii   no de-skew: the raw scan; its frame is the sweep middle (LiDAR stamp), so the truth is moved to the sweep middle
       (evaluation side, with the Applanix rate); the label against the camera-time truth is kept as well
  iii  constant-velocity de-skew to the paired camera time with the rate of the last scan-to-scan odometry step
       (rel[k] = T_{k <- k-1} of /media/leonard/T9/ellipse-recog/odo_fix/A, guess A; causal: the step ends at the query
       scan); no Applanix data

  deskew_check.py run DRIVE VARIANT --part P --parts N   rows of one part -> OUT/runs/<variant>__<drive>__<P>.jsonl
  deskew_check.py table                                    markdown tables of all parts

Ground truth: map poses (stored map), the evaluation, and the Applanix rate of variant i (as stored) only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

MAIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MAIN / 'src'))
sys.path.insert(0, str(MAIN / 'scripts' / 'boreas'))
import rt_night as N  # noqa: E402  (adds farm_check, lidar_benchmarks, kitti_baselines to the path)
import lc as L  # noqa: E402

RT = N.RT
OUT = Path(os.environ.get('DESKEW_OUT', '/media/leonard/T9/ellipse-recog/deskew_check'))
T9B = Path('/media/leonard/T9/ellipse-recog/boreas')
ODO_A = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')
AUD = MAIN / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj'
DRIVES = {'2025-08-13-11-52': 'same', '2025-08-13-07-54': 'opposite'}
K = {'2025-08-13-11-52': 1, '2025-08-13-07-54': 4}   # every K-th query of the 5 m selection on the T9 (fixed)
VARIANTS = ('i', 'ii', 'iii')


def tails():
    """Map-only statistics of the freeway map with the object count (as ff_table.rt_single)."""
    from ellipse_recog.core import map_statistics as MS
    z = dict(np.load(AUD / 'rt_freeway_map_views.npz'))
    v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
    ok = np.isfinite(v['best'])
    return dict(V=int(ok.sum()), tb=MS.tail_model(v['best'][ok]), tl=MS.tail_model(v['lead'][ok]),
                to=MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok])))


class Odo:
    """Rate of the last odometry step for a scan: xi = log(T_{k-1 <- k}) / dt (dt = step of the reference times)."""

    def __init__(self, q, S):
        from ellipse_recog.submap.odometry import log_se3
        self.log = log_se3
        files = set(np.load(N.FULL / 'odo' / f'files_{q}.npy').tolist())      # positions of the stored odometry
        st, pr = S.lidar.stamps, S.pairing
        self.stamps = np.asarray([t for k, t in enumerate(st) if int(t) in files and k < len(pr) and pr[k] >= 0],
                                 np.int64)
        self.pos = {int(t): k for k, t in enumerate(self.stamps)}
        self.rel = np.load(ODO_A / f'rel_{q}.npy')
        if len(self.rel) != len(self.stamps):
            raise SystemExit(f'{q}: odometry has {len(self.rel)} steps, drive {len(self.stamps)} scans')
        self.t = L.boreas_ref_times(S, self.stamps)

    def rate(self, stamp):
        """The last step with a reference-time step above 1 ms (two scans can pair with the same camera image;
        guess A of the odometry does the same), at most 10 steps back; else zero."""
        k0 = self.pos[int(stamp)]
        for k in range(k0, max(k0 - 10, 0), -1):
            dt = float(self.t[k] - self.t[k - 1])
            if dt > 1e-3:
                return self.log(np.linalg.inv(self.rel[k])) / dt, dt, True
        return np.zeros(6), 0.0, False


def scan(S, stamp, variant, rate=None):
    from ellipse_recog.boreas.sequence import deskew
    raw = S.load_scan_raw(int(stamp))
    i = S.lidar_index(int(stamp))
    tref = (S.camera.stamps[S.pairing[i]] - int(stamp)) * 1e-6
    if variant == 'i':
        xyz = deskew(raw[:, :3], raw[:, 5], S.lidar.body_rate(i), tref)        # = Sequence.deskewed_scan
    elif variant == 'ii':
        xyz = raw[:, :3].astype(np.float64)
    else:
        xyz = deskew(raw[:, :3], raw[:, 5], rate, tref)
    p = xyz.astype(np.float32)
    return p[np.linalg.norm(p, axis=1) > 1.0], tref                            # the filter of RT.Drive.scan


def landmark_paths(lcm):
    """Variant i: the stored landmark file (read only); every new file goes to OUT/landmarks."""
    ex = lcm.m.extract
    old = ex.dir
    full = N.FULL / 'landmarks' / old.name
    mine = OUT / 'landmarks' / old.name
    mine.mkdir(parents=True, exist_ok=True)

    def path(uid):
        for d in (old, full):
            p = d / uid[:2] / f'{uid}.npz'
            if uid.startswith('rt_') and p.exists():
                return p
        return mine / uid[:2] / f'{uid}.npz'
    ex.path = path


def sample(q):
    """Every K-th query of the stored 5 m selection among the scans on the T9 (2025-08-13-11-52: 8,623 of its 33,523
    scans are on the T9, 3,536 of them in the 5 m selection of 9,419: all 3,536 are taken)."""
    D = N.ListedDrive(q, RT.selection(q, RT.Q_STEP))
    lid = T9B / RT.seqname(q) / 'lidar'
    on = np.flatnonzero([(lid / f'{int(t)}.bin').exists() for t in D.stamps])
    return D, on[::K[q]]


def cmd_run(a):
    import torch
    torch.set_num_threads(2)
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.submap.motion import rate_transform
    q, v = a.drive, a.variant
    out = OUT / 'runs' / f'{v}__{q}__{a.part}.jsonl'
    if out.exists():
        return
    t0 = time.perf_counter()
    D, idx = sample(q)
    idx = np.array_split(idx, a.parts)[a.part]
    S = Sequence(RT.seqname(q), root=T9B, require_complete=False)               # scans from the T9
    odo = Odo(q, S) if v == 'iii' else None
    st = tails()
    lcm = N.method()
    landmark_paths(lcm)
    R = N.routes()['freeway']
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    kxy, kyaw = P[:, :2, 3], RT.yaw(P)
    rows = []
    for i in idx:
        stamp = int(D.stamps[i])
        rate, dt, ok_rate = odo.rate(stamp) if odo else (None, None, None)
        p, tref = scan(S, stamp, v, rate)
        uid = D.uid(None, int(i)) if v == 'i' else f'dsk{v}_rt_{q}_{stamp}'
        r = lcm.query(p, uid)
        Tg = S.gt_T_map_lidar(stamp)                                             # evaluation only
        li = S.lidar_index(stamp)
        rate_gt = S.lidar.body_rate(li)
        row = dict(seq=q, variant=v, i=int(i), stamp=stamp, tref=tref, n_lm=r['n_lm'])
        if v == 'ii':        # the raw scan's frame is the sweep middle: truth moved there (Applanix rate, evaluation)
            e_cam = RT.eval_row(r, Tg, P, kxy, kyaw, st, 'own')
            Tg = Tg @ rate_transform(rate_gt, -tref)
            row['label_camtime'] = e_cam['label']
        e = RT.eval_row(r, Tg, P, kxy, kyaw, st, 'own')
        acc2 = bool(r.get('T') is not None and st['V'] >= 20 and e['S'] >= 3.0 and e['G'] >= 3.0)
        lab3 = e['label']
        lab2 = 'none'
        if acc2:
            lab2 = 'found' if e['te'] <= 2 and e['re'] <= 5 else ('near' if e['te'] <= 15 else 'wrong')
        row.update({k: e.get(k) for k in ('count', 'lead', 'S', 'G', 'O', 'F', 'd_map', 'direction', 'te', 're')})
        row.update(label2=lab2, label3=lab3, speed=float(np.linalg.norm(rate_gt[:3])))
        if odo:
            row.update(odo_ok=ok_rate, odo_dt=dt, dv=float(np.linalg.norm(rate[:3] - rate_gt[:3])),
                       dw=float(np.degrees(np.linalg.norm(rate[3:] - rate_gt[3:]))))
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x, default=float) + '\n' for x in rows))
    tmp.replace(out)
    c = {k: sum(x['label3'] == k for x in rows) for k in ('found', 'near', 'wrong', 'none')}
    print('DONE', v, q, a.part, len(rows), c, f'{(time.perf_counter() - t0) / 60:.1f} min', flush=True)


def load_rows():
    import pandas as pd
    rs = [json.loads(x) for f in sorted((OUT / 'runs').glob('*.jsonl')) for x in f.read_text().splitlines() if x]
    return pd.DataFrame(rs)


def cmd_table(a):
    import pandas as pd
    f = load_rows()
    names = {'i': '(i) as stored (Applanix rate)', 'ii': '(ii) no de-skew', 'iii': '(iii) odometry rate (causal)'}
    lines = []
    for lab, title in (('label2', 'two tests (S >= 3, G >= 3)'), ('label3', 'three tests (+ F >= 3.7)')):
        lines += ['', f'Decision: {title}', '',
                  '| Direction | Variant | Queries | Found | Near | Wrong | Refused | Landmarks per scan (median) |',
                  '|---|---|---|---|---|---|---|---|']
        for dr in ('same', 'opposite'):
            for v in VARIANTS:
                g = f[(f['direction'] == dr) & (f['variant'] == v)]
                if not len(g):
                    continue
                n = {k: int((g[lab] == k).sum()) for k in ('found', 'near', 'wrong', 'none')}
                lines.append(f"| {dr} | {names[v]} | {len(g):,} | {n['found']:,} | {n['near']:,} | {n['wrong']:,} | "
                             f"{n['none']:,} | {int(np.median(g['n_lm']))} |")
    # stored rows of the same queries (variant i must reproduce them)
    st = {}
    for q in DRIVES:
        for x in (N.FULL / 'runs' / f'rt_freeway_map__{q}.jsonl').read_text().splitlines():
            r = json.loads(x)
            st[(q, int(r['stamp']))] = r
    gi = f[f['variant'] == 'i']
    same_s = sum(np.isclose(st[(r.seq, r.stamp)]['S'], r.S) and st[(r.seq, r.stamp)]['label'] == r.label2
                 for r in gi.itertuples())
    lines += ['', f'Variant i against the stored rows: {same_s} of {len(gi)} queries with equal S and equal two-test label.']
    if 'label_camtime' in f:
        g = f[f['variant'] == 'ii']
        lines += ['', 'Variant ii labelled against the camera-time truth (three tests): ' + ', '.join(
            f"{dr}: " + ' / '.join(str(int(((g['direction'] == dr) & (g['label_camtime'] == k)).sum()))
                                   for k in ('found', 'near', 'wrong', 'none')) for dr in ('same', 'opposite'))
                  + ' (found / near / wrong / refused)']
    if 'dv' in f:
        g = f[f['variant'] == 'iii']
        lines += ['', 'Odometry rate against the Applanix rate (variant iii): ' + ', '.join(
            f"{dr}: median |dv| {g.loc[g['direction'] == dr, 'dv'].median():.3f} m/s, 95th "
            f"{g.loc[g['direction'] == dr, 'dv'].quantile(0.95):.3f}; median |dw| {g.loc[g['direction'] == dr, 'dw'].median():.3f} "
            f"deg/s, 95th {g.loc[g['direction'] == dr, 'dw'].quantile(0.95):.3f}" for dr in ('same', 'opposite'))
                  + f"; steps without a rate (zero used): {int((~g['odo_ok'].astype(bool)).sum())}"]
        lines += ['', 'Speed (Applanix) of the sampled queries: ' + ', '.join(
            f"{dr}: median {f.loc[(f['variant'] == 'i') & (f['direction'] == dr), 'speed'].median():.1f} m/s"
            for dr in ('same', 'opposite'))]
    # per query: changed outcome between variants
    pv = f.pivot_table(index=['seq', 'stamp'], columns='variant', values='label3', aggfunc='first')
    for v in ('ii', 'iii'):
        if v in pv and 'i' in pv:
            h = pv.dropna(subset=['i', v])
            lines.append(f'Queries with another three-test label in {v} than in i: {int((h["i"] != h[v]).sum())} of {len(h)}')
    md = '\n'.join(lines)
    (OUT / 'table.md').write_text(md + '\n')
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('drive', nargs='?')
    ap.add_argument('variant', nargs='?', choices=VARIANTS)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
