"""Overnight chain of the Boreas Road Trip on the complete download (agent boreas_night, 2026-12-20).

Pieces (each skips its output when it exists; driven by scripts/boreas/rt_night.sh):

  rt_night.py roots               resolve every drive: complete T9 copy first, else the NAS (folder of links)
  rt_night.py plan                drives, scans and queries per route (estimates)
  rt_night.py list odo|acc        work list in priority order (one line per piece)
  rt_night.py freeway             single scan, freeway route: map = 2025-07-18-16-24 (2 m keyframes, full drive),
                                  queries every 5 m of 2025-08-13-11-52 and 2025-08-13-07-54
  rt_night.py control             farm drives of the first chain against the full freeway map (control)
  rt_night.py odo DRIVE           scan-to-scan GICP odometry of every scan of a query drive (no ground truth)
  rt_night.py accstats ROUTE      map-only statistics of the accumulation row (raw accumulated views, window)
  rt_night.py acc ROUTE DRIVE     accumulation row (ours_ufa) on the 5 m queries of one drive
  rt_night.py report              tables per route, direction and row; fall-off with the distance to the map drive

Method: frozen final design (docs/map_null.md section 13, `ours_uf_car`) and its accumulation row (section 15,
`ours_ufa`: query scan + one earlier scan every 10 m back to 60 m, moved by the GICP odometry; map = the same
single-scan map; map rule from raw accumulated map views with window exclusion, at least 100 views). Protocol as
docs/boreas_rt.md (map 2 m keyframes, queries every 5 m, found 2 m / 5 deg, wrong beyond 15 m, no ICP). No value
changed. Ground truth: map poses (map builder) and the evaluation only.

Outputs: RT_NIGHT_OUT (default /media/leonard/T9/ellipse-recog/work/boreas_rt_full): maps/, stats/, runs/
(single scan), runs_acc/ (accumulation), odo/, landmarks/ (new landmark files; the existing ones of
data/work/landmarks are read first). Small state: RT_NIGHT_STATE (default data/work/demos/boreas_rt_full): roots/
(links), roots.json, night.log, summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'farm_check'))
import rt as RT  # noqa: E402  (adds lidar_benchmarks and kitti_baselines to the path)
import farm_run as FR  # noqa: E402

MAIN = RT.MAIN
OLD = RT.OUT                                                   # first and second chain (internal disk)
FULL = Path(os.environ.get('RT_NIGHT_OUT', '/media/leonard/T9/ellipse-recog/work/boreas_rt_full'))
STATE = Path(os.environ.get('RT_NIGHT_STATE', str(MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_full')))
LINKS = STATE / 'roots'
LIMIT = int(os.environ.get('RT_NIGHT_LIMIT', '0'))            # smoke test: frames / views / queries per piece
ODO_THREADS = int(os.environ.get('RT_NIGHT_ODO_THREADS', '4'))
NAS = Path('/mnt/ugnas/Datasets/boreas')
T9B = Path('/media/leonard/T9/ellipse-recog/boreas')
MIRLOG = MAIN / 'data' / 'work' / 'demos' / '_status' / 'nas_mirror' / 'rt_to_t9.log'
T9_KEEP_GB = float(os.environ.get('RT_NIGHT_KEEP_GB', '60'))   # stop writing to the output disk below this
MIN_ACC = 100                                                  # views of the accumulation map rule (frozen)
FREEWAY_MAP, FREEWAY_Q = '2025-07-18-16-24', ['2025-08-13-11-52', '2025-08-13-07-54']
CONTROL_Q = ['2025-08-13-09-01', '2025-08-13-09-46', '2025-07-18-15-12']     # farm control drives of the first chain
GLEN_MAP = '2020-11-26-13-58'

RT.root_of = lambda s: LINKS                                   # every drive through the folder of links
RT.STATUS = STATE / 'rt_status.md'                             # not the status file of the first chains


def log(text):
    STATE.mkdir(parents=True, exist_ok=True)
    line = f'{time.strftime("%F %T")} {text}'
    with open(STATE / 'night.log', 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


def seqs_csv():
    return pd.read_csv(OLD / 'rt_sequences.csv')


# ---- routes ------------------------------------------------------------------------------------------------------
def routes():
    """route -> map drive, map key, map folder root, query drives (priority order of the accumulation stage)."""
    t = seqs_csv()

    def drives(n, drop):
        return [x for x in t.loc[t['route'] == n, 'seq'] if x not in drop]
    R = RT.ROUTES
    out = {
        'short': dict(name='Short road', map=R['short']['map'], key='rt_short_map', mroot=OLD, q=drives(3, [R['short']['map']])),
        'l1204': dict(name='Loop of 2024-12-04', map=R['l1204']['map'], key='rt_l1204_map', mroot=OLD,
                      q=drives(2, [R['l1204']['map']])),
        'farm': dict(name='Farm loop', map=R['farm']['map'], key='rt_farm_map', mroot=OLD, q=drives(5, [R['farm']['map']])),
        'l0718': dict(name='Loop of 2025-07-18', map=R['l0718']['map'], key='rt_l0718_map', mroot=OLD,
                      q=drives(4, [R['l0718']['map']])),
        'l0806': dict(name='Loop of 2025-08-06', map=R['l0806']['map'], key='rt_l0806_map', mroot=OLD,
                      q=drives(6, [R['l0806']['map']])),
        'glen': dict(name='Glen Shields, 2020 map', map=GLEN_MAP, key='rt_glen_map', mroot=OLD,
                     q=drives(1, list(RT.FREEWAY))),
        'freeway': dict(name='Freeway', map=FREEWAY_MAP, key='rt_freeway_map', mroot=FULL, q=list(FREEWAY_Q)),
    }
    only = os.environ.get('RT_NIGHT_ROUTES', '').split()       # smoke test: some routes only
    return {k: v for k, v in out.items() if k in only} if only else out


KEY2ROUTE = {'rt_short_map': 'Short road', 'rt_l1204_map': 'Loop of 2024-12-04', 'rt_farm_map': 'Farm loop',
             'rt_l0718_map': 'Loop of 2025-07-18', 'rt_l0806_map': 'Loop of 2025-08-06',
             'rt_glen_map': 'Glen Shields, 2020 map', 'rt_freeway_map': 'Freeway',
             'rt_farm_control': 'Farm loop, control (freeway map, scans on disk then)',
             'rt_farm_control_full': 'Farm loop, control (full freeway map)'}


# ---- data roots --------------------------------------------------------------------------------------------------
def _count_bins(d):
    try:
        return sum(1 for e in os.scandir(d) if e.name.endswith('.bin'))
    except OSError:
        return -1


def _meta_files(d):
    out = {}
    for sub in ('applanix', 'calib'):
        p = d / sub
        if p.is_dir():
            for e in os.scandir(p):
                if e.is_file():
                    out[f'{sub}/{e.name}'] = e.stat().st_size
    return out


def _mirror_done():
    """Drives whose last line in the copy log says complete or copied with rc 0."""
    st = {}
    if MIRLOG.exists():
        for line in MIRLOG.read_text().splitlines():
            p = line.split()
            if len(p) < 3 or not p[1].startswith('boreas-'):
                continue
            st[p[1]] = ('complete on the T9' in line) or ('copied:' in line and '(rc 0)' in line)
    return st


def cmd_roots(a):
    """One link per drive in STATE/roots: the T9 folder if it is complete (scan files = rows of the lidar pose table
    in rt_sequences.csv, the same pose and calibration files as the NAS, and the copy log says complete / copied),
    else the NAS folder (checked complete against the bucket on 2026-12-19). The NAS is not listed (about 1 min per
    drive over the share)."""
    LINKS.mkdir(parents=True, exist_ok=True)
    t = seqs_csv()
    want = dict(zip(t['seq'], t['scans']))
    seqs = list(t['seq']) + [GLEN_MAP]
    mir = _mirror_done()
    res = {}
    from concurrent.futures import ThreadPoolExecutor

    def look(s):
        n = RT.seqname(s)
        return s, _count_bins(T9B / n / 'lidar'), _meta_files(NAS / n), _meta_files(T9B / n), (NAS / n / 'lidar').is_dir()
    with ThreadPoolExecutor(8) as pool:
        found = {x[0]: x[1:] for x in pool.map(look, seqs)}
    for s in seqs:
        n = RT.seqname(s)
        nas, t9 = NAS / n, T9B / n
        ct, mn, mt, on_nas = found[s]
        meta_ok = bool(mn) and all(mt.get(k) == v for k, v in mn.items())
        old = s not in want                              # the ten older Boreas sequences: not in the copy log
        t9_ok = (ct > 0 and old) or (ct == want.get(s) and meta_ok and mir.get(n, False))
        src = t9 if t9_ok else (nas if on_nas else None)
        link = LINKS / n
        if link.is_symlink() or link.exists():
            link.unlink()
        if src is not None:
            link.symlink_to(src)
        res[s] = dict(src=str(src), scans=None if old else int(want[s]), t9_scans=ct, t9_meta_ok=meta_ok,
                      mirror_ok=mir.get(n))
    (STATE / 'roots.json').write_text(json.dumps(res, indent=1))
    nt = sum(v['src'].startswith(str(T9B)) for v in res.values())
    nn = sum(v['src'].startswith(str(NAS)) for v in res.values())
    miss = [s for s, v in res.items() if v['src'] == 'None']
    log(f'roots: {nt} drives on the T9, {nn} on the NAS, missing {miss or "none"}')
    if miss:
        sys.exit(1)


# ---- helpers -----------------------------------------------------------------------------------------------------
EMPTY = np.zeros((0, 3), np.float32)


def overlay(lcm):
    """Landmark files: read the existing file of data/work/landmarks first; new files go to FULL/landmarks."""
    ex = lcm.m.extract
    old = ex.dir
    new = FULL / 'landmarks' / old.name
    new.mkdir(parents=True, exist_ok=True)
    if not (new / 'config.json').exists() and (old / 'config.json').exists():
        shutil.copy(old / 'config.json', new / 'config.json')

    def path(uid):
        p = old / uid[:2] / f'{uid}.npz'
        return p if p.exists() else new / uid[:2] / f'{uid}.npz'
    ex.path = path
    return lcm


def method():
    import lc as L
    return overlay(L.unified('ours_uf', 'boreas'))


def t9_free_gb():
    return shutil.disk_usage(FULL).free / 1e9


def disk_ok(need_gb, what):
    FULL.mkdir(parents=True, exist_ok=True)
    f, fi = t9_free_gb(), shutil.disk_usage(MAIN).free / 1e9
    if f - need_gb < T9_KEEP_GB or fi < 15.0:
        log(f'SKIP {what}: T9 free {f:.0f} GB, need {need_gb:.0f} GB (keep {T9_KEEP_GB:.0f}); internal free {fi:.0f} GB')
        return False
    return True


def scan_files(s, folder):
    """Stamps of the scan files of a drive, listed once and kept (one stat per file is slow on the NAS share)."""
    lf = FULL / 'odo' / f'files_{s}.npy'
    if lf.exists():
        return set(np.load(lf).tolist())
    have = {int(e.name[:-4]) for e in os.scandir(folder) if e.name.endswith('.bin')}
    lf.parent.mkdir(parents=True, exist_ok=True)
    np.save(lf, np.asarray(sorted(have), np.int64))
    return have


class ListedDrive(RT.Drive):
    """RT.Drive (selected scans) with the file test from the listing of the scan folder."""

    def __init__(self, s, stamps):
        from ellipse_recog.boreas.sequence import Sequence
        self.s = s
        self.S = Sequence(RT.seqname(s), root=LINKS, require_complete=False)
        have = scan_files(s, self.S.path / 'lidar')
        ok = [t for t in stamps if int(t) in have]
        pr = self.S.pairing
        idx = np.searchsorted(self.S.lidar.stamps, ok)
        self.stamps = np.asarray([t for t, i in zip(ok, idx) if i < len(pr) and self.S.lidar.stamps[i] == t
                                  and pr[i] >= 0], np.int64)
        self.dropped = len(stamps) - len(self.stamps)
        self._P = None


class FullDrive(RT.Drive):
    """Every scan of a drive that has a file and a paired image (index = position among them)."""

    def __init__(self, s):
        from ellipse_recog.boreas.sequence import Sequence
        self.s = s
        self.S = Sequence(RT.seqname(s), root=LINKS, require_complete=False)
        have = scan_files(s, self.S.path / 'lidar')
        st, pr = self.S.lidar.stamps, self.S.pairing
        self.stamps = np.asarray([t for k, t in enumerate(st) if int(t) in have and k < len(pr) and pr[k] >= 0],
                                 np.int64)
        self.dropped = len(st) - len(self.stamps)
        self._P = None
        self.pos = {int(t): k for k, t in enumerate(self.stamps)}


RT.Drive = ListedDrive                                         # build_map and run_queries of rt.py use it


class CachedViews:
    """Accum's view of a drive: an empty scan when the landmark file of the view exists (no read of the scan)."""

    def __init__(self, D, ex):
        self.D, self.ex = D, ex

    def uid(self, s, j):
        return self.D.uid(s, j)

    def scan(self, s, j):
        return EMPTY if self.ex.path(self.D.uid(s, j)).exists() else self.D.scan(s, j)


# ---- plan --------------------------------------------------------------------------------------------------------
def cmd_plan(a):
    t = seqs_csv().set_index('seq')
    rows = []
    for r, R in routes().items():
        for q in R['q']:
            rows.append(dict(route=r, drive=q, scans=int(t.loc[q, 'scans']), km=float(t.loc[q, 'km']),
                             queries=int(len(RT.selection(q, RT.Q_STEP)))))
    f = pd.DataFrame(rows)
    print(f.groupby('route')[['scans', 'km', 'queries']].sum().to_string())
    print('total', f[['scans', 'km', 'queries']].sum().to_dict())
    f.to_csv(STATE / 'plan.csv', index=False)


def cmd_list(a):
    R = routes()
    if a.what == 'routes':
        print(' '.join(R))
        return
    for r in R:
        for q in R[r]['q']:
            print(q if a.what == 'odo' else f'{r} {q}')


# ---- single scan: freeway ----------------------------------------------------------------------------------------
def _single_setup():
    RT.OUT = FULL                                     # maps/, stats/, runs/ of the new pieces
    lcm = method()
    sel = RT.selection(FREEWAY_MAP, RT.KF_STEP)
    if LIMIT:
        sel = sel[:LIMIT]
    D, P, st, meta = RT.build_map(lcm, FREEWAY_MAP, sel, 'rt_freeway_map')
    return lcm, D, P, st, meta


def _limit_sel():
    if LIMIT:                                         # smoke test: the first LIMIT queries of each drive
        f0 = RT.selection
        RT.selection = lambda s, step, only_present=False: f0(s, step, only_present)[:LIMIT]


def _single_done(key, qs):
    return all((FULL / 'runs' / f'{key}__{q}.jsonl').exists() for q in qs)


def cmd_freeway(a):
    if _single_done('rt_freeway_map', FREEWAY_Q) and (FULL / 'freeway' / 'result.json').exists():
        return
    if not disk_ok(15, 'freeway'):
        return
    t0 = time.time()
    lcm, D, P, st, meta = _single_setup()
    log(f'DONE freeway map: {meta["keyframes"]} keyframes, level {meta["theta"]:.1f} / lead {meta["delta"]:.1f}, '
        f'build {meta["build_s"] / 60:.1f} min, map-only {meta["stats_s"] / 60:.1f} min')
    _limit_sel()
    for q in FREEWAY_Q:
        t1 = time.time()
        rows = RT.run_queries(lcm, 'rt_freeway_map', st, P, None, [q], 'own')
        log('DONE single freeway ' + _counts(rows, q) + f', {(time.time() - t1) / 60:.1f} min')
    d = FULL / 'freeway'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'result.json').write_text(json.dumps(dict(map=meta), indent=1, default=float))
    log(f'freeway stage {(time.time() - t0) / 60:.1f} min')


def cmd_control(a):
    if _single_done('rt_farm_control_full', CONTROL_Q):
        return
    if not (FULL / 'maps' / 'rt_freeway_map' / 'map' / '.built').exists():
        log('SKIP control: the full freeway map is not built')
        return
    lcm, D, P, st, meta = _single_setup()
    _limit_sel()
    for q in CONTROL_Q:
        t1 = time.time()
        rows = RT.run_queries(lcm, 'rt_farm_control_full', st, P, None, [q], 'control')
        log('DONE control ' + _counts(rows, q) + f', {(time.time() - t1) / 60:.1f} min')


def _counts(rows, q):
    if not rows:
        return f'{q}: 0 queries'
    f = pd.DataFrame(rows)
    out = []
    for dr, g in f.groupby('direction'):
        c = g['label'].value_counts()
        pos = g['d_map'] <= 5.0
        rec = ((g['label'] == 'found') & pos).sum() / max(pos.sum(), 1)
        out.append(f'{dr} {len(g)} q, found/near/wrong/none {c.get("found", 0)}/{c.get("near", 0)}/'
                   f'{c.get("wrong", 0)}/{c.get("none", 0)}, recall {100 * rec:.1f}% of {int(pos.sum())}')
    return f'{q}: ' + '; '.join(out)


# ---- accumulation ------------------------------------------------------------------------------------------------
ODO_VARIANT = os.environ.get('RT_NIGHT_ODO', 'A')              # A: repair A (default from 2026-12-25); stored
ODO_A = Path(os.environ.get('RT_NIGHT_ODO_A', '/media/leonard/T9/ellipse-recog/odo_fix/A'))


def odo_file(q, variant=None):
    """Odometry file of drive q: repair A (docs/odo_fix.md; ODO_A/rel_<q>.npy, complete when <file>.DONE exists) or
    the stored odometry of the first chains (variant 'stored': FULL/odo/rel_<q>.npy, initial guess = previous step)."""
    v = variant or ODO_VARIANT
    if v == 'A':
        return ODO_A / f'rel_{q}.npy'
    if v == 'stored':
        return FULL / 'odo' / f'rel_{q}.npy'
    raise ValueError(f'odometry variant {v!r}')


def odo_file_stored(q):
    return odo_file(q, 'stored')


def cmd_odo(a):
    """Scan-to-scan GICP odometry of every scan of the drive (de-skewed scans, GICP, 0.25 m downsampling, 1 m
    correspondence distance, 30 iterations). Variant A (default): initial guess by repair A on the reference times
    of the scans (paired camera stamps; lc.StepGuess), points preprocessed once per scan (20 neighbours) as
    scripts/odo_fix/odo.py; marker <file>.DONE when complete. Variant stored: initial guess = previous step, as the
    first chains (farm_run.odometry). Checkpoint every 2,000 scans."""
    import lc as L
    q = a.drive
    rep = ODO_VARIANT == 'A'
    f = odo_file(q)
    if f.exists():
        return
    if not disk_ok(1, f'odo {q}'):
        return
    import small_gicp
    D = FullDrive(q)
    n = D.n() if not LIMIT else min(D.n(), 3 * LIMIT)
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix('.part.npz')
    rel, j0 = np.tile(np.eye(4), (n, 1, 1)), 1
    if part.exists():
        z = np.load(part)
        if len(z['rel']) == n:
            rel, j0 = z['rel'], int(z['next'])
    t = L.boreas_ref_times(D.S, D.stamps[:n]) if rep else None
    g = L.StepGuess(t)
    for k in range(1, j0):                          # resume: the guess state at scan j0 - 1
        g.update(k, rel[k])

    def prep(j):
        p = D.scan(None, j).astype(np.float64)
        return small_gicp.preprocess_points(p, 0.25, num_neighbors=20, num_threads=ODO_THREADS) if rep else (p, None)
    t0 = time.perf_counter()
    prev, _ = prep(j0 - 1)
    for j in range(j0, n):
        cur, tree = prep(j)
        if rep:
            r = small_gicp.align(cur, prev, tree, g.guess(j), registration_type='GICP',
                                 max_correspondence_distance=1.0, num_threads=ODO_THREADS, max_iterations=30)
        else:
            r = small_gicp.align(cur, prev, g.guess(j), registration_type='GICP', downsampling_resolution=0.25,
                                 max_correspondence_distance=1.0, num_threads=ODO_THREADS, max_iterations=30)
        rel[j] = np.asarray(r.T_target_source)
        g.update(j, rel[j])
        prev = cur
        if j % 2000 == 0:
            np.savez(part, rel=rel, next=j + 1)
    dt = time.perf_counter() - t0
    np.save(f, rel)
    part.unlink(missing_ok=True)
    (f.parent / f'odo_{q}.json').write_text(json.dumps(dict(scans=int(n), from_scan=j0, s=dt, dropped=int(D.dropped),
                                                            threads=ODO_THREADS, variant=ODO_VARIANT)))
    if rep:
        Path(str(f) + '.DONE').touch()
    log(f'DONE odo {q} ({ODO_VARIANT}): {n} scans from {j0}, {dt / 60:.1f} min '
        f'({1e3 * dt / max(n - j0, 1):.0f} ms per scan)')


def _map_drive(R):
    sel = RT.selection(R['map'], RT.KF_STEP)
    if LIMIT and R['mroot'] == FULL:                  # smoke test: the small map of _single_setup
        sel = sel[:LIMIT]
    D = RT.Drive(R['map'], sel)
    wd = R['mroot'] / 'maps' / R['key'] / 'map'
    z = np.load(wd / 'landmarks.npz')
    kf = z['keyframes']
    P = D.poses()
    if len(kf) != D.n() or np.abs(kf[:, :3, 3] - P[:, :3, 3]).max() > 0.05:
        raise SystemExit(f'map {R["key"]}: {len(kf)} map keyframes against {D.n()} drive keyframes (or poses differ)')
    return D, P, wd


def acc_stats_file(R):
    return FULL / 'stats' / f'{R["key"]}_final_accrw.npz'


def cmd_accstats(a):
    import lc as L
    import map_null as MN
    R = routes()[a.route]
    f = acc_stats_file(R)
    if f.exists():
        return
    if R['key'] == 'rt_freeway_map' and not (R['mroot'] / 'maps' / R['key'] / 'map' / '.built').exists():
        log(f'SKIP accstats {a.route}: map not built')
        return
    t0 = time.perf_counter()
    lcm = method()
    D, P, wd = _map_drive(R)
    lcm.load(wd)
    ex = lcm.m.extract

    def raw(j):
        uid = D.uid(None, int(j))
        return ex(L._frame(uid, EMPTY if ex.path(uid).exists() else D.scan(None, int(j))))
    f.parent.mkdir(parents=True, exist_ok=True)
    top = lcm.m.lmrule['top']
    lcm.m.lmrule['top'] = 50
    try:
        MN.run_views(lcm.m, wd, f, 0, sel=range(min(LIMIT, D.n())) if LIMIT else None, tag=f'rtacc_{R["key"]}',
                     accum='raw', raw=raw)
    finally:
        lcm.m.lmrule['top'] = top
    st = FR.tails([MN.file_rule(np.load(f), window=True)])
    log(f'DONE accstats {a.route}: {st["V"]} views, level {st["theta"]:.1f} / lead {st["delta"]:.1f}, '
        f'{(time.perf_counter() - t0) / 60:.1f} min')


def cmd_acc(a):
    import lc as L
    import map_null as MN
    R = routes()[a.route]
    q = a.drive
    out = FULL / 'runs_acc' / f'{R["key"]}__{q}.jsonl'
    if out.exists():
        return
    if not acc_stats_file(R).exists():
        log(f'SKIP acc {a.route} {q}: no map statistics')
        return
    if not odo_file(q).exists() or (ODO_VARIANT == 'A' and not Path(str(odo_file(q)) + '.DONE').exists()):
        log(f'SKIP acc {a.route} {q}: no odometry')
        return
    if not disk_ok(3, f'acc {a.route} {q}'):
        return
    t0 = time.perf_counter()
    st = FR.tails([MN.file_rule(np.load(acc_stats_file(R)), window=True)])
    if st['V'] < MIN_ACC and not LIMIT:
        log(f'SKIP acc {a.route} {q}: {st["V"]} map views < {MIN_ACC}')
        return
    lcm = method()
    DM, P, wd = _map_drive(R)
    lcm.load(wd)
    kxy, kyaw = P[:, :2, 3], RT.yaw(P)
    D = FullDrive(q)
    rel = np.load(odo_file(q))
    sel = [D.pos[int(t)] for t in RT.selection(q, RT.Q_STEP) if int(t) in D.pos and D.pos[int(t)] < len(rel)]
    if LIMIT:
        sel = sel[:LIMIT]
    acc = L.Accum(lcm, CachedViews(D, lcm.m.extract), None, rel)
    rows = []
    for i in sel:
        p = D.scan(None, i)
        t1 = time.perf_counter()
        r = acc.query(int(i), p, D.uid(None, i))
        wall = time.perf_counter() - t1
        Tg = D.S.gt_T_map_lidar(int(D.stamps[i]))       # evaluation only
        row = dict(map=R['key'], seq=q, i=int(i), stamp=int(D.stamps[i]), wall_s=wall, n_lm=r.get('n_lm'),
                   views=r.get('views'), method='ours_ufa', truth=Tg.ravel().tolist(),
                   **RT.eval_row(r, Tg, P, kxy, kyaw, st, 'own'))
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x, default=float) + '\n' for x in rows))
    tmp.replace(out)
    log('DONE acc ' + a.route + ' ' + _counts(rows, q) + f', {(time.perf_counter() - t0) / 60:.1f} min')


# ---- report ------------------------------------------------------------------------------------------------------
BANDS = [0, 5, 15, 30, 50, 200, np.inf]


def _rows(folder, method):
    out = []
    for f in sorted(folder.glob('*.jsonl')) if folder.exists() else []:
        for line in f.read_text().splitlines():
            x = json.loads(line)
            out.append(dict(route=KEY2ROUTE.get(x['map'], x['map']), map=x['map'], seq=x['seq'], method=method,
                            kind=x.get('kind', 'own'), direction=x['direction'], label=x['label'],
                            d_map=x['d_map'], wall_s=x.get('wall_s')))
    return out


def cmd_report(a):
    f = pd.DataFrame(_rows(OLD / 'runs', 'single') + _rows(FULL / 'runs', 'single') + _rows(FULL / 'runs_acc', 'accumulation'))
    if f.empty:
        log('report: no rows')
        return
    lines = ['# Boreas Road Trip, overnight chain: results per route, direction and row', '',
             f'Made {time.strftime("%F %T")} by scripts/boreas/rt_night.py report. found = within 2 m and 5 deg; '
             'near = within 15 m; wrong = beyond 15 m; none = no answer. Recall = found among the queries with a map '
             'keyframe within 5 m. single = final design, one scan (first and second chain on the internal disk, '
             'freeway new); accumulation = ours_ufa (new). Direction = heading against the nearest map keyframe.', '',
             '| Route | Row | Direction | Drives | Queries | Found | Near | Wrong | None | Recall (map within 5 m) | '
             'Time per query, median (ms) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    summ = []
    for (rt, me, dr), g in f.groupby(['route', 'method', 'direction'], sort=True):
        c = g['label'].value_counts()
        pos = g['d_map'] <= 5.0
        rec = ((g['label'] == 'found') & pos).sum() / max(pos.sum(), 1)
        w = 1e3 * g['wall_s'].dropna().median() if g['wall_s'].notna().any() else float('nan')
        summ.append(dict(route=rt, row=me, direction=dr, drives=int(g['seq'].nunique()), queries=len(g),
                         found=int(c.get('found', 0)), near=int(c.get('near', 0)), wrong=int(c.get('wrong', 0)),
                         none=int(c.get('none', 0)), positives=int(pos.sum()), recall=float(rec), wall_ms=w))
        lines.append(f'| {rt} | {me} | {dr} | {g["seq"].nunique()} | {len(g):,} | {c.get("found", 0):,} | '
                     f'{c.get("near", 0):,} | {c.get("wrong", 0):,} | {c.get("none", 0):,} | '
                     f'{100 * rec:.1f}% of {int(pos.sum()):,} | {w:.1f} |')
    lines += ['', '## Fall-off with the distance to the map drive', '',
              '| Route | Row | Direction | Distance (m) | Queries | Found | Found % | Wrong |', '|---|---|---|---|---|---|---|---|']
    f['band'] = pd.cut(f['d_map'], BANDS, right=False,
                       labels=['0-5', '5-15', '15-30', '30-50', '50-200', '>200'])
    for (rt, me, dr, b), g in f.groupby(['route', 'method', 'direction', 'band'], sort=True, observed=True):
        c = g['label'].value_counts()
        lines.append(f'| {rt} | {me} | {dr} | {b} | {len(g):,} | {c.get("found", 0):,} | '
                     f'{100 * c.get("found", 0) / len(g):.1f} | {c.get("wrong", 0)} |')
    lines += ['', '## Per drive', '', '| Route | Row | Drive | Direction | Queries | Found | Near | Wrong | None | '
              'Recall (map within 5 m) |', '|---|---|---|---|---|---|---|---|---|---|']
    for (rt, me, q, dr), g in f.groupby(['route', 'method', 'seq', 'direction'], sort=True):
        c = g['label'].value_counts()
        pos = g['d_map'] <= 5.0
        rec = ((g['label'] == 'found') & pos).sum() / max(pos.sum(), 1)
        lines.append(f'| {rt} | {me} | {q} | {dr} | {len(g):,} | {c.get("found", 0):,} | {c.get("near", 0):,} | '
                     f'{c.get("wrong", 0):,} | {c.get("none", 0):,} | {100 * rec:.1f}% of {int(pos.sum()):,} |')
    text = '\n'.join(lines) + '\n'
    for d in (FULL, STATE):
        d.mkdir(parents=True, exist_ok=True)
        (d / 'summary.md').write_text(text)
        (d / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    log(f'report: {len(f):,} rows, summary in {STATE / "summary.md"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['roots', 'plan', 'list', 'freeway', 'control', 'odo', 'accstats', 'acc', 'report'])
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    if a.cmd == 'list':
        a.what = a.args[0]
    elif a.cmd == 'odo':
        a.drive = a.args[0]
    elif a.cmd == 'accstats':
        a.route = a.args[0]
    elif a.cmd == 'acc':
        a.route, a.drive = a.args[0], a.args[1]
    {'roots': cmd_roots, 'plan': cmd_plan, 'list': cmd_list, 'freeway': cmd_freeway, 'control': cmd_control,
     'odo': cmd_odo, 'accstats': cmd_accstats, 'acc': cmd_acc, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
