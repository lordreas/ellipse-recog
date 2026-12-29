"""Run time of the final design with the third test F against the design with two tests (docs/proof/runtime_f.md).

Same queries as the stored time rows of docs/map_null.md 13.1 and 15.1 (paper_tables.md 10): the frames of the
stored ``*_time`` rows of ours_uf and ours_ufa on the six car test sets. Same maps, same engine, same odometry
(stored, files rel.*). Per map the queries run in four passes, mode order two, three, three, two:

  two    the engine without the object-only count of F (LmGrid.assign with the count line of before 02f6ed6d; no
         lmrules.object_excess), decision S >= 3 and G >= 3 (map files of modes final / final_accrw)
  three  the engine as it is (object count per candidate), decision S >= 3, G >= 3 and F >= 3.7 (modes f3 / f3_accrw)

No reading inside a timed call: the landmark files of the query scans and of the earlier scans are read into memory
before the passes (the extractor gives them from memory); NCLT single scan: the stored rows extracted the objects of
the scan in the call (processor), so here too: the scan is read before the pass, the extraction runs in the call.
The map-rule decision (S, G and F from the map statistics loaded with the map) is timed apart, after the call.

  runtime_f.py probe --set S        landmark files, scans to read, odometry files (no GPU)
  runtime_f.py run --set S          timed passes, rows to OUT/rows/<set>.jsonl
  runtime_f.py table                statistics and the answer check against the stored rows -> OUT/table.json

The ground truth is not read: the answer check compares counts, picks, poses and decisions with the stored rows,
whose labels (found / near / wrong / refused) come from docs/final_design_f.md section 3.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'final_f'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ff  # noqa: E402  (sets the paths of lidar_benchmarks, kitti_baselines, ...)
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import map_null as MN  # noqa: E402
import ellipse_recog.core.lmrules as LR  # noqa: E402
import ellipse_recog.core.map_statistics as MS  # noqa: E402
import ellipse_recog.gpu.lmrule_kernels as LK  # noqa: E402
from ellipse_recog.landmarks.base import Landmarks  # noqa: E402

OUT = Path(os.environ.get('RUNTIME_F_OUT', '/media/leonard/T9/ellipse-recog/runtime_f'))
LB = Dm.OUT                                              # data/work/demos/lidar_benchmarks
KB = LB.parent / 'kitti_baselines' / 'sem'
FFROWS = Path('/home/leonard/git/ellipse-recog/data/work/demos/final_f/rows')
ORDER = ('two', 'three', 'three', 'two')
STAT_MODE = {('ours_uf', 'two'): ('final', 20), ('ours_uf', 'three'): ('f3', 20),
             ('ours_ufa', 'two'): ('final_accrw', 100), ('ours_ufa', 'three'): ('f3_accrw', 100)}


def time_files(s, meth):
    """The stored time rows of a set (docs/proof/numbers.md 1.11)."""
    lcd = {'klc': ('kitti_lc', '00'), 'mlc': ('mulran_lc', 'KAIST01')}
    if s == 'kgl':
        return sorted((KB / 'runs' / meth).glob('*_own_time.jsonl'))
    if s in lcd:
        return [LB / lcd[s][0] / 'runs' / f'{meth}_time' / f'{lcd[s][1]}_lc_main.jsonl']
    if s == 'mxs':
        return [LB / 'mulran_xs' / 'runs' / meth / f'{q}_own_time.jsonl' for q in ('DCC02', 'Riverside02')]
    if s == 'sejong':
        return [LB / 'mulran_xs' / 'runs' / meth / 'Sejong02_own_time.jsonl']
    if s == 'nclt':
        return sorted((LB / 'nclt_xs' / 'runs' / meth).glob('*_own_time.jsonl'))
    raise ValueError(s)


def stored(s, meth):
    rows = [json.loads(ln) for f in time_files(s, meth) for ln in open(f)]
    return pd.DataFrame(rows)


def map_key(s, D, r):
    if s == 'kgl':
        return f'kgl_u_{r["seq"]}'
    if s in ('mxs', 'sejong'):
        return f'ours_u_{r["map"]}'
    if s == 'nclt':
        return 'lm_test2'
    return dict(MN.lc_keys(D, str(r['seq']))).get(int(r['block']))


# ---- the engine without F (mode two) ------------------------------------------------------------------------------
_NEW = ('        hit = a3 <= float(count_radius)\n'
        '        # c3_obj: the same count over the query objects only (tag 0; third test F, docs/map_null.md 17)\n'
        '        return dict(c3=cp.count_nonzero(hit, axis=1).get(),\n'
        '                    c3_obj=cp.count_nonzero(hit & (td == 0)[None, :], axis=1).get())\n')
_OLD = '        return dict(c3=cp.count_nonzero(a3 <= float(count_radius), axis=1).get())\n'
ORIG = dict(assign=LK.LmGrid.assign, object_excess=LR.object_excess)


def _two_assign():
    """LmGrid.assign with the count line of before commit 02f6ed6d (no object-only count); the rest of the function
    is the current source, unchanged."""
    src = textwrap.dedent(inspect.getsource(ORIG['assign']))
    if src.count(_NEW) != 1:
        raise RuntimeError('count line of F not found in LmGrid.assign')
    ns = {}
    exec(compile(src.replace(_NEW, _OLD), LK.__file__, 'exec'), dict(LK.__dict__), ns)      # noqa: S102
    return ns['assign']


TWO_ASSIGN = _two_assign()


def set_engine(mode):
    if mode == 'two':
        LK.LmGrid.assign = TWO_ASSIGN
        LR.object_excess = lambda data, ty, k, radius: np.zeros(0)
    else:
        LK.LmGrid.assign = ORIG['assign']
        LR.object_excess = ORIG['object_excess']


# ---- landmarks and scans in memory ----------------------------------------------------------------------------------
class Pre:
    """The extractor with the landmarks in memory. live: extraction of the scan in the call (NCLT single scan)."""

    def __init__(self, ex):
        self.ex, self.lms, self.live, self.miss = ex, {}, False, 0

    def path(self, uid):
        return self.ex.path(uid)

    def __call__(self, frame):
        if self.live and len(frame.points):
            t0 = time.perf_counter()
            lm = self.ex.extractor.extract(frame)
            lm.extract_s = time.perf_counter() - t0
            return lm
        lm = self.lms.get(frame.uid)
        if lm is None:
            self.miss += 1
            return self.ex(frame)
        return lm

    def __getattr__(self, k):
        return getattr(self.ex, k)


class NoRead:
    """The data set as lc.Accum reads it: an empty scan (the landmarks come from memory); counts reads."""

    def __init__(self, D, pre):
        self.D, self.pre, self.reads = D, pre, 0

    def uid(self, s, j):
        return self.D.uid(s, j)

    def scan(self, s, j):
        if self.D.uid(s, j) not in self.pre.lms:
            self.reads += 1
            return self.D.scan(s, j)
        return np.zeros((0, 3), np.float32)

    def __getattr__(self, k):
        return getattr(self.D, k)


def _no_gicp(*a, **k):
    raise RuntimeError('odometry not cached: no GICP in a timing run')


def odometry(D, s, data, seq, frames):
    L.odo_chain = _no_gicp
    return ff.odometry_of(D, {'mxs': 'mxs', 'sejong': 'sejong'}.get(s, s), data, seq, frames, 'stored')


def plan(s):
    """Per method the stored queries with their map key; the data set; the landmark uids needed."""
    data = ff.DATA[s]
    D = Dm.dataset(data)
    lcm = L.unified('ours_uf', data)
    ex = lcm.m.extract
    q, need = {}, {}
    for meth in ('ours_uf', 'ours_ufa'):
        d = stored(s, meth)
        d['mkey'] = [map_key(s, D, r) for r in d.to_dict('records')]
        q[meth] = d
    accs = {}
    for seq, g in q['ours_ufa'].groupby('seq'):
        rel = odometry(D, s, data, str(seq), g['frame'].astype(int).to_numpy())
        acc = L.Accum(lcm, D, str(seq), rel)
        accs[str(seq)] = acc
        for i in g['frame'].astype(int):
            for j in [int(i)] + acc.views(int(i)):
                need[D.uid(str(seq), j)] = (str(seq), j)
    for r in q['ours_uf'].itertuples():
        need[D.uid(str(r.seq), int(r.frame))] = (str(r.seq), int(r.frame))
    return D, lcm, ex, q, need, accs


def cmd_probe(a):
    D, lcm, ex, q, need, accs = plan(a.set)
    have = sum(ex.path(u).exists() for u in need)
    rep = dict(set=a.set, queries={m: len(d) for m, d in q.items()},
               same_frames=bool(set(zip(q['ours_uf'].seq, q['ours_uf'].frame)) == set(zip(q['ours_ufa'].seq, q['ours_ufa'].frame))),
               landmark_uids=len(need), landmark_files=int(have), missing=int(len(need) - have),
               keys={m: sorted(map(str, set(d['mkey'].dropna()))) [:3] for m, d in q.items()},
               nomap={m: int(d['mkey'].isna().sum()) for m, d in q.items()},
               landmark_root=str(ex.dir))
    print(json.dumps(rep), flush=True)


def stats(data, key, meth, mode):
    smode, mv = STAT_MODE[(meth, mode)]
    MN.set_mode(smode)
    b = MN.bg(data, key)
    if len(b['best']) < mv:
        return None
    t = dict(best=MS.tail_model(b['best']), lead=MS.tail_model(b['lead']))
    if mode == 'three':
        t['obj'] = MS.object_tail(b)
    return t


def decide(r, t, mode):
    """The map-rule decision of one answer (timed): (acc, S, G, F)."""
    if r.get('T') is None or t is None or r.get('lm_pick') is None:
        return False, np.nan, np.nan, np.nan
    s = np.array([float(r['lm_score'][int(r['lm_pick'])])])
    g = np.array([float(r['lm_margin'])])
    if mode == 'two':
        S, G, ok = MS.decide(s, g, t['best'], t['lead'])
        return bool(ok[0]), float(S[0]), float(G[0]), np.nan
    o = np.array([MS.pick_value(r['lm_obj'], r['lm_pick'])])
    S, G, O, F, _, ok = MS.decide_f(s, g, o, t['best'], t['lead'], t['obj'])
    return bool(ok[0]), float(S[0]), float(G[0]), float(F[0])


def one(row, meth, mode, pas, i, seq, key, r, wall, dec):
    tm = r.get('timing', {}) or {}
    T = r.get('T')
    acc, S, G, F = dec[1:]
    pick = r.get('lm_pick')
    return dict(row, method=meth, mode=mode, pas=pas, seq=seq, frame=int(i), mkey=key, wall_s=wall, dec_s=dec[0],
                fe_wall_s=tm.get('frontend_wall_s'), fe_s=tm.get('frontend_s'), backend_s=tm.get('backend_s'),
                lmrule_s=tm.get('lmrule_s'), views=r.get('views'),
                s=None if pick is None else float(r['lm_score'][int(pick)]), g=r.get('lm_margin'), pick=pick,
                o=None if pick is None or not r.get('lm_obj') else float(r['lm_obj'][int(pick)]),
                t=None if T is None else [float(v) for v in np.asarray(T)[:3, 3]],
                R=None if T is None else [float(v) for v in np.asarray(T)[:3, :3].ravel()],
                acc=acc, S=S, G=G, F=F)


def run_passes(qs, meth, lcm, pre, accs, Dn, data, key, out, live):
    """The four passes of one method on the queries of one loaded map (key None: no map, no call, as stored)."""
    T = {m: (stats(data, key, meth, m) if key is not None else None) for m in ('two', 'three')}
    for pas, mode in enumerate(ORDER):
        set_engine(mode)
        pre.live = live and meth == 'ours_uf'
        for r in qs.itertuples():
            i, seq = int(r.frame), str(r.seq)
            uid = Dn.uid(seq, i)
            if key is None:
                out.append(one({}, meth, mode, pas, i, seq, None, dict(T=None), 0.0, (0.0, False, np.nan, np.nan, np.nan)))
                continue
            p = SCANS.get(uid, np.zeros((0, 3), np.float32)) if pre.live else np.zeros((0, 3), np.float32)
            t1 = time.perf_counter()
            res = accs[seq].query(i, p, uid) if meth == 'ours_ufa' else lcm.query(p, uid)
            wall = time.perf_counter() - t1
            t2 = time.perf_counter()
            dec = decide(res, T[mode], mode)
            dt = time.perf_counter() - t2
            out.append(one({}, meth, mode, pas, i, seq, key, res, wall, (dt,) + dec))
    set_engine('three')


SCANS = {}


def cmd_run(a):
    s = a.set
    D, lcm, ex, q, need, accs0 = plan(s)
    data = ff.DATA[s]
    pre = Pre(ex)
    t0 = time.perf_counter()
    for u in need:                                          # landmarks into memory (no read in a timed call)
        if ex.path(u).exists():
            pre.lms[u] = Landmarks.load(ex.path(u))
    live = s == 'nclt'
    if live:                                                # NCLT single scan: the scans, extraction in the call
        for r in q['ours_uf'].itertuples():
            SCANS[D.uid(str(r.seq), int(r.frame))] = D.scan(str(r.seq), int(r.frame))
    miss = [u for u in need if u not in pre.lms]
    print(f'{s}: {len(pre.lms)} landmark files and {len(SCANS)} scans in memory in {time.perf_counter() - t0:.0f} s, '
          f'{len(miss)} uids without a landmark file', flush=True)
    lcm.m.extract = pre
    Dn = NoRead(D, pre)
    accs = {}
    for seq, acc0 in accs0.items():
        a_ = L.Accum.__new__(L.Accum)
        a_.m, a_.D, a_.seq, a_.P, a_.path = lcm, Dn, seq, acc0.P, acc0.path
        accs[seq] = a_
    rows = []
    t0 = time.perf_counter()
    if s in ('klc', 'mlc'):
        seq = str(q['ours_uf']['seq'].iloc[0])
        root = OUT / 'lc_maps' / data
        prev = None
        blocks = sorted(set(q['ours_uf']['block'].astype(int)) | set(q['ours_ufa']['block'].astype(int)))
        for b in blocks:
            r = L.block_map(D, root, seq, b, lcm, [], prev, 'ours_u')
            wd, nkf = r
            prev = r
            if wd is not None:
                lcm.load(wd)
            for meth in ('ours_uf', 'ours_ufa'):
                qs = q[meth][q[meth]['block'].astype(int) == b]
                if not len(qs):
                    continue
                keys = set(qs['mkey'].dropna())
                if (wd is None) != (len(keys) == 0) or len(keys) > 1:
                    raise RuntimeError(f'block {b}: map {wd} against keys {keys}')
                run_passes(qs, meth, lcm, pre, accs, Dn, data, (keys.pop() if keys else None), rows, live)
            nxt = b + 1
            if wd is not None and not (nxt in blocks and len(Dm.keyframes(D.poses(seq), np.arange(max(0, L.block_limit(D, seq, nxt))))) == nkf):
                for c in (root / 'maps' / 'demos' / 'boreas' / 'engine').glob(f'{wd.parent.name}-*'):
                    c.unlink()
                import shutil
                shutil.rmtree(wd.parent, ignore_errors=True)
                prev = None
            print(s, 'block', b, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
    else:
        for key in sorted(set(q['ours_uf']['mkey']) | set(q['ours_ufa']['mkey'])):
            lcm.load(MN.FIXED_MAPS[(data, key)])
            for meth in ('ours_uf', 'ours_ufa'):
                qs = q[meth][q[meth]['mkey'] == key]
                run_passes(qs, meth, lcm, pre, accs, Dn, data, key, rows, live)
            print(s, key, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)
    f = OUT / 'rows' / f'{s}.jsonl'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(''.join(json.dumps(x, default=L._js) + '\n' for x in rows))
    meta = dict(set=s, rows=len(rows), extractor_misses=pre.miss, scan_reads_in_calls=Dn.reads, s=time.perf_counter() - t0)
    f.with_suffix('.meta.json').write_text(json.dumps(meta))
    print('RUN_DONE', json.dumps(meta), flush=True)


# ---- tables ------------------------------------------------------------------------------------------------------
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
STAGES = (('wall_s', 'whole call'), ('fe_wall_s', 'front-end'), ('backend_s', 'engine'), ('lmrule_s', 'pick and count'),
          ('dec_s', 'map rule'))


def _ms(v):
    return np.asarray(pd.to_numeric(v, errors='coerce'), float) * 1e3


def cmd_table(a):
    res = {}
    for s in SETS:
        f = OUT / 'rows' / f'{s}.jsonl'
        if not f.exists():
            continue
        d = pd.read_json(f, lines=True, dtype=False)
        d['seq'] = d['seq'].astype(str)
        for meth in ('ours_uf', 'ours_ufa'):
            x = d[d['method'] == meth]
            st = stored(s, meth)
            st['seq'] = st['seq'].astype(str)
            st_tm = pd.DataFrame(list(st['timing'])) if 'timing' in st and st['timing'].notna().all() else pd.DataFrame()
            r = dict(queries=int(x[(x['pas'] == 0)].shape[0]), nomap=int(x[(x['pas'] == 0) & x['mkey'].isna()].shape[0]))
            r['stored'] = dict(whole=[float(np.median(_ms(st['wall_s']))), float(np.percentile(_ms(st['wall_s']), 90))],
                               front_end_t_desc=float(np.nanmedian(_ms(st['t_desc']))) if 't_desc' in st else None,
                               engine=float(np.nanmedian(_ms(st['t_pose']))),
                               front_end_wall=float(np.nanmedian(_ms(st_tm['frontend_wall_s']))) if 'frontend_wall_s' in st_tm else None,
                               pick=float(np.nanmedian(_ms(st_tm['lmrule_s']))) if 'lmrule_s' in st_tm else None)
            for mode in ('two', 'three'):
                y = x[x['mode'] == mode]
                # per query: mean of its two passes; statistic over the queries
                g = y.groupby(['seq', 'frame'])
                m = {}
                for k, _ in STAGES:
                    v = g[k].apply(lambda z: np.nanmean(_ms(z)) if np.isfinite(_ms(z)).any() else np.nan)
                    m[k] = [float(np.nanmedian(v)), float(np.nanpercentile(v, 90))] if np.isfinite(v).any() else None
                tot = g.apply(lambda z: np.nanmean(_ms(z['wall_s']) + np.nan_to_num(_ms(z['dec_s']))))
                m['total'] = [float(np.median(tot)), float(np.percentile(tot, 90))]
                first = _ms(y[y['pas'] == ORDER.index(mode)]['wall_s'])
                m['first_pass_whole'] = [float(np.median(first)), float(np.percentile(first, 90))]
                r[mode] = m
            # cost of F per query: (three - two), each the mean of its two passes; median and mean over the queries
            def per_q(mode, k):
                y = x[(x['mode'] == mode) & x['mkey'].notna()].copy()
                y['v'] = _ms(y[k]) + (np.nan_to_num(_ms(y['dec_s'])) if k == 'wall_s' else 0)
                return y.groupby(['seq', 'frame'])['v'].mean()
            r['paired'] = {}
            for k in ('wall_s', 'backend_s', 'lmrule_s', 'dec_s'):
                dd = (per_q('three', k) - per_q('two', k)).dropna()
                r['paired']['total' if k == 'wall_s' else k] = dict(median=float(dd.median()), mean=float(dd.mean()),
                                                                    n=int(len(dd)))
            # answer check
            chk = {}
            ffr = pd.read_parquet(FFROWS / f'{s}_{meth}3.parquet')
            ffr = ffr[ffr['own']].copy()
            ffr['seq'] = ffr['seq'].astype(str)
            ffr = ffr.set_index(['seq', 'frame'])
            stt = st.set_index(['seq', 'frame'])
            n = bad = 0
            labs = {'two': {}, 'three': {}}
            worst = dict(s=0.0, g=0.0, o=0.0, t=0.0)
            for z in x.itertuples():
                k = (z.seq, int(z.frame))
                fr, sr = ffr.loc[k], stt.loc[k]
                n += 1
                ok = True
                acc_st = bool(fr['acc'] if z.mode == 'two' else fr['acc3'])
                ok &= bool(z.acc) == acc_st
                sp = sr.get('lm_pick')
                sp = None if sp is None or (isinstance(sp, float) and np.isnan(sp)) else int(sp)
                zp = None if z.pick is None or (isinstance(z.pick, float) and np.isnan(z.pick)) else int(z.pick)
                ok &= sp == zp
                if zp is not None:
                    ds = abs(float(z.s) - float(sr['lm_score'][sp]))
                    dg = abs(float(z.g) - float(sr['lm_margin']))
                    worst['s'], worst['g'] = max(worst['s'], ds), max(worst['g'], dg)
                    ok &= ds < 1e-6 and dg < 1e-6
                    if z.mode == 'three' and np.isfinite(fr['o']):
                        do = abs(float(z.o) - float(fr['o']))
                        worst['o'] = max(worst['o'], do)
                        ok &= do < 1e-6
                est = sr.get('est')
                has_est = isinstance(est, list)
                zt = z.t if isinstance(z.t, list) else None             # no answer: None (NaN after reading)
                ok &= has_est == (zt is not None)
                if has_est and zt is not None:
                    dt = float(np.max(np.abs(np.asarray(est).reshape(4, 4)[:3, 3] - np.asarray(zt))))
                    worst['t'] = max(worst['t'], dt)
                    ok &= dt < 1e-3
                bad += not ok
                if z.pas == ORDER.index(z.mode):
                    lab = (fr['lab2'] if z.mode == 'two' else fr['lab3']) if bool(z.acc) else 'none'
                    labs[z.mode][lab] = labs[z.mode].get(lab, 0) + 1
            chk = dict(compared=n, differ=bad, worst_abs=worst, labels=labs)
            r['check'] = chk
            res[f'{s}/{meth}'] = r
            print(s, meth, json.dumps(r), flush=True)
    (OUT / 'table.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['probe', 'run', 'table'])
    ap.add_argument('--set', default='')
    a = ap.parse_args()
    {'probe': cmd_probe, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
