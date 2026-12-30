"""Truth check by scan registration on the sets not corrected so far (docs/proof/truth_kitti_rt.md): KITTI global
localisation (kgl), KITTI loop closure (klc), Road Trip loop 2024-12-04 (rt_l1204), farm loop (rt_farm), freeway
(rt_freeway). Evaluation only: no method runs, no stored answer or threshold changes.

Procedure, parameters and quality test: those of scripts/proof/truth_check.py (register() is imported and called
unchanged; NCLT / Road Trip ground rule of start (b)). Only the map scans and the readers are new:

  kgl         map keyframes: one per 2 m of path (data.keyframes) over the map frames [0, s) of the query's sequence
              (BEVPlace++ split, docs/kitti_baselines.md 1.1), placed with the stored truth (SemanticKITTI poses,
              data.Kitti.poses, the truth of the stored rows)
  klc         map keyframes: one per 2 m of path over the whole sequence, of these only frames j < i - 100 for query i
              (the main exclusion rule E = 100 frames of lc.py: the scans a query may match)
  rt_*        map keyframes: the 2 m keyframes of the stored map drive (rt_night.routes(), RT.selection(KF_STEP)), as
              truth_check.RtSrc; queries: the own rows of fp_audit/frames.pkl (row ours_uf), truth = stored truth

  query scan  KITTI: the scan as the methods read it (kitti.scan), points within 1 m removed; Road Trip: deskewed
              lidar frame, points within 1 m removed (truth_check.RtSrc)

No method's answer is read by plan or run. Sample: per set a fixed random sample of 2,000 queries (seed 20261230 + set
index), drawn before any registration from the queries with at least one eligible map keyframe within 30 m of the
stored truth (eligibility from the stored truth only); then the rest of the set. Queries without such a keyframe get
the status 'no map keyframe within 30 m' without registration (as register() would give).

  truth_kitti_rt.py plan
  truth_kitti_rt.py run SET PHASE --part i --nparts n     PHASE: sample | rest
  truth_kitti_rt.py merge                                 res/<SET>_<sample|full>.parquet
  truth_kitti_rt.py score [--phase sample|full]           counts of stored rows with stored and corrected truth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

OUTR = Path('/home/leonard/git/ellipse-recog/data/work/truth_kitti_rt')
os.environ.setdefault('TRUTH_CACHE', str(OUTR / 'cache'))
os.environ.setdefault('KITTI_POSES', 'semantic')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import truth_check as TC  # noqa: E402  (register(), cached(), RtSrc; paths of lidar_benchmarks and boreas)

np, pd = TC.np, TC.pd
SETS = ('kgl', 'klc', 'rt_l1204', 'rt_farm', 'rt_freeway')
SEED = 20261230
N_SAMPLE = 2000
KGL_SPLIT = {'00': 3000, '02': 3400, '05': 1000, '06': 600, '08': 1000}
KLC_EXCL = 100
KITTI_SEQS = ('00', '02', '05', '06', '08')
RT_ROUTE = {'rt_l1204': 'l1204', 'rt_farm': 'farm', 'rt_freeway': 'freeway'}
PLAN = OUTR / 'plan'
REG = Path(os.environ.get('TKR_REG', str(OUTR / 'reg')))   # test runs: another folder
RES = OUTR / 'res'


# ---- sources -------------------------------------------------------------------------------------------------------
class KittiSrc:
    def __init__(self):
        import data as Dm
        self.Dm, self.D = Dm, Dm.dataset('kitti')

    def poses(self, seq):
        return self.D.poses(seq)

    def keyframes(self, seq):
        return np.asarray(self.Dm.keyframes(self.D.poses(seq), np.arange(self.D.n(seq)), 2.0), int)

    def scan(self, sess, key):
        p = self.D.scan(sess, int(key)).astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]


def rt_map_drive(setname):
    import rt_night as RN
    return RN.routes()[RT_ROUTE[setname]]['map']


class RtSrc2(TC.RtSrc):
    def __init__(self, setname):
        import rt_night as RN
        self.RN, self.RT = RN, RN.RT
        self.mdrive = rt_map_drive(setname)
        self.seqs = {}


def source(setname):
    return KittiSrc() if setname in ('kgl', 'klc') else RtSrc2(setname)


# ---- plan (stored truth only) --------------------------------------------------------------------------------------
def own_queries_kitti(bench):
    """Own query frames of the stored rows of the bench (row files of final_rescored.py car; seq, frame only)."""
    d = pd.read_parquet(Path('/media/leonard/T9/ellipse-recog/final_rescored/rows') / f'{bench}__ours_single.parquet',
                        columns=['seq', 'frame', 'own'])
    d = d[d['own']].copy()
    d['seq'] = d['seq'].astype(str)
    return d[['seq', 'frame']].drop_duplicates().sort_values(['seq', 'frame']).reset_index(drop=True)


def plan_kitti(bench):
    src = KittiSrc()
    q = own_queries_kitti(bench)
    rec, maps = [], {}
    for seq in KITTI_SEQS:
        P = src.poses(seq)
        kf = src.keyframes(seq)
        if bench == 'kgl':
            kf = kf[kf < KGL_SPLIT[seq]]
        maps[seq] = dict(keys=kf, poses=P[kf])
        qq = q[q['seq'] == seq]
        for f in qq['frame'].astype(int):
            elig = kf[kf < f - KLC_EXCL] if bench == 'klc' else kf
            d = np.hypot(*(P[elig, :2, 3] - P[f, :2, 3]).T) if len(elig) else np.array([])
            rec.append(dict(set=bench, seq=seq, frame=int(f), key=int(f), direction='', Tq=P[f].ravel().tolist(),
                            eligible=bool((d <= TC.R_LOCAL).any()) if len(d) else False))
    return pd.DataFrame(rec), maps


def plan_rt(setname):
    import pickle
    with open(TC.FRAMES, 'rb') as fh:
        f = pickle.load(fh)
    f = f[(f['row'] == 'ours_uf') & (f['set'] == setname) & f['own']].reset_index(drop=True)
    src = RtSrc2(setname)
    mk, mp = src.map_poses()
    from scipy.spatial import cKDTree
    tree = cKDTree(mp[:, :2, 3])
    rec = []
    for r in f.itertuples():
        T = np.asarray(r.truth, float).reshape(4, 4)
        rec.append(dict(set=setname, seq=str(r.seq), frame=int(r.frame), key=int(r.stamp), direction=r.direction,
                        Tq=T.ravel().tolist(), eligible=bool(tree.query(T[:2, 3])[0] <= TC.R_LOCAL)))
    return pd.DataFrame(rec), {'': dict(keys=np.asarray(mk), poses=mp)}


def cmd_plan(a):
    PLAN.mkdir(parents=True, exist_ok=True)
    info = {}
    for i, s in enumerate(SETS):
        q, maps = plan_kitti(s) if s in ('kgl', 'klc') else plan_rt(s)
        rng = np.random.default_rng(SEED + i)
        el = np.flatnonzero(q['eligible'].to_numpy(bool))
        smp = np.sort(rng.choice(el, min(N_SAMPLE, len(el)), replace=False))
        q['sample'] = False
        q.loc[smp, 'sample'] = True
        q.to_parquet(PLAN / f'{s}.parquet')
        np.savez(PLAN / f'{s}_map.npz', **{f'keys_{k}': v['keys'] for k, v in maps.items()},
                 **{f'poses_{k}': v['poses'] for k, v in maps.items()})
        info[s] = dict(queries=len(q), eligible=int(len(el)), sample=int(len(smp)),
                       map_keys={k: int(len(v['keys'])) for k, v in maps.items()})
        print(s, json.dumps(info[s]), flush=True)
    (PLAN / 'info.json').write_text(json.dumps(info, indent=1))


# ---- registration --------------------------------------------------------------------------------------------------
def cmd_run(a):
    q = pd.read_parquet(PLAN / f'{a.set}.parquet')
    z = np.load(PLAN / f'{a.set}_map.npz')
    src = source(a.set)
    kitti = a.set in ('kgl', 'klc')
    maps = {k[5:]: (z[k], z['poses_' + k[5:]]) for k in z.files if k.startswith('keys_')}
    sel = q['sample'].to_numpy(bool) if a.phase == 'sample' else ~q['sample'].to_numpy(bool)
    q = q[sel].sort_values(['seq', 'frame']).reset_index(drop=True)
    mine = np.array_split(np.arange(len(q)), a.nparts)[a.part]
    outd = REG / f'{a.set}_{a.phase}'
    outd.mkdir(parents=True, exist_ok=True)
    mapkeys = {(s if kitti else src.mdrive, int(k)) for s, (ks, _) in maps.items() for k in ks}

    def get(s, k):
        if (str(s), int(k)) in mapkeys:
            return TC.cached(src, s, k)                     # map keyframes: scan cache in OUTR/cache
        import small_gicp                                   # queries: same reduction, not cached
        p = src.scan(s, k).astype(np.float64)
        return small_gicp.voxelgrid_sampling(p, TC.VOX).points()[:, :3].astype(np.float32)

    chunk, t0, n_done = 50, time.time(), 0
    for c0 in range(0, len(mine), chunk):
        f_out = outd / f'p{a.part:02d}_{c0:06d}.parquet'
        idx = mine[c0:c0 + chunk]
        if f_out.exists():
            continue
        recs = []
        for i in idx:
            row = q.iloc[i].to_dict()
            if kitti:
                ks, ps = maps[row['seq']]
                if a.set == 'klc':
                    m = ks < int(row['frame']) - KLC_EXCL
                    ks, ps = ks[m], ps[m]
                msess = row['seq']
            else:
                ks, ps = maps['']
                msess = src.mdrive
            if not row['eligible'] or len(ks) == 0:
                rec = dict(set=a.set, seq=row['seq'], frame=int(row['frame']), key=int(row['key']), n_keys=0,
                           status='no map keyframe within 30 m')
            else:
                try:
                    rec = TC.register(row, ks, ps, ps[:, :2, 3], get, msess, threads=a.threads)
                except Exception as e:  # noqa: BLE001
                    rec = dict(set=a.set, seq=row['seq'], frame=int(row['frame']), key=int(row['key']),
                               status=f'error {type(e).__name__}: {str(e)[:120]}')
            recs.append(rec)
        n_done += len(idx)
        pd.DataFrame(recs).to_parquet(f_out)
        ok = sum(r.get('status') == 'ok' for r in recs)
        print(f'{a.set} {a.phase} part {a.part} {c0 + len(idx)}/{len(mine)} ok {ok}/{len(recs)} '
              f'{(time.time() - t0) / n_done:.2f} s/query', flush=True)


def cmd_merge(a):
    RES.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        q = pd.read_parquet(PLAN / f'{s}.parquet') if (PLAN / f'{s}.parquet').exists() else None
        if q is None:
            continue
        parts = {ph: sorted((REG / f'{s}_{ph}').glob('p*.parquet')) for ph in ('sample', 'rest')}
        r = {ph: (pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None)
             for ph, fs in parts.items()}
        for name, use in (('sample', ['sample']), ('full', ['sample', 'rest'])):
            got = [r[ph] for ph in use if r[ph] is not None]
            if not got:
                continue
            rr = pd.concat(got, ignore_index=True).drop_duplicates(['seq', 'frame'])
            qq = q[q['sample']] if name == 'sample' else q
            m = qq.drop(columns=['set']).merge(rr, on=['seq', 'frame', 'key'], how='left')
            m.to_parquet(RES / f'{s}_{name}.parquet')
            print(s, name, len(m), 'registered', int(m['status'].notna().sum()),
                  m['status'].value_counts(dropna=False).to_dict(), flush=True)


# ---- scoring (after the registration; reads the stored answer rows) ------------------------------------------------
def score_main(a):
    import truth_kitti_rt_score as S
    S.main(a.phase)
    S.tables(a.phase)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('plan')
    b = sp.add_parser('run')
    b.add_argument('set', choices=SETS)
    b.add_argument('phase', choices=['sample', 'rest'])
    b.add_argument('--part', type=int, default=0)
    b.add_argument('--nparts', type=int, default=1)
    b.add_argument('--threads', type=int, default=1)
    sp.add_parser('merge')
    s = sp.add_parser('score')
    s.add_argument('--phase', default='sample', choices=['sample', 'full'])
    a = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run, 'merge': cmd_merge, 'score': score_main}[a.cmd](a)


if __name__ == '__main__':
    main()
