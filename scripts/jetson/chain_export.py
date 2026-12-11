"""Workstation side of the full-chain bench on the Jetson (docs/jetson_chain.md): export of the timing queries, the
map list and the method values. Development sets only; no ground truth leaves this script (the poses of the map entries
of BEVPlace++ and Scan Context are part of their maps; the odometry of the accumulation is the stored GICP odometry).

    WORK_ROOT=... BOREAS_ROOT=... env -u PYTHONPATH uv run python scripts/jetson/chain_export.py [--sets b1_kitti,...]

Sets:
- block 1 (docs/runtime_cuda.md table 10.5a): ``b1_kitti`` (KITTI 13, stage-1 form), ``b1_nclt`` (NCLT 2012-05-26
  against 2012-01-15), ``b1_mulran`` (MulRan Riverside03 against Riverside01): the 400 queries of scripts/runtime/chain.py
  (``query_frames(s, 400)``), the own maps of the chain (``rt_<set>_gpuh`` for front-end (A), ``rt_<set>_gpu`` for (B)),
  linked into this bench's folder so that the quota tables are written here; BEVPlace++ and Scan Context map folders.
- block 2 (docs/scale_lookup.md tables 14.4 and 14.6): ``b2_k13``, ``b2_n0526``: the 400 queries of
  scripts/runtime/scale_chain.py; map steps own / 100 (k13) and own / j100 / jm300 / tj1000 (n0526).

Per query: the levelled float32 scan (the input of every method), the stored landmarks of the query (U's landmark
cache, where it exists; the check of the live front-end) and, for block 1, the earlier views of the accumulation (their
odometry poses and the landmarks the front-end gave for them on this workstation; the assembly is timed on the board,
the earlier views' extraction is not, as in chain.py). Output: WORK_ROOT/demos/jetson/chain/in/<set>.npz and .json.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('spires_baselines', 'kitti_baselines', 'lidar_benchmarks', 'scale_lookup', 'runtime'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))       # 'bench' = scripts/scale_lookup/bench.py


def _load(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CB = _load('chain_bench', HERE / 'chain_bench.py')         # the bench of the board (rule A copy, WORK_ROOT)
WORK = CB.WORK

CH = WORK / 'demos' / 'jetson' / 'chain'
IN = CH / 'in'
LINK = CH / 'maps' / 'link'
OPTS = ('fast_nms', 'lmrule_only', 'lm_counts', 'regroup_f32', 'fit_once', 'overlap', 'views_one_wait')
B1 = {'b1_kitti': ('kitti', 'k13'), 'b1_nclt': ('nclt', 'n0526'), 'b1_mulran': ('mulran', None)}
B2 = {'b2_k13': ('k13', ('own', '100')), 'b2_n0526': ('n0526', ('own', 'j100', 'jm300', 'tj1000'))}
N = 400


def relw(p: Path) -> str:
    """Path relative to WORK_ROOT without resolving links (the link folders are part of the copy)."""
    return str(Path(p).absolute().relative_to(WORK.absolute()))


def pack(arrs):
    """List of (n_i, ...) arrays -> (concatenation, offsets)."""
    off = np.r_[0, np.cumsum([len(a) for a in arrs])].astype(np.int64)
    return (np.concatenate(arrs) if arrs else np.zeros((0, 3), np.float32)), off


def rule_a_samples(qs):
    """Samples of the two map statistics of rule A (map_null.file_rule of the own map's map-only runs)."""
    import bench as B
    import map_null as MN
    f = B.OUT / 'null' / f'{qs}_q256.npz'
    r = MN.file_rule(np.load(f))
    ok = np.isfinite(r['best'])
    return dict(ra_best=np.asarray(r['best'][ok], float), ra_lead=np.asarray(r['lead'][ok], float)), str(f)


def check_tail(z):
    """The bench's copy of map_null.tail_model / tail_p gives the same p-values (grid of 2,000 values)."""
    import map_null as MN
    for k in ('ra_best', 'ra_lead'):
        x = np.linspace(-5, float(np.max(z[k])) * 3 + 10, 2000)
        a = MN.tail_p(x, MN.tail_model(z[k]))
        b = CB.tail_p(x, CB.tail_model(z[k]))
        assert np.array_equal(a, b), k


def link_map(wd: Path, ecfg, sel) -> Path:
    import bench as B
    return B.link_dir(wd, ecfg, sel, root=LINK)


def stored_landmarks(ext, D, seq, frames):
    """U's landmark cache of each query (positions and types) where it exists."""
    from lc import _frame
    xyz, tag, has = [], [], []
    for i in frames:
        uid = D.uid(seq, int(i))
        if ext.path(uid).exists():
            lm = ext(_frame(uid, np.zeros((0, 3), np.float32)))
            xyz.append(np.asarray(lm.xyz))
            tag.append(np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
            has.append(True)
        else:
            xyz.append(np.zeros((0, 3), np.float32))
            tag.append(np.zeros(0, np.int8))
            has.append(False)
    x, off = pack(xyz)
    return dict(st_xyz=x, st_tag=np.concatenate(tag), st_off=off, st_has=np.asarray(has))


def scans(D, seq, frames):
    pts, off = pack([np.asarray(D.scan(seq, int(i)), np.float32) for i in frames])
    return dict(pts=pts, off=off)


def export_b1(name):
    import chain as C
    import lc as L
    from ellipse_recog.landmarks.base import make_extractor
    s, qs = B1[name]
    q, D = C.SETS[s], C.dset(s)
    frames = np.asarray(C.query_frames(s, N), np.int64)
    z = dict(frames=frames, uids=np.array([D.uid(q['qseq'], int(i)) for i in frames]))
    z.update(scans(D, q['qseq'], frames))
    z.update(stored_landmarks(L.unified('ours_u', q['data']).m.extract, D, q['qseq'], frames))
    # accumulation: odometry poses, path, the earlier views of every query and their landmarks per front-end
    A = L.Accum(None, D, q['qseq'], C.odometry(s))
    views = sorted({j for i in frames for j in A.views(int(i))})
    z.update(acc_P=A.P, acc_path=A.path, acc_step=np.float64(A.STEP), acc_lmax=np.float64(A.LMAX),
             acc_cap=np.int64(A.CAP), acc_maxq=np.int64(A.MAXQ), acc_views=np.asarray(views, np.int64))
    params, maps = {}, {}
    for fe in ('gpuh', 'gpu'):
        p = C.ours_params(s, fe, 'subf', OPTS)
        p['gpu']['gpu_memory_gb'] = 10.0                           # as the stored runs (bench --gpu-gb 10)
        params[fe] = p
        m = C.make_ours(s, fe, 'subf', OPTS)
        maps[fe] = relw(link_map(C.map_dir(s, fe), m.ecfg, m._map_select()))
        spec = copy.deepcopy(p['live_frontend'])
        ex = make_extractor(spec.pop('kind'), **spec)
        xyz, sal, size, tag, kinds = [], [], [], [], set()
        for j in views:
            lm = ex.extract(C.frame(D.uid(q['qseq'], int(j)), D.scan(q['qseq'], int(j))))
            assert lm.tag is not None, 'U landmarks carry their types'
            xyz.append(np.asarray(lm.xyz))
            sal.append(np.asarray(lm.saliency))
            size.append(np.asarray(lm.size))
            tag.append(np.asarray(lm.tag))
            kinds.add(lm.kind)
        x, off = pack(xyz)
        z.update({f'v_{fe}_xyz': x, f'v_{fe}_off': off, f'v_{fe}_sal': np.concatenate(sal),
                  f'v_{fe}_size': np.concatenate(size), f'v_{fe}_tag': np.concatenate(tag),
                  f'v_{fe}_kind': np.array(sorted(kinds)[0] if kinds else '')})
        print(f'{name} {fe}: {len(views)} earlier views, {len(x)} landmarks', flush=True)
        del ex
    ra = None
    if qs:
        smp, ra = rule_a_samples(qs)
        z.update(smp)
        check_tail(smp)
    # BEVPlace++ and Scan Context: map folders, entries the queries may see, map poses of Scan Context
    bev_wd = Dm_out(q['bev']) / 'desc' / 'bevplace' / q['mseq']
    sc_wd = Dm_out(q['bev']) / 'desc' / 'sc' / q['mseq']
    if q['data'] == 'kitti':                                      # lc.Table: every frame; the first n are searched
        ent = np.arange(D.n(q['mseq']))
        n_vis = len(C.map_frames(s))
    else:
        ent = D.sampled(q['mseq'])
        n_vis = len(ent)
    z['sc_poses'] = D.poses(q['mseq'])[ent]                       # map entries of Scan Context (map data)
    bz = np.load(bev_wd / 'bevplace.npz')
    assert np.allclose(bz['poses'], D.poses(q['mseq'])[ent]), 'BEVPlace++ map poses'
    meta = dict(name=name, block=1, set=s, qseq=q['qseq'], mseq=q['mseq'], queries=len(frames), params=params,
                maps=maps, rule_a=ra, opts=OPTS, bev=dict(wd=relw(bev_wd), n=int(n_vis), entries=int(len(ent))),
                sc=dict(wd=relw(sc_wd), n=int(n_vis), entries=int(len(ent))),
                stored_landmarks=int(z['st_has'].sum()),
                stored_runs=dict(ws_table='docs/runtime_cuda.md table 10.5a, round _final2'))
    return z, meta


def Dm_out(sub):
    import data as Dm
    return Dm.OUT / sub


def layout_equal(a: Path, b: Path) -> bool:
    """Two layout files hold the same arrays (all but the source record)."""
    za, zb = np.load(a), np.load(b)
    ka = sorted(k for k in za.files if k != 'source')
    if ka != sorted(k for k in zb.files if k != 'source'):
        return False
    return all(np.array_equal(za[k], zb[k]) for k in ka)


def export_b2(name):
    import bench as B
    import scale_chain as SC
    from lc import _frame  # noqa: F401
    qs, steps = B2[name]
    q = B.QSETS[qs]
    D = B.source(qs)
    frames = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    frames = np.asarray(frames[np.linspace(0, len(frames) - 1, N).astype(int)], np.int64)
    z = dict(frames=frames, uids=np.array([str(int(i)) for i in frames]))       # scale_chain: uid = frame number
    z.update(scans(D, q['qseq'], frames))
    z.update(stored_landmarks(B.method(qs).m.extract, D, q['qseq'], frames))
    smp, ra = rule_a_samples(qs)
    z.update(smp)
    check_tail(smp)
    from ellipse_recog.api import make_method
    p = SC.params(qs, 'x8')
    m = make_method(p['method'], {k: v for k, v in p.items() if k != 'method'})
    maps = {}
    for st in steps:
        wd = B.step_dir(qs, st)
        if B.MS in wd.parents:
            wd = B.link_dir(wd, m.ecfg, m._map_select())             # the folder of the stored runs (bench, scale_chain)
        maps[st] = relw(wd)
    note = {}
    if qs == 'n0526' and 'j100' in steps:
        # the 100 km step as the joint map built from the parts (thin engine cache) instead of the union cache (6.5 GB):
        # the same quota table (all arrays equal) and the same answers (docs/scale_lookup.md section 12.2)
        from ellipse_recog.gpu.layout_cache import layout_path
        from ellipse_recog.methods.ours_engine import engine_cache_path
        a = layout_path(engine_cache_path(B.link_dir(B.step_dir(qs, '100'), m.ecfg, m._map_select()), m.ecfg,
                                          m._map_select()), m.ecfg.hash_radius, 'subq256e')
        b = layout_path(engine_cache_path(B.step_dir(qs, 'j100'), m.ecfg, m._map_select()), m.ecfg.hash_radius,
                        'subq256e')
        eq = layout_equal(a, b)
        note['j100'] = dict(layout_100=relw(a), layout_j100=relw(b), arrays_equal=bool(eq))
        print(f'quota table of 100 and j100: arrays equal {eq}', flush=True)
    meta = dict(name=name, block=2, set=qs, qseq=q['qseq'], mseq=q['mseq'], queries=len(frames),
                params={'gpuh': SC.params(qs, 'x8')}, maps=maps, rule_a=ra, opts=OPTS, notes=note,
                stored_landmarks=int(z['st_has'].sum()),
                stored_runs={st: f'demos/scale_lookup/chain16/{qs}/{"100" if st == "j100" else st}' for st in steps})
    return z, meta


# ---- accumulation sets of the x8 timing (lead's task of 2026-12-11) --------------------------------------------------
# rule A of each map (docs/map_null.md sections 13 and 15): single-scan statistics ('final') and the statistics of
# accumulated map views ('final_accrw', window exclusion); both already reduced to the best count and the lead per view
MN_OUT = Path('demos') / 'lidar_benchmarks' / 'map_null'
STATS = {'b1_kitti': (None, None),                  # no map-only runs of accumulated views of the stage-1 map of KITTI 13
         'b1_nclt': (None, 'bg_final_accrw/nclt/lm_test2_d30_t5.npz'),
         'b1_mulran': ('bg_final/mulran/ours_u_Riverside01_d30_t5.npz',
                       'bg_final_accrw/mulran/ours_u_Riverside01_d30_t5.npz'),
         'b4_sejong': ('bg_final/mulran/ours_u_Sejong01_d30_t5.npz', 'bg_final_accrw/mulran/ours_u_Sejong01_d30_t5.npz'),
         'b5_n0526a': (None, 'bg_final_accrw/nclt/lm_test2_d30_t5.npz')}
B4 = ('b4_sejong',)
B5 = ('b5_n0526a',)


def reduced_stats(rel_path: str, prefix: str) -> dict:
    """The samples of rule A from a map-only file that holds 'best' and 'lead' per view (as accum_run.py reads it)."""
    z = np.load(WORK / MN_OUT / rel_path)
    ok = np.isfinite(z['best'])
    out = {f'{prefix}_best': np.asarray(z['best'][ok], float), f'{prefix}_lead': np.asarray(z['lead'][ok], float)}
    check_tail({'ra_best': out[f'{prefix}_best'], 'ra_lead': out[f'{prefix}_lead']})
    return out


def add_stats(name, z, meta):
    """Rule-A samples of the set: single scan (ra_*; kept where the export already has them) and accumulation (ra_acc_*)."""
    single, acc = STATS.get(name, (None, None))
    if single and 'ra_best' not in z:
        z.update(reduced_stats(single, 'ra'))
        meta['rule_a'] = str(MN_OUT / single)
    if acc:
        z.update(reduced_stats(acc, 'ra_acc'))
        meta['rule_a_acc'] = str(MN_OUT / acc)


def acc_views(z, A, D, seq, frames, specs: dict, uid):
    """Odometry poses, path and the earlier views of every query with their landmarks per front-end (``specs``: front-end
    name -> live_frontend values); the views' landmarks of the front-end on this workstation."""
    from lc import _frame
    from ellipse_recog.landmarks.base import make_extractor
    views = sorted({j for i in frames for j in A.views(int(i))})
    z.update(acc_P=A.P, acc_path=A.path, acc_step=np.float64(A.STEP), acc_lmax=np.float64(A.LMAX),
             acc_cap=np.int64(A.CAP), acc_maxq=np.int64(A.MAXQ), acc_views=np.asarray(views, np.int64))
    for fe, spec in specs.items():
        spec = copy.deepcopy(spec)
        ex = make_extractor(spec.pop('kind'), **spec)
        xyz, sal, size, tag, kinds = [], [], [], [], set()
        for j in views:
            lm = ex.extract(_frame(uid(j), D.scan(seq, int(j))))
            assert lm.tag is not None, 'U landmarks carry their types'
            xyz.append(np.asarray(lm.xyz))
            sal.append(np.asarray(lm.saliency))
            size.append(np.asarray(lm.size))
            tag.append(np.asarray(lm.tag))
            kinds.add(lm.kind)
        x, off = pack(xyz)
        z.update({f'v_{fe}_xyz': x, f'v_{fe}_off': off, f'v_{fe}_sal': np.concatenate(sal),
                  f'v_{fe}_size': np.concatenate(size), f'v_{fe}_tag': np.concatenate(tag),
                  f'v_{fe}_kind': np.array(sorted(kinds)[0] if kinds else '')})
        print(f'{fe}: {len(views)} earlier views, {len(x)} landmarks', flush=True)


def export_b4(name):
    """MulRan Sejong: map Sejong01, the 400 queries of Sejong02 of the stored timing run (ours_ufa, ``--sample 400``)."""
    import chain as C
    import data as Dm
    import lc as L
    import xs as X
    from ellipse_recog.api import make_method
    D, qseq, mseq = Dm.dataset('mulran'), 'Sejong02', 'Sejong01'
    stored = Dm.OUT / 'mulran_xs' / 'runs' / 'ours_ufa' / f'{qseq}_own_time.jsonl'
    frames = np.asarray([json.loads(x)['frame'] for x in stored.read_text().splitlines()], np.int64)
    z = dict(frames=frames, uids=np.array([D.uid(qseq, int(i)) for i in frames]))
    z.update(scans(D, qseq, frames))
    z.update(stored_landmarks(L.unified('ours_ufa', 'mulran').m.extract, D, qseq, frames))
    C.SETS['sejong'] = dict(cfg='ours_u_car')
    p = C.ours_params('sejong', 'gpuh', 'subf', OPTS)
    p['gpu']['gpu_memory_gb'] = 10.0
    m = make_method(p['method'], {k: v for k, v in p.items() if k != 'method'})
    wd = X.out_root('mulran') / 'maps' / 'ours_u' / f'ours_u_{mseq}' / 'map'      # xs.py: the map of ours_uf / ours_ufa
    maps = {'gpuh': relw(link_map(wd, m.ecfg, m._map_select()))}
    rel = X.odometry_at(D, X.out_root('mulran'), qseq, L.Accum.need(D, qseq, D.sampled(qseq), D.n(qseq)))  # as xs.py
    acc_views(z, L.Accum(None, D, qseq, rel), D, qseq, frames, {'gpuh': p['live_frontend']},
              lambda j: D.uid(qseq, int(j)))
    meta = dict(name=name, block=1, set='sejong', qseq=qseq, mseq=mseq, queries=len(frames), params={'gpuh': p},
                maps=maps, rule_a=None, opts=OPTS, stored_landmarks=int(z['st_has'].sum()),
                stored_runs=dict(acc=str(stored.relative_to(WORK)),
                                 acc_all=str((stored.parent / f'{qseq}_own.jsonl').relative_to(WORK)),
                                 single_all=str((stored.parent.parent / 'ours_uf' / f'{qseq}_own.jsonl').relative_to(WORK))))
    add_stats(name, z, meta)
    return z, meta


def export_b5(name):
    """n0526 with accumulation at map size (docs/scale_robust.md 2c, scripts/selectivity/accum_run.py): the 400 queries of
    block 2 (a subset of the 1,000 of accum_run.py), maps own, 100 km, 1,000 km as accum_run.py loads them."""
    import bench as B
    import lc as L
    import scale_chain as SC
    import xs as X
    from ellipse_recog.api import make_method
    qs, seq = 'n0526', '2012-05-26'
    D = B.source(qs)
    all_frames = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    frames = np.asarray(all_frames[np.linspace(0, len(all_frames) - 1, N).astype(int)], np.int64)
    z = dict(frames=frames, uids=np.array([str(int(i)) for i in frames]))
    z.update(scans(D, seq, frames))
    z.update(stored_landmarks(B.method(qs).m.extract, D, seq, frames))
    p = SC.params(qs, 'x8')
    m = make_method(p['method'], {k: v for k, v in p.items() if k != 'method'})
    maps = {}
    for st, wd in (('own', B.step_dir(qs, 'own')), ('100', B.step_dir(qs, '100')),
                   ('1000', B.OUT / 'maps' / 'joint' / 'ours_u_t_nclt0204_j1000' / 'map')):
        if B.MS in wd.parents:
            wd = B.link_dir(wd, m.ecfg, m._map_select())                 # accum_run.py: the bench's link folder
        maps[st] = relw(wd)
    rel = X.odometry_at(D, X.out_root('nclt'), seq, L.Accum.need(D, seq, all_frames, D.n(seq)))   # as accum_run.py
    acc_views(z, L.Accum(None, D, seq, rel), D, seq, frames, {'gpuh': p['live_frontend']}, lambda j: D.uid(seq, int(j)))
    meta = dict(name=name, block=2, set=qs, qseq=seq, mseq='2012-01-15', queries=len(frames), params={'gpuh': p},
                maps=maps, rule_a=None, opts=OPTS, stored_landmarks=int(z['st_has'].sum()),
                stored_runs={st: f'demos/selectivity/robust/acc_{st}.jsonl' for st in maps})
    add_stats(name, z, meta)
    return z, meta


B6 = {'b6_k13q': ('k13', 'b2_k13'), 'b6_n0526q': ('n0526', 'b2_n0526')}


def export_b6(name):
    """Quota ablation (docs/scale_lookup.md section 15): the 400 timing queries of block 2 (arrays of its export), the maps
    own / 100 / 300 / 1,000 km through the link folders of scripts/scale_lookup/quota.py (all quota tables there), and
    the rule-A samples of every quota (256: q256; 512: sub512, the same entries; 128: the study's map-only runs)."""
    import map_null as MN
    qs, base = B6[name]
    sys.path.insert(0, str(REPO / 'scripts' / 'scale_lookup'))
    import quota as QA
    with np.load(IN / f'{base}.npz', allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    meta = json.loads((IN / f'{base}.json').read_text())
    maps = {st: relw(QA.link(qs, st)) for st in ('own', '100', '300', '1000')
            if (QA.stored_dir(qs, st) / 'landmarks.npz').exists()}            # k13 has no 1,000 km map
    for q in QA.QUOTAS:
        r = MN.file_rule(np.load(QA.null_file(qs, q)))
        ok = np.isfinite(r['best'])
        z[f'ra_q{q}_best'], z[f'ra_q{q}_lead'] = np.asarray(r['best'][ok], float), np.asarray(r['lead'][ok], float)
        check_tail({'ra_best': z[f'ra_q{q}_best'], 'ra_lead': z[f'ra_q{q}_lead']})
    assert np.array_equal(z['ra_q256_best'], z['ra_best'])
    meta.update(name=name, maps=maps, rule_a_quota={q: str(QA.null_file(qs, q)) for q in QA.QUOTAS},
                stored_runs={}, notes={})
    return z, meta


def add_rule(name):
    """Adds the rule-A samples of STATS to an existing export (block 1), the other arrays unchanged."""
    with np.load(IN / f'{name}.npz', allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    meta = json.loads((IN / f'{name}.json').read_text())
    add_stats(name, z, meta)
    np.savez(IN / f'{name}.npz', **z)
    (IN / f'{name}.json').write_text(json.dumps(meta, indent=1, default=str))
    print(f'{name}: rule A single {meta.get("rule_a")}, accumulation {meta.get("rule_a_acc")}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default=','.join([*B1, *B2]))
    ap.add_argument('--add-rule', action='store_true', help='block 1: add the rule-A samples of STATS to the exports')
    a = ap.parse_args()
    IN.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(','):
        if a.add_rule:
            add_rule(name)
            continue
        z, meta = {**{k: export_b1 for k in B1}, **{k: export_b2 for k in B2}, **{k: export_b4 for k in B4},
                   **{k: export_b5 for k in B5}, **{k: export_b6 for k in B6}}[name](name)
        np.savez(IN / f'{name}.npz', **z)
        (IN / f'{name}.json').write_text(json.dumps(meta, indent=1, default=str))
        print(f'{name}: {meta["queries"]} queries, {len(z["pts"])} points, stored landmarks {meta["stored_landmarks"]}, '
              f'{(IN / f"{name}.npz").stat().st_size / 1e6:.0f} MB; maps {meta["maps"]}', flush=True)


if __name__ == '__main__':
    main()
