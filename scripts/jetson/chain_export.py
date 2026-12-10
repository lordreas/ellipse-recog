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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default=','.join([*B1, *B2]))
    a = ap.parse_args()
    IN.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(','):
        z, meta = (export_b1 if name in B1 else export_b2)(name)
        np.savez(IN / f'{name}.npz', **z)
        (IN / f'{name}.json').write_text(json.dumps(meta, indent=1, default=str))
        print(f'{name}: {meta["queries"]} queries, {len(z["pts"])} points, stored landmarks {meta["stored_landmarks"]}, '
              f'{(IN / f"{name}.npz").stat().st_size / 1e6:.0f} MB; maps {meta["maps"]}', flush=True)


if __name__ == '__main__':
    main()
