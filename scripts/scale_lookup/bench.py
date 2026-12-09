"""Size bench of the lookup (docs/scale_lookup.md): development queries against their own map plus the distractor
parts of the map-size study (docs/lidar_benchmarks.md part D), at own map, 10, 30, 100 km (and more), with the
options of the triple kernels that bound the work per query.

  bench.py prep --qset Q                 query frames, landmark caches (ground truth: the evaluation file only)
  bench.py maps --qset Q [--steps ...]   own map and joint maps of the steps (k13; n0526 reuses the study's maps)
  bench.py run --qset Q --step S --variants v1,v2 [--limit N]
  bench.py eval [--qset Q]               tables (found / near / wrong / distractor / out-of-map, both forms)

Query sets (development only): k13 = KITTI 13 in the stage-1 form (map frames 0-1416 at 2 m keyframes, queries 1,000
evenly spread over frames 1617-3280; docs/kitti_baselines.md 1.1; SemanticKITTI poses); n0526 = NCLT 2012-05-26 (one
query per 1 m, 1,000 evenly spread) against the 2012-01-15 map. Distractors: the parts of the study's plan
(kitti00/all for k13: no KITTI part; nclt0204/all for n0526: no NCLT part); steps x<km>: the distractor parts only
(own map removed): every answer is a false positive. Method U (configs/lidar_benchmarks/unified.toml, the sensor
values of the query's data set; theta and delta of unified_frozen.json applied in the evaluation, as the study).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('mapsize', 'lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import data as Dm  # noqa: E402
import parts as Pa  # noqa: E402

MS = Dm.MAIN / 'data' / 'work' / 'demos' / 'mapsize'
OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'scale_lookup'
# folder of the linked maps of other studies (layout files of other radii or orders are written there); another study
# can keep its own (docs/selector.md: SL_LINK_ROOT = the selector's folder)
LINK = Path(os.environ.get('SL_LINK_ROOT', str(OUT / 'maps' / 'link')))
SELMODELS = Dm.MAIN / 'data' / 'work' / 'demos' / 'selector' / 'models'    # option query_select (docs/selector.md)
N_Q = 1000
QSETS = {
    'k13': dict(data='kitti', qseq='13', mseq='13', pair='ours_u/kitti', plan='kitti00/all', study='kitti00'),
    'n0526': dict(data='nclt', qseq='2012-05-26', mseq='2012-01-15', pair='ours_u/nclt', plan='nclt0204/all',
                  study='nclt0204'),
    # TEST query sets of the map-size study (docs/lidar_benchmarks.md part D): the study's 1,000 queries, own maps and
    # joint maps; one run of the frozen design D1 only (docs/scale_lookup.md, section 10), no tuning
    't_kitti00': dict(data='kitti', qseq='00', mseq='00', pair='ours_u/kitti', plan='kitti00/all', study='kitti00',
                      test=True),
    't_dcc02': dict(data='mulran', qseq='DCC02', mseq='DCC01', pair='ours_u/mulran_xs', plan='dcc02/all',
                    study='dcc02', test=True),
    't_nclt0204': dict(data='nclt', qseq='2012-02-04', mseq='2012-01-15', pair='ours_u/nclt', plan='nclt0204/all',
                       study='nclt0204', test=True),
}

# variants: engine.extra overrides (`extra`), list length (`groups`), query cap (`query_cap`), the strongest N top-view
# corners of the query (`tv_cap`, the `topview_cap` rule of frontend_cuda), query objects only (`objects_only`), the
# anytime loop (`anytime`: budgets; theta and delta of the query set's frozen pair)
VARIANTS = {
    'U': {},
    'Us': dict(extra=dict(scale_stats=True)),
}


def fname(v: str) -> str:
    """File stem of a variant name ('/' is not allowed in a file name)."""
    return v.replace('/', '_')


def variant(name: str) -> dict:
    """Named variants plus a small grammar: key=value pairs joined by '+', e.g. 'B2e7' or 'budget=2e7+order=span'."""
    if name in VARIANTS:
        return VARIANTS[name]
    v = dict(extra=dict(scale_stats=True))
    for part in name.split('+'):
        k, _, val = part.partition('=')
        if k == 'budget':
            v['extra']['probe_budget'] = int(float(val))
        elif k == 'order':
            v['extra']['probe_order'] = val
        elif k == 'keep':
            v['extra']['probe_keep'] = [float(a) for a in val.split('/')]
        elif k == 'ccap':
            v['extra']['cell_cap'] = int(float(val))
        elif k == 'anyx':                       # general steps: tokens c<cell cap> r<radius> b<probe budget>
            keys = dict(c='cell_cap', r='test_radius', b='probe_budget', k='bucket_budget', s='cell_skip')
            st = []
            for b in val.split('/'):
                d = {}
                for tok in re.findall(r'[crbks][0-9.e]+', b):
                    x = float(tok[1:])
                    d[keys[tok[0]]] = x if tok[0] == 'r' else (int(x) or None)
                st.append(d)
            v['anytime'] = st
        elif k == 'skip':
            v['extra']['cell_skip'] = int(float(val))
        elif k == 'bb':
            v['extra']['bucket_budget'] = int(float(val))
        elif k == 'anyb':                       # steps of the bucket budget b1/b2/...; 0 = no budget
            v['anytime'] = [dict(bucket_budget=int(float(b)) or None) for b in val.split('/')]
        elif k == 'r':
            v['extra']['test_radius'] = float(val)
        elif k == 'G':
            v['groups'] = int(val)
        elif k == 'qcap':
            v['query_cap'] = int(val)
        elif k == 'tv':
            v['tv_cap'] = int(val)
        elif k == 'obj':
            v['objects_only'] = True
        elif k == 'any':                        # budgets b1/b2/...; 0 = no budget
            v['anytime'] = [int(float(b)) for b in val.split('/')]
        elif k == 'anyr':                       # two-pass radius: r1/r2/... (no budget), or r@budget steps
            st = []
            for b in val.split('/'):
                r_, _, bud = b.partition('@')
                st.append(dict(test_radius=float(r_) if float(r_) < 0.8 else None,
                               probe_budget=int(float(bud)) if bud else None))
            v['anytime'] = st
        elif k == 'anyc':                       # steps cap@budget/...: cell cap and probe budget per step (0 = off)
            st = []
            for b in val.split('/'):
                c_, _, bud = b.partition('@')
                st.append(dict(cell_cap=int(float(c_)) or None, probe_budget=int(float(bud)) if bud and float(bud) > 0
                               else None))
            v['anytime'] = st
        elif k == 'mcap':
            v['max_candidates'] = int(float(val))
        elif k == 'norule':                     # the decision of the vote (no count rule): the old vote-rule variant
            v['norule'] = True
        elif k == 'member':                     # member_cap of ours_gpu (room of the member tables; exact)
            v['member_cap'] = int(float(val))
        elif k == 'code':                       # option attr_filter (docs/tuple_selectivity.md): shape code, summed <= K
            v.setdefault('attr', {}).update(code_sum=int(val), spread=1)
        elif k == 'ck':                         # option attr_filter: the query codes in one CUDA kernel
            v.setdefault('attr', {})['kernel'] = True
        elif k == 'type':                       # option attr_filter: the same landmark type in each pair
            v.setdefault('attr', {})['type'] = True
        elif k == 'sel':                        # option query_select (docs/selector.md): span, rare or a model file
            val, _, beta = val.partition('@')    # model@beta: with the cost term beta
            v['extra']['query_select'] = dict(rule=val) if val in ('span', 'rare') else \
                dict(rule='model', model=str(SELMODELS / f'{val}.npz'), **({'cost': float(beta)} if beta else {}))
        else:
            raise ValueError(f'unknown variant key {k!r} in {name!r}')
    return v


# ---- query sets -----------------------------------------------------------------------------------------------------
def source(qs):
    return Pa.source(QSETS[qs]['data'])


def query_frames(qs, limit=0):
    q = QSETS[qs]
    D = source(qs)
    if q.get('test'):                              # the study's queries (mapsize.queries)
        import mapsize as Ms
        return Ms.queries(q['study'], limit)
    if q['data'] == 'kitti':
        import kitti as K
        f = K.query_frames(q['qseq'])
    else:
        f = D.sampled(q['qseq'])
    f = f[np.linspace(0, len(f) - 1, min(N_Q, len(f))).astype(int)]
    return f[np.linspace(0, len(f) - 1, limit).astype(int)] if limit else f


def map_frames(qs):
    q = QSETS[qs]
    D = source(qs)
    if q.get('test'):
        import mapsize as Ms
        return Ms.own_map_frames(q['study'])
    if q['data'] == 'kitti':
        import kitti as K
        return K.map_frames(q['mseq'])
    return np.arange(D.n(q['mseq']))


def method(qs):
    import lc as L
    return L.unified('ours_u', QSETS[qs]['data'])


def cmd_prep(a):
    """Query frames and their landmarks (the method's landmark cache; computed where missing). The evaluation file
    (ground truth, distances to the map) is written apart and read only by ``eval``."""
    qs = a.qset
    q = QSETS[qs]
    D = source(qs)
    f = query_frames(qs)
    m = method(qs)
    ex = m.m.extract
    from lc import _frame
    t0 = time.perf_counter()
    miss = 0
    for i in f:
        uid = D.uid(q['qseq'], int(i))
        if not ex.path(uid).exists():
            miss += 1
            ex(_frame(uid, D.scan(q['qseq'], int(i))))
    d = OUT / 'queries'
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f'{qs}_frames.npy', f)
    # evaluation only: truth of the queries, map keyframe positions (positives), own-map box
    P = D.poses(q['qseq'])
    kf = Dm.keyframes(D.poses(q['mseq']), map_frames(qs), 2.0)
    M = D.poses(q['mseq'])
    from scipy.spatial import cKDTree
    if q['data'] == 'kitti' or q.get('test'):
        dist = cKDTree(M[map_frames(qs), :3, 3]).query(P[f, :3, 3])[0]        # every map frame (kitti_baselines 1.1)
    else:
        dist = cKDTree(M[kf, :3, 3]).query(P[f, :3, 3])[0]
    box = [M[kf, :2, 3].min(0).tolist(), M[kf, :2, 3].max(0).tolist()]
    np.savez(d / f'{qs}_eval.npz', T=P[f], dist=dist, box=np.asarray(box))
    print(f'{qs}: {len(f)} queries, {miss} landmark sets computed ({time.perf_counter() - t0:.0f} s); positives within 5 m '
          f'{int((dist < 5).sum())}; own box {np.round(box, 1).tolist()}', flush=True)


def load_queries(qs, limit=0):
    """(frames, uids, landmarks) of the query set (landmarks from the method's cache)."""
    q = QSETS[qs]
    D = source(qs)
    f = np.load(OUT / 'queries' / f'{qs}_frames.npy')
    if limit:
        f = f[np.linspace(0, len(f) - 1, limit).astype(int)]
    m = method(qs)
    from lc import _frame
    lms = []
    for i in f:
        uid = D.uid(q['qseq'], int(i))
        path = m.m.extract.path(uid)
        if not path.exists():
            raise SystemExit(f'{uid}: no landmark cache (run prep)')
        lms.append(m.m.extract(_frame(uid, np.zeros((0, 3), np.float32))))
    return f, lms


# ---- maps -----------------------------------------------------------------------------------------------------------
def plan(qs):
    return json.loads((MS / 'plan.json').read_text())[QSETS[qs]['plan']]


def own_dir(qs):
    q = QSETS[qs]
    if qs == 'n0526':
        return MS / 'parts' / 'ours_u_nclt' / 'ours_u_nclt_own_nclt0204' / 'map'
    if q.get('test'):
        return MS / 'parts' / f'ours_u_{q["data"]}' / f'ours_u_{q["data"]}_own_{q["study"]}' / 'map'
    return OUT / 'parts' / f'ours_u_{q["data"]}' / f'ours_u_{q["data"]}_own_{qs}' / 'map'


def objects_only(src: Path, dst: Path, ecfg, sel):
    """Objects-only copy of a U landmark map (tag 0; observations of dropped landmarks get owner -1) and its engine cache
    (map triples formed again among the objects of each view, then the stop list): the map of the objects-only
    ablation of docs/unified_method.md (the U map merges objects and corners apart, so its objects are those of the
    ablation map)."""
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    if engine_cache_path(dst, ecfg, sel).exists():
        return dst
    lm = LandmarkMap.load(src / 'landmarks.npz')
    keep = np.ones(len(lm.xyz), bool) if lm.tag is None else np.asarray(lm.tag) == 0
    new = np.full(len(keep), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))
    own = lm.obs_owner.astype(np.int64)
    own = np.where(own >= 0, new[np.maximum(own, 0)], -1)
    om = LandmarkMap(lm.xyz[keep], lm.saliency[keep], lm.size[keep], lm.n_obs[keep], {}, lm.keyframes, lm.kind,
                     lm.obs_kf, own.astype(np.int32), np.zeros(int(keep.sum()), np.int8))
    dst.mkdir(parents=True, exist_ok=True)
    om.save(dst / 'landmarks.npz')
    build_engine(dst, ecfg, sel, gpu=False)
    (dst / '.built').write_text('ok')
    return dst


def cmd_objmaps(a):
    """Objects-only maps of the steps (own and joint): every block made objects-only, then the union."""
    import mapsize as Ms
    qs = a.qset
    q = QSETS[qs]
    m = method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    pre = f'ours_u_{q["data"]}'
    t0 = time.perf_counter()
    own = objects_only(own_dir(qs), OUT / 'parts_obj' / pre / f'own_{qs}' / 'map', ecfg, sel)
    print(f'own objects-only: {time.perf_counter() - t0:.0f} s', flush=True)
    pl = plan(qs)
    for st in a.steps.split(','):
        sw = OUT / 'maps' / 'ours_uo' / f'ours_uo_{qs}_all_{st}' / 'map'
        if (sw / '.built').exists():
            continue
        out_map = st.startswith('x')
        blocks = [] if out_map else [(own, np.eye(4), False)]
        for p in pl['steps'][st.lstrip('x')]:
            kf = Ms.part_frames(p)
            name = Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf))
            src = MS / 'parts' / pre / name / 'map'
            t1 = time.perf_counter()
            wd = objects_only(src, OUT / 'parts_obj' / pre / name / 'map', ecfg, sel)
            print(f'  {name}: {time.perf_counter() - t1:.0f} s', flush=True)
            blocks.append((wd, Ms._place(dict(G=Ms.G_of(p), mirror=p['mirror'])), bool(p['mirror'])))
        sw.mkdir(parents=True, exist_ok=True)
        union2(blocks, sw, ecfg, sel)
        (sw / '.built').write_text('ok')
        print(f'{st}: {len(blocks)} blocks, {time.perf_counter() - t0:.0f} s', flush=True)


def step_dir(qs, step):
    """Map folder of a step: own, <km>, x<km> (distractors only: the study's maps), m<km> (more than the plan holds:
    the plan's parts and mirrored copies of them, see ``mirror_parts``)."""
    q = QSETS[qs]
    if qs == 'n0526' and step.lstrip('x').startswith('tj'):   # the stored joint maps of the test set nclt0204: the
        return joint_dir('t_nclt0204', step.replace('tj', 'j'))  # same own map (NCLT 2012-01-15) as n0526
    if step.startswith('j') or step.startswith('xj'):  # joint maps built from the parts of a plan (cmd_joint)
        return joint_dir(qs, step)
    if step.startswith('o_'):                      # objects-only maps (cmd_objmaps)
        st = step[2:]
        if st == 'own':
            return OUT / 'parts_obj' / f'ours_u_{q["data"]}' / f'own_{qs}' / 'map'
        return OUT / 'maps' / 'ours_uo' / f'ours_uo_{qs}_all_{st}' / 'map'
    if step == 'own':
        return own_dir(qs)
    if step.startswith('x') and step[1:] in ('10', '30', '100'):
        return MS / 'maps' / 'ours_u' / f'ours_u_{q["study"]}_all_{step}' / 'map'
    if (qs == 'n0526' or q.get('test')) and step in ('10', '30', '100'):
        return MS / 'maps' / 'ours_u' / f'ours_u_{q["study"]}_all_{step}' / 'map'
    return OUT / 'maps' / 'ours_u' / f'ours_u_{qs}_all_{step}' / 'map'


def cmd_maps(a):
    import mapsize as Ms
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    qs = a.qset
    q = QSETS[qs]
    D = source(qs)
    m = method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    own = own_dir(qs)
    if not (own / '.built').exists():
        kf = Dm.keyframes(D.poses(q['mseq']), map_frames(qs), 2.0)
        print(f'own map {qs}: {len(kf)} keyframes', flush=True)
        m.build(D, q['mseq'], kf, own)
    if not engine_cache_path(own, ecfg, sel).exists():
        build_engine(own, ecfg, sel, gpu=False)
    pl = plan(qs)
    for st in a.steps.split(','):
        sw = step_dir(qs, st)
        if (sw / '.built').exists() or (sw.parent.parent.parent.name == 'mapsize'):
            print(f'{st}: {sw} exists', flush=True)
            continue
        out_map = st.startswith('x')
        km = st.lstrip('xm')
        parts = mirror_parts(pl, float(km)) if st.lstrip('x').startswith('m') else pl['steps'][km]
        blocks = [] if out_map else [(own, np.eye(4))]
        pre = f'ours_u_{q["data"]}'
        for p in parts:
            kf = Ms.part_frames(p)
            base = MS / 'parts' / pre / Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf)) / 'map'
            if not (base / '.built').exists():
                raise SystemExit(f'part {base} is not built (the study builds the parts)')
            blocks.append((base, Ms._place(dict(G=Ms.G_of(p), mirror=p['mirror'])), bool(p['mirror'])))
        blocks = [b if len(b) == 3 else (*b, False) for b in blocks]
        sw.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        union2(blocks, sw, ecfg, sel)
        (sw / '.built').write_text('ok')
        print(f'{st}: {len(blocks)} blocks, union {time.perf_counter() - t0:.0f} s', flush=True)


def union2(blocks, sw, ecfg, sel, thin: bool = False):
    """``mapsize.union`` with mirrored blocks (wd, G, mirror): a mirrored copy (y -> -y in its own frame, then G) keeps the
    map triples of its source and their descriptors with the across-component negated (the triple descriptor [L,
    along, across, dzB, dzC] of core/triples changes only the sign of 'across' under y -> -y), so no engine cache is
    rebuilt. The tuples of every block keep their order; the stop list of each source stays (as the study's union).
    ``thin``: the engine cache holds the map objects only (no tuples, descriptors or views; the lookup reads the quota
    layout built from the blocks by ``layout_cache.build_layout_quota``); returns the blocks of that builder."""
    import json as _json
    from ellipse_recog.core.engine import config_to_dict
    from ellipse_recog.gpu.mapload import CHUNK, NpzWriter, npz_mmap, read_rows
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views, engine_cache_path
    M3 = np.array([1.0, -1.0, 1.0])
    MIR = np.diag([1.0, -1.0, 1.0, 1.0])
    xs, sal, size, nobs, kfs, okf, oown, srcs, tags = [], [], [], [], [], [], [], [], []
    n_obj = n_kf = 0
    for wd, G, mirror in blocks:
        lm = LandmarkMap.load(wd / 'landmarks.npz')
        x = lm.xyz * M3 if mirror else lm.xyz
        K = MIR @ lm.keyframes @ MIR if mirror else lm.keyframes
        xs.append(x @ G[:3, :3].T + G[:3, 3])
        sal.append(lm.saliency)
        tags.append(np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
        size.append(lm.size)
        nobs.append(lm.n_obs)
        kfs.append(np.einsum('ij,kjl->kil', G, K))
        okf.append(lm.obs_kf.astype(np.int64) + n_kf)
        oown.append(np.where(lm.obs_owner >= 0, lm.obs_owner.astype(np.int64) + n_obj, -1))
        mm = npz_mmap(engine_cache_path(wd, ecfg, sel), ('tuples', 'hashes'))
        srcs.append((n_obj, mm['tuples'], mm['hashes'], mirror))
        n_obj += len(lm.xyz)
        n_kf += len(lm.keyframes)
    jm = LandmarkMap(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), np.concatenate(nobs), {},
                     np.concatenate(kfs), 'objects', np.concatenate(okf).astype(np.int32),
                     np.concatenate(oown).astype(np.int32), np.concatenate(tags))
    del xs, sal, size, nobs, kfs, okf, oown, tags
    jm.save(sw / 'landmarks.npz')
    total = int(sum(len(t) for _, t, _, _ in srcs))
    wt, wh = srcs[0][1].shape[1], srcs[0][2].shape[1]

    def tuple_chunks():
        for off, t, _, _ in srcs:
            for c0 in range(0, len(t), CHUNK):
                yield (read_rows(t, c0, c0 + CHUNK).astype(np.int64) + off).astype(np.int32)

    def hash_chunks():
        for _, _, h, mirror in srcs:
            for c0 in range(0, len(h), CHUNK):
                c = read_rows(h, c0, c0 + CHUNK).astype(np.float64)
                if mirror:
                    c[:, 2] = -c[:, 2]
                yield c
    path = engine_cache_path(sw, ecfg, sel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    if thin:
        w = NpzWriter(tmp)
        w.add('x', jm.xyz)
        w.add('scale_sigma', 0.0)
        w.add('has_views', False)
        w.add('tuples', np.zeros((0, wt), np.int32))
        w.add('hashes', np.zeros((0, wh), np.float64))
        w.add('cfg', _json.dumps(config_to_dict(ecfg), default=str))
        w.add('meta', _json.dumps(dict(source=str(sw), union=len(srcs), thin=True, tuples=total,
                                       mirrored=int(sum(b[2] for b in blocks)))))
        w.add('version', 1)
        w.close()
        tmp.replace(path)
        return [(t, h, off, mir) for off, t, h, mir in srcs]
    views = boreas_views(jm)
    w = NpzWriter(tmp)
    w.add('x', jm.xyz)
    w.add('scale_sigma', 0.0)
    w.add('has_views', True)
    w.add('views_flat', np.concatenate(views).astype(np.int64))
    w.add('views_len', np.array([len(v) for v in views], np.int64))
    del views, jm
    w.stream('tuples', (total, wt), np.int32, tuple_chunks())
    w.stream('hashes', (total, wh), np.float64, hash_chunks())
    w.add('cfg', _json.dumps(config_to_dict(ecfg), default=str))
    w.add('meta', _json.dumps(dict(source=str(sw), union=len(srcs), mirrored=int(sum(b[2] for b in blocks)),
                                   map_select=dict(rule=sel.get('rule') if sel else None, union=True, tuples=total))))
    w.add('version', 1)
    w.close()
    tmp.replace(path)


def joint_dir(qs, step):
    """Joint maps built from the parts of a plan (cmd_joint): step 'j<km>' (own map + parts) or 'xj<km>' (parts only)."""
    return OUT / 'maps' / 'joint' / f'ours_u_{qs}_{step}' / 'map'


def cmd_joint(a):
    """The joint map of a step of a plan (``--plan``, e.g. data/work/demos/baseline_scale/plan_1000.json) built from the
    parts' landmark maps and engine caches, without a union engine cache: the joint landmark map, a thin engine cache (map
    objects only) and the sub-cell layout with a quota of ``--quota`` per sub-cell, built in chunks
    (docs/scale_lookup.md section 12). Steps 'j<km>' and 'xj<km>' (without the own map). Times per stage to build.json."""
    import mapsize as Ms
    from ellipse_recog.gpu.layout_cache import _source, build_layout_quota, layout_path
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    qs = a.qset
    q = QSETS[qs]
    m = method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    jp = json.loads(Path(a.plan).read_text()).get(q.get('plan'))
    for st in a.steps.split(','):
        out_map = st.startswith('x')
        km = st.lstrip('xj')
        sw = joint_dir(qs, st)
        if (sw / '.built').exists():
            print(f'{st}: {sw} exists', flush=True)
            continue
        t0 = time.perf_counter()
        own = own_dir(qs)
        blocks = [] if out_map else [(own, np.eye(4), False)]
        pre = f'ours_u_{q["data"]}'
        n_built, t_enum, n_ext, t_ext, km_ext = 0, 0.0, 0, 0.0, 0.0
        # 'jm<km>' / 'xjm<km>': the bench's plan with mirrored copies beyond its parts (mirror_parts; a build and size test)
        parts = mirror_parts(plan(qs), float(km[1:])) if km.startswith('m') else jp['steps'][km]
        for p in parts:
            if p.get('ours_dir'):
                base = Path(p['ours_dir'])
            else:
                kf = Ms.part_frames(p)
                base = MS / 'parts' / pre / Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf)) / 'map'
                if a.extract and not (base / 'landmarks.npz').exists():   # landmark map of the part (front-end, GPU)
                    t1 = time.perf_counter()
                    m.build(Ms.Pa.source(p['data']), p['seq'], kf, base)
                    t_ext += time.perf_counter() - t1
                    n_ext += 1
                    km_ext += float(p.get('take_km', p['km']))
                    print(f'part {base.parent.name}: {len(kf)} frames, {time.perf_counter() - t1:.0f} s', flush=True)
            if not (base / 'landmarks.npz').exists():
                raise SystemExit(f'part {base} has no landmark map')
            if not engine_cache_path(base, ecfg, sel).exists():
                t1 = time.perf_counter()
                build_engine(base, ecfg, sel, gpu=False)
                t_enum += time.perf_counter() - t1
                n_built += 1
            blocks.append((base, Ms._place(dict(G=Ms.G_of(p), mirror=p['mirror'])), bool(p['mirror'])))
        t1 = time.perf_counter()
        sw.mkdir(parents=True, exist_ok=True)
        lblocks = union2(blocks, sw, ecfg, sel, thin=True)
        t2 = time.perf_counter()
        cache = engine_cache_path(sw, ecfg, sel)
        build_layout_quota(lblocks, layout_path(cache, ecfg.hash_radius, f'subq{a.quota}e'), ecfg.hash_radius,
                           a.quota, 'even', source=json.dumps(_source(cache)), tmpdir=a.tmpdir,
                           log=lambda s: print(s, flush=True))
        t3 = time.perf_counter()
        info = dict(step=st, blocks=len(blocks), mirrored=int(sum(b[2] for b in blocks)),
                    km=float(sum(p.get('take_km', p['km']) for p in parts)),
                    triples=int(sum(len(b[1]) for b in lblocks)), parts_enumerated_here=n_built,
                    parts_extracted_here=n_ext, extract_s=t_ext, extract_km=km_ext, enumerate_s=t_enum, landmarks_s=t2 - t1, layout_s=t3 - t2, total_s=t3 - t0)
        (sw / 'build.json').write_text(json.dumps(info))
        (sw / '.built').write_text('ok')
        print(json.dumps(info), flush=True)


def mirror_parts(pl, km):
    """Parts for ``km`` of distractors beyond the plan's built parts: the parts of the 100 km step, then mirrored copies
    of them (y -> -y in the part's frame: no true match of a query), each with its own yaw and place in further rows."""
    base = pl['steps']['100']
    out, total = [], 0.0
    rng = np.random.default_rng(20261206)
    ymax = max(p['offset'][1] for p in base) + 30000.0
    cx, cy, row_h, k = 0.0, ymax, 0.0, 0
    while total < km:
        p = dict(base[k % len(base)])
        k += 1
        if k > len(base):
            p['mirror'] = True
            yaw = float(rng.uniform(0, 2 * math.pi))
            p['yaw'] = yaw
            p['offset'] = [cx, cy, 0.0]
            cx += 40000.0
            if cx > 200000.0:
                cx, cy = 0.0, cy + 40000.0
        take = min(p.get('take_km', p['km']), km - total)
        p['take_km'] = take
        out.append(p)
        total += take
    return out


# ---- runs -----------------------------------------------------------------------------------------------------------
def rss_gb():
    for ln in Path('/proc/self/status').read_text().splitlines():
        if ln.startswith('VmRSS:'):
            return int(ln.split()[1]) / 1e6
    return float('nan')


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def trace_load(mm):
    """Host memory (RSS, GB) after the steps of the map load (Task 2): wraps the load functions of the method."""
    import ellipse_recog.methods.ours_gpu as og
    from ellipse_recog.gpu import backend_tri, lmrule_kernels
    from ellipse_recog.landmarks import map as lmap
    steps = []

    def wrap(obj, name, label):
        f = getattr(obj, name)

        def g(*args, **kw):
            r0 = rss_gb()
            t0 = time.perf_counter()
            out = f(*args, **kw)
            steps.append(dict(step=label, rss_before=r0, rss_after=rss_gb(), peak=peak_gb(),
                              s=time.perf_counter() - t0))
            return out
        setattr(obj, name, g)
        return f
    saved = [(lmap.LandmarkMap, 'load', wrap(lmap.LandmarkMap, 'load', 'landmark map')),
             (og, 'engine_map', wrap(og, 'engine_map', 'engine cache (objects, memory maps)')),
             (backend_tri.TripleBackend, '__init__', wrap(backend_tri.TripleBackend, '__init__',
                                                          'back-end (layout upload, count grid)')),
             (backend_tri.TripleBackend, 'warmup', wrap(backend_tri.TripleBackend, 'warmup', 'warm-up')),
             (og.OursGpu, '_prepare_accept', wrap(og.OursGpu, '_prepare_accept', 'chance table, map views')),
             (lmrule_kernels.LmGrid, '__init__', wrap(lmrule_kernels.LmGrid, '__init__', 'count-rule grid'))]
    return steps, saved


def link_dir(wd: Path, ecfg, sel, root: Path | None = None) -> Path:
    """A folder under OUT (or under ``root``) with links to the landmark map and the engine cache of a map of the study
    (layout files of other radii or orders are then written there, not into the study's folders)."""
    from ellipse_recog.methods.ours_engine import engine_cache_path
    lw = (Path(root) if root else LINK) / wd.parent.name / wd.name
    lw.mkdir(parents=True, exist_ok=True)
    if not (lw / 'landmarks.npz').exists():
        (lw / 'landmarks.npz').symlink_to(wd / 'landmarks.npz')
    src, dst = engine_cache_path(wd, ecfg, sel), engine_cache_path(lw, ecfg, sel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)
    return lw


D1 = dict(cell_cap=4096)                      # design D1 (docs/scale_lookup.md section 5): with member_cap 65536


# designs of the map-only step: name -> (cell cap, lookup option or None)
NULL_DESIGNS = {'D1': (4096, None), 'sub256': (256, 'inplace:fmt=f32,sub=1'), 'sub512': (512, 'inplace:fmt=f32,sub=1'),
                'q256': (256, 'inplace:fmt=f32,sub=1,quota=256'), 'q256n': (256, 'inplace:fmt=none,sub=1,quota=256'),
                'q256h': (256, 'inplace:fmt=f16,sub=1,quota=256')}


def cmd_nullstat(a):
    """Map-only step of rule A (docs/map_null.md section 10: all views of the own map, 30 m exclusion in the rule) on the
    own map of a query set with a design (`--design`: D1, or the sub-cell order with stored descriptors and the cap per
    sub-cell, sub256 / sub512; member room 65,536); reuses map_null.run_views. Output: OUT/null/<qset>_<design>.npz."""
    import time
    sys.path.insert(0, str(REPO / 'scripts' / 'spires'))
    import map_null as MN
    ccap, lookup = NULL_DESIGNS[a.design]
    spec = variant(a.null_variant) if a.null_variant else {}
    out = Path(a.null_out or OUT / 'null') / f'{a.qset}_{a.design}{fname(a.null_variant) if a.null_variant else ""}.npz'
    if out.exists():
        print(f'{out} exists')
        return
    m = method(a.qset)
    m.m.lmrule['top'] = 50
    if lookup:
        m.m.params['gpu']['lookup'] = lookup
    wd = own_dir(a.qset)
    if lookup and MS in wd.parents:
        wd = link_dir(wd, m.m.ecfg, m.m._map_select())
    t0 = time.perf_counter()
    m.load(wd)
    be = m.m.backend
    be.member_cap = 65536
    be.opt.update(cell_cap=ccap)
    if spec:                                       # a variant of the run grammar (docs/selector.md: query_select, qcap)
        be.opt.update({k: v for k, v in spec.get('extra', {}).items() if k != 'scale_stats'})
        be.cap = int(spec.get('query_cap', be.cap))
    nrun, dt = MN.run_views(m.m, wd, out, tag=f'sl{a.design}')
    print(f'{a.qset} {a.design} own map: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)',
          flush=True)


def cmd_runs(a):
    """Several steps in one process ('x100+10+30': one GPU lock for all; each map loaded and released in turn)."""
    import copy
    import gc
    for st in a.step.split('+'):
        b = copy.copy(a)
        b.step = st
        cmd_run(b)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                                               # noqa: BLE001
            pass


def cmd_run(a):
    import torch
    global SCALE_STATS
    from ellipse_recog.gpu.backend_tri import SCALE_STATS
    qs = a.qset
    q = QSETS[qs]
    names = a.variants.split(',')
    out_dir = Path(a.runs or OUT / 'runs') / qs / a.step
    todo = [v for v in names if not (out_dir / f'{fname(v)}{a.tag}.jsonl').exists()]
    if not todo:
        print('all done')
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, lms = load_queries(qs, a.limit)
    m = method(qs)
    if a.gpu_gb:
        m.m.params['gpu']['gpu_memory_gb'] = a.gpu_gb
    if a.lookup:                                   # another storage of the lookup (e.g. inplace:fmt=f32; exact)
        m.m.params['gpu']['lookup'] = a.lookup
    wd = step_dir(qs, a.step)
    if a.hash_radius:                              # grid of another radius (layout file per radius, built at the load)
        m.m.ecfg.hash_radius = float(a.hash_radius)
    if (a.hash_radius or 'sub=1' in a.lookup) and MS in wd.parents:
        wd = link_dir(wd, m.m.ecfg, m.m._map_select())   # the study's maps: a linked folder, so the layout file is ours
    if a.maps_link:                                # ordered layouts of another study (docs/tuple_selectivity.md 5.1)
        wd = link_dir(wd, m.m.ecfg, m.m._map_select(), root=Path(a.maps_link))
    steps, saved = trace_load(m.m)
    r_start = rss_gb()
    t0 = time.perf_counter()
    m.load(wd)
    load_s = time.perf_counter() - t0
    for obj, name, f in saved:
        setattr(obj, name, f)
    be = m.m.backend
    base_extra = dict(be.opt)
    base_groups, base_cap, base_member = int(be.cfg.groups), int(be.cap), int(be.member_cap)
    base_rule = m.m.lmrule
    grid = be.grid
    mapinfo = dict(objects=int(len(be.xm)), triples=int(be.T), cells=int(grid.ncells),
                   gpu_resident_gb=torch.cuda.memory_allocated() / 1e9, rss_start=r_start, rss_loaded=rss_gb(),
                   load_s=load_s, load_steps=steps, wd=str(wd))
    occ = (grid.cstart[1:] - grid.cstart[:-1]).double()
    mapinfo.update(cell_occ_mean=float(occ.mean()), cell_occ_max=float(occ.max()),
                   cell_occ_weighted=float((occ * occ).sum() / occ.sum()))
    print(json.dumps({k: v for k, v in mapinfo.items() if k != 'load_steps'}), flush=True)
    front = {}
    if a.frontend:                                 # landmark extraction timed per query (scan read before the clock)
        from lc import _frame
        D = source(qs)
        ex = m.m.extract.extractor
        for i, lm in zip(frames, lms):
            p = D.scan(q['qseq'], int(i))
            fr = _frame(D.uid(q['qseq'], int(i)), p)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fresh = ex.extract(fr)
            torch.cuda.synchronize()
            front[int(i)] = time.perf_counter() - t0
            if not np.array_equal(np.asarray(fresh.xyz), np.asarray(lm.xyz)):
                raise SystemExit(f'query {i}: the extractor gives other landmarks than the cache')
        print(f'front-end: median {1e3 * np.median(list(front.values())):.1f} ms', flush=True)
    captured = {}
    run_backend = m.m.run_backend

    def rb(x):
        r = run_backend(x)
        captured['res'] = r
        return r
    m.m.run_backend = rb
    pair = json.loads((Dm.OUT / 'unified_frozen.json').read_text())[q['pair']]
    for v in todo:
        spec = variant(v)
        be.opt.clear()
        be.opt.update(base_extra)
        be.opt.update(spec.get('extra', {}))
        if 'max_candidates' in spec:
            be.opt['max_candidates'] = spec['max_candidates']
        be.cfg.groups = int(spec.get('groups', base_groups))
        be.cap = int(spec.get('query_cap', base_cap))
        be.member_cap = int(spec.get('member_cap', base_member))
        m.m.anytime = None
        m.m.lmrule = None if spec.get('norule') else base_rule
        attr = spec.get('attr')
        be.attr = None
        m.m.attr_filter = dict(attr) if attr else None
        if attr:                                   # option attr_filter: map codes of the step (selectivity study)
            mcode = None
            if attr.get('code_sum', -1) >= 0:
                mcode = np.load(Path(a.codes) / f'{qs}_{a.step}.npz')['code']
            mtag = m.m.lmap.tag if m.m.lmap.tag is not None else np.zeros(len(be.xm), np.int8)
            be.set_attr(mtag, mcode, attr)
        if spec.get('anytime'):
            m.m.anytime = dict(budgets=spec['anytime'], theta=pair['theta'], delta=pair['delta'])
        torch.cuda.reset_peak_memory_stats()
        rows = []
        tv = spec.get('tv_cap')
        t_run = time.perf_counter()
        for i, lm in zip(frames, lms):
            lm2 = lm
            tag = getattr(lm, 'tag', None)
            if (spec.get('objects_only') or tv is not None) and tag is not None:
                keep = np.ones(len(lm.xyz), bool)
                if spec.get('objects_only'):
                    keep &= np.asarray(tag) == 0
                if tv is not None:
                    cor = np.flatnonzero(np.asarray(tag) > 0)
                    if len(cor) > tv:
                        sc = np.abs(np.asarray(lm.saliency)[cor])
                        drop = cor[np.argsort(-sc, kind='stable')[tv:]]
                        keep[drop] = False
                lm2 = lm.take(np.flatnonzero(keep))
            x = lm2.xyz.astype(np.float64)
            m.m._frame_uid = str(i)
            pts = source(qs).scan(q['qseq'], int(i)) if attr and attr.get('code_sum', -1) >= 0 else None
            t1 = time.perf_counter()
            tm0 = {}
            if attr:                               # query types and codes (front-end attribute, on the GPU)
                m.m._set_query_attr(pts, lm2, tm0)
            est = m.m._localize_vote(x, lm2, {})
            est.timing.update(tm0)
            wall = time.perf_counter() - t1
            d = est.debug
            res = captured.get('res', {})
            row = dict(frame=int(i), est=None if est.T_map_lidar is None else
                       [float(z) for z in np.asarray(est.T_map_lidar).ravel()], wall_s=wall, n_lm=int(len(x)),
                       n_corners=int((np.asarray(tag) > 0).sum()) if tag is not None and lm2 is lm else None,
                       lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                       lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                       lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                       top_t=[float(z) for z in np.asarray(d['group_t'])[0]] if 'group_t' in d and len(d['group_t'])
                       else None,
                       g_t=np.round(np.asarray(d['group_t'])[:10], 2).tolist() if 'group_t' in d else None,
                       g_votes=np.asarray(d['group_votes'])[:10].astype(int).tolist() if 'group_votes' in d else None,
                       g_count=np.asarray(d['group_count'])[:10].astype(int).tolist() if 'group_count' in d else None,
                       timing={k: float(z) for k, z in est.timing.items() if np.isscalar(z)},
                       counts={k: int(res[k]) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'members',
                                                        'bins', 'repeated', 'candidates_kept') + SCALE_STATS if k in res})
            if front:
                row['frontend_s'] = front[int(i)]
                row['chain_s'] = front[int(i)] + wall
            if 'anytime_steps' in d:
                row['anytime_steps'] = int(d['anytime_steps'])
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f'  {v}: {len(rows)} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
        meta = dict(qset=qs, step=a.step, variant=v, spec=spec, queries=len(rows), run_s=time.perf_counter() - t_run,
                    gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, host_peak_gb=peak_gb(), map=mapinfo,
                    repeats=int(be.repeats))
        grid = getattr(be, 'grid', None)
        if getattr(grid, 'fmt', None) in ('x16', 'x16c', 'x8', 'x8c'):         # 16-bit table form (section 14): coding errors
            meta['x16_err'] = [float(e) for e in grid.x16_err]
            meta['x16_step'] = float(grid.step)
            if grid.fmt in ('x16c', 'x8c'):                                  # entries tested, entries tested exactly
                meta['x16_tested'], meta['x16_exact'] = grid.x16_counts()
        with open(out_dir / f'{fname(v)}{a.tag}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        (out_dir / f'{fname(v)}{a.tag}.meta.json').write_text(json.dumps(meta))
        ms = 1e3 * np.median([r['wall_s'] for r in rows])
        print(f'{qs} {a.step} {v}: {len(rows)} queries, median {ms:.1f} ms, '
              f'{sum(r["est"] is not None for r in rows)} answers', flush=True)


# ---- evaluation (ground truth here only) ----------------------------------------------------------------------------
def classify(qs, rows, out_map: bool):
    """Found (2 m, 5 deg) / near / wrong (> 15 m) / distractor (answer outside the own-map box + 500 m) on all
    queries; form (1): answers on the positives (map entry within 5 m) and right by place (5 m) / pose."""
    z = np.load(OUT / 'queries' / f'{qs}_eval.npz')
    T_true = {}
    f = np.load(OUT / 'queries' / f'{qs}_frames.npy')
    for k, i in enumerate(f):
        T_true[int(i)] = (z['T'][k], z['dist'][k])
    pair = json.loads((Dm.OUT / 'unified_frozen.json').read_text())[QSETS[qs]['pair']]
    lo, hi = z['box'][0] - 500, z['box'][1] + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, answers=0, pos=0, pos_answers=0, pos_place=0, pos_pose=0,
             pos_wrong=0)
    for r in rows:
        Tg, dist = T_true[r['frame']]
        pos = dist < 5.0
        c['pos'] += int(pos)
        sc, pk, g = r.get('lm_score'), r.get('lm_pick'), r.get('lm_margin')
        if sc is None:                          # no count rule (vote-rule rows): the method's own acceptance
            ok = r['est'] is not None
        else:
            ok = r['est'] is not None and isinstance(sc, list) and pk is not None and g is not None and \
                sc[int(pk)] >= pair['theta'] and g >= pair['delta']
        if not ok:
            continue
        c['answers'] += 1
        if out_map:
            continue
        T = np.asarray(r['est']).reshape(4, 4)
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            if pos:
                c['pos_answers'] += 1
                c['pos_wrong'] += 1
            continue
        te = np.linalg.norm(T[:3, 3] - Tg[:3, 3])
        re = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1)))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
        if pos:
            c['pos_answers'] += 1
            c['pos_place'] += int(te <= 5)
            c['pos_pose'] += int(te <= 2 and re <= 5)
            c['pos_wrong'] += int(te > 5)
    return c


def cmd_eval(a):
    rows_out = []
    for qs in ([a.qset] if a.qset else QSETS):
        d0 = Path(a.runs or OUT / 'runs') / qs
        if not d0.exists():
            continue
        for sd in sorted(d0.iterdir(), key=lambda p: (p.name.startswith('x'), _km(p.name))):
            for f in sorted(sd.glob('*.jsonl')):
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                meta = json.loads(f.with_suffix('.meta.json').read_text())
                c = classify(qs, rows, sd.name.startswith('x'))
                t = np.array([r['wall_s'] for r in rows]) * 1e3
                cand = np.array([r['counts'].get('candidates', 0) for r in rows])
                ex = np.array([r['counts'].get('examined', -1) for r in rows])
                rows_out.append(dict(qset=qs, step=sd.name, variant=f.stem, n=len(rows), **c, ms_med=float(np.median(t)),
                                     ms_p90=float(np.percentile(t, 90)), cand_med=float(np.median(cand)),
                                     examined_med=float(np.median(ex)), gpu_peak_gb=meta.get('gpu_peak_gb'),
                                     host_peak_gb=meta.get('host_peak_gb'), triples=meta['map']['triples']))
    (Path(a.runs).parent if a.runs else OUT).joinpath('eval.json').write_text(json.dumps(rows_out, indent=1))
    print('| qset | step | variant | found | near | wrong | distractor | answers | pos: place/pose (wrong) | ms med | '
          'ms p90 | cand med | examined med | GPU GB |')
    print('|' + '---|' * 14)
    for r in rows_out:
        print(f"| {r['qset']} | {r['step']} | {r['variant']} | {r['found']} | {r['near']} | {r['wrong']} | "
              f"{r['distractor']} | {r['answers']} | {r['pos_place']}/{r['pos_pose']} ({r['pos_wrong']}) | "
              f"{r['ms_med']:.1f} | {r['ms_p90']:.1f} | {r['cand_med']:.0f} | {r['examined_med']:.3g} | "
              f"{r['gpu_peak_gb'] or 0:.2f} |")


def _km(name):
    s = name.lstrip('xm')
    return -1 if s == 'own' else float(s) if s.replace('.', '').isdigit() else 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'maps', 'objmaps', 'run', 'eval', 'nullstat', 'joint'])
    ap.add_argument('--qset', default='')
    ap.add_argument('--step', default='own')
    ap.add_argument('--steps', default='10,30,100')
    ap.add_argument('--variants', default='Us')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--gpu-gb', type=float, default=0.0)
    ap.add_argument('--lookup', default='')
    ap.add_argument('--runs', default='', help='folder of the runs (default OUT/runs)')
    ap.add_argument('--maps-link', default='', help='folder of linked maps whose ordered layouts are read')
    ap.add_argument('--codes', default=str(Dm.MAIN / 'data' / 'work' / 'demos' / 'selectivity' / 'bench_codes'),
                    help='map codes of the option attr_filter, <qset>_<step>.npz')
    ap.add_argument('--hash-radius', type=float, default=0.0)
    ap.add_argument('--design', default='D1', help='nullstat: D1, sub256, sub512')
    ap.add_argument('--plan', default=str(MS / 'plan.json'))
    ap.add_argument('--quota', type=int, default=256)
    ap.add_argument('--extract', action='store_true', help='joint: extract the landmark maps of missing parts')
    ap.add_argument('--tmpdir', default=None, help='joint: folder of the temporary file of the quota build')
    ap.add_argument('--frontend', action='store_true', help='run: also time the landmark extraction of every query')
    ap.add_argument('--null-variant', default='', help='nullstat: options of a run variant (e.g. sel=rare+qcap=512)')
    ap.add_argument('--null-out', default='', help='nullstat: output folder (default OUT/null)')
    a = ap.parse_args()
    {'prep': cmd_prep, 'maps': cmd_maps, 'objmaps': cmd_objmaps, 'run': cmd_runs, 'eval': cmd_eval, 'nullstat': cmd_nullstat,
     'joint': cmd_joint}[a.cmd](a)


if __name__ == '__main__':
    main()
