"""Map landmark attributes (type and the 32-bit shape code of attrs.py) for the parts of the joint maps of the map-size
study and for the own maps (task 4 of docs/tuple_selectivity.md). The map builder reads the scans of every map
keyframe again (the map builder holds the scans; no point cloud is carried); observation order and counts are checked
against the stored landmark map.

  map_attrs.py parts --step 100 [--workers 4]      every part of the kitti00/all plan up to that step
  map_attrs.py own --set kitti13                     the own map of a development set

Output: OUT/map_attrs/<part folder>.npz with code (n,) uint32, tag (n,) int8 in the landmark order of the part.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import attrs as A  # noqa: E402,I001

MA = C.OUT / 'map_attrs'
MA2 = C.OUT / 'map_attrs_v2'           # part codes in the joint-map frame (with the placement yaw)


def _part_job(args):
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    p, folder, values = args
    sys.path.insert(0, str(C.REPO / 'scripts' / 'mapsize'))
    import mapsize as Ms
    import parts as Pa
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.landmarks.shape_code import codes_torch
    # map codes in the JOINT-map frame: the part's placement turns it by p['yaw'] (mapsize.G_of / _place); the codes
    # of the first extraction (folder map_attrs, 2026-12-06) lacked this yaw (docs/tuple_selectivity.md section 4.6)
    out = MA2 / f'{folder.parent.name}.npz'
    if out.exists():
        return str(out), 'exists'
    lm = LandmarkMap.load(folder / 'landmarks.npz')
    D = Pa.source(p['data'])
    kf = Ms.part_frames(p)
    if len(kf) != len(lm.keyframes):
        return str(out), f'keyframes {len(kf)} != {len(lm.keyframes)}'
    if values == 'nclt':
        ex = make_extractor('objects_topview', objects=dict(C.NCLT_OBJECTS), topview={})
    else:
        ex = make_extractor('frontend_cuda', objects=dict(C.CAR_OBJECTS), topview={})
    per_kf = np.bincount(lm.obs_kf, minlength=len(kf))
    codes, yaws, tags = [], [], []
    t0 = time.perf_counter()
    for k, i in enumerate(kf):
        pts = D.scan(p['seq'], int(i))
        L = ex.extract(C.frame('x', pts))                 # the landmarks of the unmirrored scan (the base part)
        x = np.asarray(L.xyz, np.float64)
        if p['mirror']:                                    # the mirrored copy: mirrored scan and landmarks
            pts = np.asarray(pts) * np.array([1, -1, 1], np.float32)
            x = x * np.array([1.0, -1.0, 1.0])
        tag = np.zeros(len(x), np.int8) if L.tag is None else np.asarray(L.tag, np.int8)
        if len(x) != per_kf[k]:
            return str(out), f'keyframe {k}: {len(x)} landmarks, map has {per_kf[k]}'
        T = lm.keyframes[k]
        yw = float(np.arctan2(T[1, 0], T[0, 0])) + float(p['yaw'])
        if len(x):
            codes.append(codes_torch(pts, x, phis=[yw]).cpu().numpy()[:, 0].astype(np.uint32))
        else:
            codes.append(np.zeros(0, np.uint32))
        yaws.append(np.full(len(x), yw))
        tags.append(tag)
    obs_code = np.concatenate(codes)
    M = merge_codes(obs_code, lm.obs_owner, len(lm.xyz))
    tag_m = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else lm.tag
    np.savez(out, code=M, tag=tag_m)
    return str(out), f'{len(kf)} keyframes {time.perf_counter() - t0:.0f} s'


def code_only(p, x, phi):
    """Map-frame shape codes of the landmarks x of the levelled scan p (attrs.scan_attrs, code part only)."""
    from scipy.spatial import cKDTree
    from ellipse_recog.landmarks.topview_corners import ground_at, ground_grid
    n = len(x)
    out = np.zeros(n, np.uint32)
    p = np.asarray(p, np.float64)
    if not n or len(p) < 10:
        return out
    g, go = ground_grid(p, 2.0)
    hp = p[:, 2] - ground_at(g, go, 2.0, p[:, :2])
    keep = np.isfinite(hp) & (hp > 0.3) & (hp < 6.0)
    q, hq = p[keep], hp[keep]
    nbs = cKDTree(q[:, :2]).query_ball_point(x[:, :2], 3.0)
    for i in range(n):
        idx = np.asarray(nbs[i], int)
        out[i] = A._code(q[idx, :2] - x[i, :2], hq[idx], phi)
    return out


def merge_codes(obs_code, owner, n):
    """Bitwise majority over the non-empty observation codes of each landmark."""
    ok = (owner >= 0) & (obs_code > 0)
    o, c = owner[ok], obs_code[ok].astype(np.uint64)
    bits = ((c[:, None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
    s = np.zeros((n, 32))
    np.add.at(s, o, bits)
    cnt = np.bincount(o, minlength=n)
    maj = (s >= 0.5 * np.maximum(cnt, 1)[:, None]) & (cnt[:, None] > 0)
    return (maj.astype(np.uint64) * A._W).sum(1).astype(np.uint32)


def cmd_parts(a):
    sys.path.insert(0, str(C.REPO / 'scripts' / 'mapsize'))
    import mapsize as Ms
    MA2.mkdir(parents=True, exist_ok=True)
    plan = json.loads((C.MAPSIZE / 'plan.json').read_text())[a.plan]
    values = 'nclt' if a.plan.startswith('nclt') else 'car'
    pre = 'ours_u_nclt' if values == 'nclt' else 'ours_u_kitti'
    jobs = []
    for p in plan['steps'][a.step]:
        kf = Ms.part_frames(p)
        base = C.MAPSIZE / 'parts' / pre / Ms.uname(pre, Ms.part_name(p, kf)) / 'map'
        jobs.append((p, base, values))
    print(f'{len(jobs)} parts', flush=True)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.workers) as pool:
            for r in pool.imap_unordered(_part_job, jobs):
                print(r, flush=True)
    else:
        for j in jobs:
            print(_part_job(j), flush=True)


def _sl():
    sys.path.insert(0, str(C.REPO / 'scripts' / 'scale_lookup'))
    import bench as SL
    return SL


def cmd_sl_own(a):
    """Codes of the own map of a query set of the scale-lookup bench (scripts/scale_lookup/bench.py)."""
    from ellipse_recog.landmarks.base import make_extractor
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.landmarks.shape_code import codes_torch
    SL = _sl()
    qs = a.qset
    q = SL.QSETS[qs]
    D = SL.source(qs)
    wd = SL.own_dir(qs)
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    kf = C.Dm.keyframes(D.poses(q['mseq']), SL.map_frames(qs), 2.0)
    assert len(kf) == len(lm.keyframes)
    if q['data'] == 'nclt':
        ex = make_extractor('objects_topview', objects=dict(C.NCLT_OBJECTS), topview={})
    else:
        ex = make_extractor('frontend_cuda', objects=dict(C.CAR_OBJECTS), topview={})
    per_kf = np.bincount(lm.obs_kf, minlength=len(kf))
    codes = []
    for k, i in enumerate(kf):
        pts = D.scan(q['mseq'], int(i))
        x = np.asarray(ex.extract(C.frame('x', pts)).xyz, np.float64)
        assert len(x) == per_kf[k], (k, len(x), per_kf[k])
        T = lm.keyframes[k]
        yw = float(np.arctan2(T[1, 0], T[0, 0]))
        codes.append(codes_torch(pts, x, phis=[yw]).cpu().numpy()[:, 0].astype(np.uint32) if len(x)
                     else np.zeros(0, np.uint32))
    code = merge_codes(np.concatenate(codes), lm.obs_owner, len(lm.xyz))
    MA.mkdir(parents=True, exist_ok=True)
    np.savez(MA / f'sl_own_{qs}.npz', code=code, tag=np.zeros(len(code), np.int8) if lm.tag is None else lm.tag)
    print(qs, len(code), f'non-zero {np.mean(code > 0):.2f}', flush=True)


def cmd_sl_steps(a):
    """Map codes of the joint maps of the scale-lookup bench: own map + the plan's parts in order (union2 order)."""
    from ellipse_recog.landmarks.map import LandmarkMap
    sys.path.insert(0, str(C.REPO / 'scripts' / 'mapsize'))
    import mapsize as Ms
    SL = _sl()
    qs = a.qset
    pre = 'ours_u_kitti' if SL.QSETS[qs]['data'] == 'kitti' else 'ours_u_nclt'
    own = np.load(MA / f'sl_own_{qs}.npz')
    pl = SL.plan(qs)
    out = C.OUT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for st in a.steps.split(','):
        out_map = st.startswith('x')                   # out-of-map step: the distractor parts only
        codes, tags = ([], []) if out_map else ([own['code']], [own['tag']])
        if st != 'own':
            for p in pl['steps'][st.lstrip('x')]:
                kf = Ms.part_frames(p)
                name = f"{Ms.uname(pre, Ms.part_name(p, kf))}.npz"
                z = np.load(MA2 / name if (MA2 / name).exists() else MA / name)
                codes.append(z['code'])
                tags.append(z['tag'])
        lm = LandmarkMap.load(SL.step_dir(qs, st) / 'landmarks.npz')
        code, tag = np.concatenate(codes), np.concatenate(tags)
        assert len(code) == len(lm.xyz), (st, len(code), len(lm.xyz))
        assert np.array_equal(tag, lm.tag), st
        np.savez(out / f'{qs}_{st}.npz', code=code)
        print(qs, st, len(code), f'non-zero {np.mean(code > 0):.2f}', flush=True)


def cmd_own(a):
    from ellipse_recog.landmarks.map import LandmarkMap
    MA.mkdir(parents=True, exist_ok=True)
    M = np.load(C.OUT / 'pairs' / f'{a.set}_map.npz')
    wd = C.map_dir(a.set)
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    np.savez(MA / f'own_{a.set}.npz', code=M['code'], tag=M['tag'])
    print(len(lm.xyz), len(M['code']))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('parts')
    p.add_argument('--step', default='100')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--plan', default='kitti00/all')
    p = sp.add_parser('own')
    p.add_argument('--set', required=True)
    p = sp.add_parser('sl_own')
    p.add_argument('--qset', required=True)
    p = sp.add_parser('sl_steps')
    p.add_argument('--qset', required=True)
    p.add_argument('--steps', default='own,10,30,100')
    p.add_argument('--out', default='bench_codes')
    a = ap.parse_args()
    {'parts': cmd_parts, 'own': cmd_own, 'sl_own': cmd_sl_own, 'sl_steps': cmd_sl_steps}[a.cmd](a)


if __name__ == '__main__':
    main()
