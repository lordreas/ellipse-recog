"""Map-size study (docs/lidar_benchmarks.md part D): a fixed query sample against its own map plus distractor maps of
other places, at map sizes own, 10, 30, 100, 300 km. Run by run_all.sh; every command is resumable.

  mapsize.py plan                                   parts and placement of every (query set, row, step): plan.json
  mapsize.py run --qset Q --row R --step S --method M [--limit N]
  mapsize.py report                                 tables and fitted laws: report.md

Query sets (1,000 queries each, evenly spread, fixed): kitti00 = KITTI 00 frames 3200-4540 against frames 0-2999 of
00 (the BEVPlace++ split); dcc02 = MulRan DCC02 (one per 1 m) against DCC01; nclt0204 = NCLT 2012-02-04 (one per 1 m)
against 2012-01-15. Inputs and values as parts A, B, C. Rows: ``all`` (distractors from every data set on disk except
the query's place: KITTI (all of it for kitti00), MulRan, NCLT, Boreas, Wild-Places, Spires development sites) and
``car`` (KITTI, MulRan, Boreas only). Parts are taken round-robin over the data sets until the step's km is reached
(the last part cut); when the sources run out, mirrored copies follow (y -> -y: no true match of a query).

Every part: its own yaw (fixed seed) and place (shelf packing, 5 km gaps; the own map stays at the origin). Map
entries: ours the 2 m keyframes; Scan Context, BEVPlace++, EgoNN, STD / BTC one entry per 2 m (own maps: 1 m, STD / BTC
2 m); KISS-Matcher the own map only. Ours: each part's own landmark map and engine cache, the joint map their union
(as cross/joint.union_caches: object indices shifted, descriptors invariant under the yaw and shift). Tables of the
baselines: per part on disk, the local features read per candidate (memory map). Ground truth: map builders and the
evaluation only. A run that fails (memory limit, error) marks the method's limit for that query set and row.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
import data as Dm  # noqa: E402
import parts as Pa  # noqa: E402

OUT = Dm.OUT.parent / 'mapsize'
STEPS = ('own', '10', '30', '100', '300')
METHODS = ('ours_u', 'ours', 'sc', 'bevplace', 'egonn', 'std', 'btc', 'kiss_cpp')
# ours_u: the unified method U (docs/unified_method.md; the sensor values and the frozen pair of the query's data set
# for every part). Out-of-map runs: step 'x<km>' = the same queries against the distractor parts of step <km> only
# (own map removed); every answer is a false positive.
U_PAIR = {'kitti00': 'ours_u/kitti', 'dcc02': 'ours_u/mulran_xs', 'nclt0204': 'ours_u/nclt'}
QSETS = {'kitti00': ('kitti', '00', '00'), 'dcc02': ('mulran', 'DCC02', 'DCC01'),
         'nclt0204': ('nclt', '2012-02-04', '2012-01-15')}
ORDER = ('mulran', 'nclt', 'kitti', 'boreas', 'wildplaces', 'spires')
CAR = ('kitti', 'mulran', 'boreas')
EGONN_CUT = {'kitti': -1.5, 'mulran': -0.9, 'nclt': -0.1, 'boreas': -1.5, 'wildplaces': -1.5, 'spires': -1.5}
GAP, ROW_WIDTH, SEED = 5000.0, 200_000.0, 20261205
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])
N_Q = 1000
_SERVER = []
DRY_KM = 1.0          # step 'dry1' (dry run only): the own map and the first distractor part cut at 1 km


# ---- plan -----------------------------------------------------------------------------------------------------------
def path_km(P):
    return float(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum() / 1e3) if len(P) > 1 else 0.0


def own_map_frames(qset):
    data, _, mseq = QSETS[qset]
    D = Pa.source(data)
    if qset == 'kitti00':
        return np.arange(3000)
    return np.arange(D.n(mseq))


def queries(qset, limit=0):
    data, qseq, _ = QSETS[qset]
    D = Pa.source(data)
    q = np.arange(3200, D.n(qseq)) if qset == 'kitti00' else D.sampled(qseq)
    q = q[np.linspace(0, len(q) - 1, min(N_Q, len(q))).astype(int)]
    return q[np.linspace(0, len(q) - 1, limit).astype(int)] if limit else q


def pool(qset, row):
    own = QSETS[qset][0]
    lists = []
    for d in ORDER:
        if row == 'car' and d not in CAR:
            continue
        seqs = Pa.sequences(d)
        if d == own:
            if d in ('kitti', 'nclt'):
                continue
            seqs = [s for s in seqs if not s.startswith('DCC')]                 # dcc02: no DCC sequence
        lists.append([(d, s) for s in seqs])
    out = []
    while any(lists):
        for lst in lists:
            if lst:
                out.append(lst.pop(0))
    return out


def cmd_plan(a):
    f = OUT / 'plan.json'
    if f.exists():
        print(f'{f} exists')
        return
    rng = np.random.default_rng(SEED)
    plan = {}
    km_cache = {}
    for qset in QSETS:
        data, _, mseq = QSETS[qset]
        Dq = Pa.source(data)
        P = Dq.poses(mseq)[own_map_frames(qset)]
        own_box = [P[:, :2, 3].min(0).tolist(), P[:, :2, 3].max(0).tolist()]
        for row in ('all', 'car'):
            src = pool(qset, row)
            parts, total, k = [], 0.0, 0
            cx, cy, row_h = 0.0, own_box[1][1] + GAP, 0.0
            while total < 300.0:
                d, s = src[k % len(src)]
                mirror = k >= len(src)
                k += 1
                D = Pa.source(d)
                key = (d, s)
                if key not in km_cache:
                    kf = Dm.keyframes(D.poses(s), np.arange(D.n(s)), 2.0)
                    km_cache[key] = (kf, path_km(D.poses(s)[kf]))
                kf, km = km_cache[key]
                if km < 0.05:
                    continue
                yaw = float(rng.uniform(0, 2 * math.pi))
                c, sn = math.cos(yaw), math.sin(yaw)
                xy = D.poses(s)[kf, :2, 3] * ([1, -1] if mirror else [1, 1])
                xr = xy @ np.array([[c, -sn], [sn, c]]).T
                lo, hi = xr.min(0), xr.max(0)
                w, h = hi - lo
                if cx > 0 and cx + w > ROW_WIDTH:
                    cx, cy, row_h = 0.0, cy + row_h + GAP, 0.0
                off = [float(round(cx - lo[0])), float(round(cy - lo[1])), 0.0]
                cx, row_h = cx + w + GAP, max(row_h, h)
                parts.append(dict(data=d, seq=s, mirror=bool(mirror), yaw=yaw, offset=off, km=km, start_km=total,
                                  keyframes=int(len(kf))))
                total += km
            steps = {}
            for st in STEPS[1:] + ('dry1',):
                lim = DRY_KM if st == 'dry1' else float(st)
                use = []
                for p in parts:
                    if p['start_km'] >= lim:
                        break
                    q = dict(p)
                    q['take_km'] = min(p['km'], lim - p['start_km'])
                    use.append(q)
                steps[st] = use
            plan[f'{qset}/{row}'] = dict(own_box=own_box, parts=parts, steps=steps)
            print(qset, row, f'{len(parts)} parts for {total:.0f} km; mirrored from part {len(src)}', flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan, indent=1))


def G_of(p):
    c, s = math.cos(p['yaw']), math.sin(p['yaw'])
    G = np.eye(4)
    G[:2, :2] = [[c, -s], [s, c]]
    G[:3, 3] = p['offset']
    return G @ (MIRROR if p['mirror'] else np.eye(4))


def part_frames(p, step=2.0):
    """Frames of a part (2 m keyframes), cut at take_km. A part with ``frames_file`` (plan_1000.json: the unique or the
    repeated keyframes of a sequence, docs/baseline_scale.md section 4) takes the frames of that file, cut where the
    sum of their steps reaches take_km."""
    if p.get('frames_file'):
        z = np.load(p['frames_file'])
        kf, d = z['frames'], np.cumsum(z['step_m']) / 1e3
        if 'take_km' in p and p['take_km'] < p['km'] - 1e-9:
            kf = kf[d <= p['take_km'] + 1e-9]
        return kf
    D = Pa.source(p['data'])
    kf = Dm.keyframes(D.poses(p['seq']), np.arange(D.n(p['seq'])), step)
    if 'take_km' in p and p['take_km'] < p['km'] - 1e-9:
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(D.poses(p['seq'])[kf, :3, 3], axis=0), axis=1))] / 1e3
        kf = kf[d <= p['take_km']]
    return kf


def part_name(p, kf):
    kind = {'unique': '_u', 'repeated': '_r'}.get(p.get('kind_frames', ''), '')
    return f"{p['data']}_{p['seq']}{'_m' if p['mirror'] else ''}{kind}_{len(kf)}"


def scan_of(D, s, i, mirror):
    p = D.scan(s, int(i))
    return p * np.array([1, -1, 1], np.float32) if mirror else p


# ---- maps per method --------------------------------------------------------------------------------------------
class Entries:
    """The map of one step for the table methods: concatenated entries (own map first), poses in the joint frame."""

    def __init__(self, qset, plan_parts, entry_step, drop_own=False):
        data, _, mseq = QSETS[qset]
        D = Pa.source(data)
        fr = own_map_frames(qset)
        own = Dm.keyframes(D.poses(mseq), fr, entry_step)
        self.blocks = [dict(data=data, seq=mseq, frames=own, G=np.eye(4), mirror=False, name=f'own_{qset}_{entry_step}')]
        for p in plan_parts:
            kf = part_frames(p)
            self.blocks.append(dict(data=p['data'], seq=p['seq'], frames=kf, G=G_of(p), mirror=p['mirror'],
                                    name=part_name(p, kf)))
        if drop_own:                                     # out-of-map run: the distractor parts only
            self.blocks = self.blocks[1:]

    def poses(self):
        """Entry poses in the joint frame: a mirrored copy has T' = M T M (world and sensor mirrored), then the
        part's yaw and offset."""
        out = []
        for b in self.blocks:
            P = Pa.source(b['data']).poses(b['seq'])[b['frames']]
            if b['mirror']:
                P = MIRROR @ P @ MIRROR
            out.append(np.einsum('ij,kjl->kil', _place(b), P))
        return np.concatenate(out)


def _place(b):
    """Joint-frame transform of a block's (mirrored) poses: the yaw and offset part of G (the mirror is applied to the
    poses and the scans themselves)."""
    G = b['G'].copy()
    if b['mirror']:
        G = G @ MIRROR                          # G_of includes the mirror; remove it (poses are mirrored already)
    return G


class TableSC:
    def __init__(self):
        from ellipse_recog.methods.scan_context import ring_key, scan_context
        self.desc, self.rk = scan_context, ring_key

    def part(self, wd, D, s, frames, mirror, data):
        f = wd / 'sc.npy'
        if not f.exists():
            wd.mkdir(parents=True, exist_ok=True)
            np.save(f, np.stack([self.desc(np.asarray(scan_of(D, s, i, mirror), np.float64)) for i in frames])
                    .astype(np.float32))
        return f

    def load(self, files, poses):
        self.sc = np.concatenate([np.load(f) for f in files]).astype(np.float64)
        self.keys = np.stack([self.rk(x) for x in self.sc])
        self.poses = poses

    def query(self, p, data):
        from ellipse_recog.geometry import rot_z
        from ellipse_recog.methods.scan_context import sc_distance
        t0 = time.perf_counter()
        q = self.desc(np.asarray(p, np.float64))
        t1 = time.perf_counter()
        d = np.linalg.norm(self.keys - self.rk(q), axis=1)
        k = min(10, len(d))
        cand = np.argpartition(d, k - 1)[:k]
        cand = cand[np.argsort(d[cand], kind='stable')]
        t2 = time.perf_counter()
        res = sorted((sc_distance(q, self.sc[c]) + (int(c),)) for c in cand)
        t3 = time.perf_counter()
        dist, sh, c = res[0]
        T = self.poses[c].copy()
        T[:3, :3] = T[:3, :3] @ rot_z(sh * 2 * np.pi / self.sc.shape[2])
        return dict(T=T, score=1.0 - dist, cand=[int(c)], t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)


class TableBEV:
    """BEVPlace++ (methods/bevplace.py functions, upstream values): global descriptors of all entries on the GPU, the
    local features of each part on disk (memory map), read for the first candidate only."""

    def __init__(self, weights=None):
        from ellipse_recog.methods import bevplace as bp
        bp.UPSTREAM = Dm.MAIN / 'external' / 'bevplace2'
        self.bp = bp
        self.W = str(weights) if weights else bp.WEIGHTS     # other weights: an absolute path (forest retraining)
        self.P = dict(crop=40.0, res=0.4, scale=30.0, fast_threshold=10, ransac_iters=1000, ransac_thr=0.5,
                      pixel_centre=True, seed=0)

    def front(self, p):
        P = self.P
        img = self.bp.bev_image(p, P['crop'], P['res'], P['scale'])
        return img, self.bp.fast_keypoints(img, P['fast_threshold'])

    def part(self, wd, D, s, frames, mirror, data):
        import torch
        if (wd / '.done').exists():
            return wd
        wd.mkdir(parents=True, exist_ok=True)
        G, kps, descs, off = [], [], [], [0]
        pend = []

        def flush():
            g, local = self.bp.describe([im for im, _ in pend], self.W)
            for j, (_, kp) in enumerate(pend):
                k = torch.from_numpy(kp).cuda()
                descs.append(local[j][:, k[:, 0], k[:, 1]].T.half().cpu().numpy())
                G.append(g[j].float().cpu().numpy())
                kps.append(kp.astype(np.int16))
                off.append(off[-1] + len(kp))
            pend.clear()
        for i in frames:
            pend.append(self.front(scan_of(D, s, i, mirror)))
            if len(pend) == 4:
                flush()
        if pend:
            flush()
        np.save(wd / 'G.npy', np.stack(G).astype(np.float32))
        np.save(wd / 'kp.npy', np.concatenate(kps))
        np.save(wd / 'desc.npy', np.concatenate(descs))
        np.save(wd / 'off.npy', np.asarray(off))
        (wd / '.done').write_text('ok')
        return wd

    def load(self, dirs, poses):
        import torch
        self.G = torch.from_numpy(np.concatenate([np.load(d / 'G.npy') for d in dirs])).cuda()
        self.parts = []
        base = 0
        for d in dirs:
            off = np.load(d / 'off.npy')
            self.parts.append((base, off, np.load(d / 'kp.npy', mmap_mode='r'), np.load(d / 'desc.npy', mmap_mode='r')))
            base += len(off) - 1
        self.starts = np.array([p[0] for p in self.parts])
        self.poses = poses
        self.bp.load_network(self.W)

    def query(self, p, data):
        import torch
        bp, P = self.bp, self.P
        t0 = time.perf_counter()
        img, kp = self.front(p)
        g, local = bp.describe([img], self.W)
        k = torch.from_numpy(kp).cuda()
        dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
        xq = torch.from_numpy(bp.metric_xy(kp, P['crop'], P['res'], P['pixel_centre'])).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sims = self.G @ g[0]
        c = int(torch.argmax(sims).item())
        t2 = time.perf_counter()
        j = int(np.searchsorted(self.starts, c, 'right') - 1)
        base, off, kpm, dm = self.parts[j]
        a, b = off[c - base], off[c - base + 1]
        T, n = None, 0
        if len(kp) >= 2 and b > a:
            desc = torch.from_numpy(np.asarray(dm[a:b])).cuda().float()
            xy = torch.from_numpy(bp.metric_xy(np.asarray(kpm[a:b]).astype(np.int64), P['crop'], P['res'],
                                                P['pixel_centre'])).cuda()
            nn = torch.argmax(dq @ desc.T, dim=1)
            gen = torch.Generator(device='cuda').manual_seed(P['seed'])
            R, t, n = bp.rigid_ransac(xq, xy[nn], P['ransac_iters'], P['ransac_thr'], gen)
            if n >= 2:
                T_kq = np.eye(4)
                T_kq[:2, :2], T_kq[:2, 3] = R.cpu().numpy(), t.cpu().numpy()
                T = self.poses[c] @ T_kq
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        return dict(T=T, score=float(n) if T is not None else None, cand=[c], t_desc=t1 - t0, t_retr=t2 - t1,
                    t_pose=t3 - t2)


class TableEgoNN:
    """EgoNN (egonn_adapter.py, released weights, GPU): global descriptors in memory, key points and their descriptors
    per part on disk (memory map); the ground cut of each entry's and query's own data set (parts A-C)."""

    def __init__(self):
        import egonn_adapter as E
        self.E = E
        self.a = E.EgoNN(5, 'egonn')

    def part(self, wd, D, s, frames, mirror, data):
        if (wd / '.done').exists():
            return wd
        wd.mkdir(parents=True, exist_ok=True)
        self.E.GROUND_Z = EGONN_CUT[data]
        G, K, Dd, off = [], [], [], [0]
        for i in frames:
            g, k, d = self.a._embed(scan_of(D, s, i, mirror))
            G.append(g)
            K.append(k)
            Dd.append(d)
            off.append(off[-1] + len(k))
        np.save(wd / 'G.npy', np.stack(G).astype(np.float32))
        np.save(wd / 'kp.npy', np.concatenate(K).astype(np.float32))
        np.save(wd / 'desc.npy', np.concatenate(Dd).astype(np.float32))
        np.save(wd / 'off.npy', np.asarray(off))
        (wd / '.done').write_text('ok')
        return wd

    def load(self, dirs, poses):
        self.G = np.concatenate([np.load(d / 'G.npy') for d in dirs])
        self.parts, base = [], 0
        for d in dirs:
            off = np.load(d / 'off.npy')
            self.parts.append((base, off, np.load(d / 'kp.npy', mmap_mode='r'), np.load(d / 'desc.npy', mmap_mode='r')))
            base += len(off) - 1
        self.starts = np.array([p[0] for p in self.parts])
        self.poses = poses

    def query(self, p, data):
        self.E.GROUND_Z = EGONN_CUT[data]
        t0 = time.perf_counter()
        g, k, d = self.a._embed(p)
        t1 = time.perf_counter()
        c = int(np.argmin(np.linalg.norm(self.G - g, axis=1)))
        t2 = time.perf_counter()
        j = int(np.searchsorted(self.starts, c, 'right') - 1)
        base, off, kpm, dm = self.parts[j]
        a, b = off[c - base], off[c - base + 1]
        r = self.E.ransac(d, np.asarray(dm[a:b]), k, np.asarray(kpm[a:b]))
        n = len(r.correspondence_set)
        t3 = time.perf_counter()
        T = self.poses[c] @ np.asarray(r.transformation) if n >= 3 else None
        return dict(T=T, score=float(n) if T is not None else None, cand=[c], t_desc=t1 - t0, t_retr=t2 - t1,
                    t_pose=t3 - t2)


def table_method(m):
    return {'sc': TableSC, 'bevplace': TableBEV, 'egonn': TableEgoNN}[m]()


# ---- ours: part maps and their union ------------------------------------------------------------------------------
def uname(pre, name):
    """Part folder name: the engine cache is keyed by the folder names only (ours_engine.engine_cache_path)."""
    return name if pre == 'ours' else f'{pre}_{name}'


def ours_step_map(qset, row, step, plan_parts, log=print, method='ours'):
    """Folder of the joint map of a step: landmarks.npz (own map + placed parts) and the union engine cache.
    ours_u: the unified method with the sensor values of the query's data set; step 'x..': without the own map."""
    import lc as L
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    data, _, mseq = QSETS[qset]
    m = L.unified('ours_u', data) if method == 'ours_u' else L.OursLC('cuda')
    ecfg, sel = m.m.ecfg, m.m._map_select()
    pre = 'ours' if method == 'ours' else f'{method}_{data}'        # part folders per landmark values
    D = Pa.source(data)
    blocks = []
    own_wd = OUT / 'parts' / pre / (f'own_{qset}' if pre == 'ours' else f'{pre}_own_{qset}') / 'map'
    if not (own_wd / '.built').exists():
        m.build(D, mseq, Dm.keyframes(D.poses(mseq), own_map_frames(qset), 2.0), own_wd)
    if not step.startswith('x'):
        blocks.append((own_wd, np.eye(4)))
    for p in plan_parts:
        Dp = Pa.source(p['data'])
        kf = part_frames(p)
        base_wd = OUT / 'parts' / pre / uname(pre, part_name(dict(p, mirror=False), kf)) / 'map'
        if not (base_wd / '.built').exists():
            m.build(Dp, p['seq'], kf, base_wd)
        wd = base_wd
        if p['mirror']:                         # mirrored copy: its own landmark map and engine cache
            wd = OUT / 'parts' / pre / uname(pre, part_name(p, kf)) / 'map'
            if not (wd / 'landmarks.npz').exists():
                lm = LandmarkMap.load(base_wd / 'landmarks.npz')
                lm.xyz = lm.xyz * [1, -1, 1]
                lm.keyframes = MIRROR @ lm.keyframes @ MIRROR
                wd.mkdir(parents=True, exist_ok=True)
                lm.save(wd / 'landmarks.npz')
        if not engine_cache_path(wd, ecfg, sel).exists():
            build_engine(wd, ecfg, sel, gpu=False, log=log)
        blocks.append((wd, _place(dict(G=G_of(p), mirror=p['mirror']))))
    # the engine cache name holds the parent folder's name (ours_engine.engine_cache_path): one folder per step
    sw = OUT / 'maps' / method / f'{method}_{qset}_{row}_{step}' / 'map'
    if (sw / '.built').exists():
        return m, sw
    if step == 'own':
        return m, own_wd
    if not engine_cache_path(own_wd, ecfg, sel).exists():
        build_engine(own_wd, ecfg, sel, gpu=False, log=log)
    sw.mkdir(parents=True, exist_ok=True)
    union(blocks, sw, ecfg, sel)
    (sw / '.built').write_text('ok')
    return m, sw


def union(blocks, sw, ecfg, sel):
    """Joint LandmarkMap and the union of the blocks' engine caches (cross/joint.py union_caches, streamed)."""
    from ellipse_recog.core.engine import config_to_dict
    from ellipse_recog.gpu.mapload import CHUNK, NpzWriter, npz_mmap, read_rows
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views, engine_cache_path
    xs, sal, size, nobs, kfs, okf, oown, srcs, tags = [], [], [], [], [], [], [], [], []
    n_obj = n_kf = 0
    for wd, G in blocks:
        lm = LandmarkMap.load(wd / 'landmarks.npz')
        xs.append(lm.xyz @ G[:3, :3].T + G[:3, 3])
        sal.append(lm.saliency)
        tags.append(np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
        size.append(lm.size)
        nobs.append(lm.n_obs)
        kfs.append(np.einsum('ij,kjl->kil', G, lm.keyframes))
        okf.append(lm.obs_kf.astype(np.int64) + n_kf)
        oown.append(np.where(lm.obs_owner >= 0, lm.obs_owner.astype(np.int64) + n_obj, -1))
        mm = npz_mmap(engine_cache_path(wd, ecfg, sel), ('tuples', 'hashes'))
        srcs.append((n_obj, mm['tuples'], mm['hashes']))
        n_obj += len(lm.xyz)
        n_kf += len(lm.keyframes)
    jm = LandmarkMap(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), np.concatenate(nobs), {},
                     np.concatenate(kfs), 'objects', np.concatenate(okf).astype(np.int32),
                     np.concatenate(oown).astype(np.int32), np.concatenate(tags))
    jm.save(sw / 'landmarks.npz')
    total = int(sum(len(t) for _, t, _ in srcs))
    wt, wh = srcs[0][1].shape[1], srcs[0][2].shape[1]

    def tuple_chunks():
        for off, t, _ in srcs:
            for c0 in range(0, len(t), CHUNK):
                yield (read_rows(t, c0, c0 + CHUNK).astype(np.int64) + off).astype(np.int32)

    def hash_chunks():
        for _, _, h in srcs:
            for c0 in range(0, len(h), CHUNK):
                yield read_rows(h, c0, c0 + CHUNK).astype(np.float64)
    path = engine_cache_path(sw, ecfg, sel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    views = boreas_views(jm)
    w = NpzWriter(tmp)
    w.add('x', jm.xyz)
    w.add('scale_sigma', 0.0)
    w.add('has_views', True)
    w.add('views_flat', np.concatenate(views).astype(np.int64))
    w.add('views_len', np.array([len(v) for v in views], np.int64))
    del views
    w.stream('tuples', (total, wt), np.int32, tuple_chunks())
    w.stream('hashes', (total, wh), np.float64, hash_chunks())
    w.add('cfg', json.dumps(config_to_dict(ecfg), default=str))
    w.add('meta', json.dumps(dict(source=str(sw), union=len(srcs), map_select=dict(rule=sel.get('rule') if sel else
                                                                                   None, union=True, tuples=total))))
    w.add('version', 1)
    w.close()
    tmp.replace(path)


# ---- one run -----------------------------------------------------------------------------------------------------
def peak_host_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6 + \
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6


def cmd_run(a):
    plan = json.loads((OUT / 'plan.json').read_text())[f'{a.qset}/{a.row}']
    out_map = a.step.startswith('x')                      # out-of-map run: distractor parts only
    pparts = [] if a.step == 'own' else plan['steps'][a.step[1:] if out_map else a.step]
    out = OUT / 'runs' / f'{a.qset}_{a.row}' / a.step / f'{a.method}{"_dry" if a.limit else ""}.jsonl'
    if out.exists():
        print(f'{out} exists')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    data, qseq, mseq = QSETS[a.qset]
    Dq = Pa.source(data)
    q = queries(a.qset, a.limit)
    if a.method == 'kiss_cpp':
        q = q[::10] if not a.limit else q
    t0 = time.perf_counter()
    info = dict(qset=a.qset, row=a.row, step=a.step, method=a.method,
                km=float(sum(p['take_km'] for p in pparts)), parts=len(pparts))
    if a.method in ('ours', 'ours_u'):
        m, wd = ours_step_map(a.qset, a.row, a.step, pparts, method=a.method)
        t1 = time.perf_counter()
        info['load_s'] = m.load(wd)
        import torch
        ask = lambda p, i: m.query(p, Dq.uid(qseq, i))           # noqa: E731
    elif a.method in ('std', 'btc', 'kiss_cpp'):
        ask, t1 = native_map(a, plan, pparts, info)
    else:
        tm = table_method(a.method)
        E = Entries(a.qset, pparts, 1.0, out_map)
        dirs = []
        for b in E.blocks:
            D = Pa.source(b['data'])
            dirs.append(tm.part(OUT / 'parts' / a.method / b['name'], D, b['seq'], b['frames'], b['mirror'], b['data']))
        t1 = time.perf_counter()
        tm.load(dirs, E.poses())
        info['entries'] = int(sum(len(b['frames']) for b in E.blocks))
        ask = lambda p, i: tm.query(p, data)                     # noqa: E731
    info['build_s'] = t1 - t0
    rows = []
    for i in q:
        p = Dq.scan(qseq, int(i))
        t2 = time.perf_counter()
        r = ask(p, int(i))
        wall = time.perf_counter() - t2
        T = r.pop('T', None)
        rows.append(dict(frame=int(i), est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                         wall_s=wall, **{k: v for k, v in r.items() if k in ('score', 'count', 'count_far', 'log10_nfa',
                                                                            't_desc', 't_retr', 't_pose', 'cand',
                                                                            'lm_score', 'lm_pick', 'lm_margin')}))
    info['host_peak_gb'] = peak_host_gb()
    if a.method in ('ours', 'ours_u', 'bevplace', 'egonn'):
        try:
            import torch
            info['gpu_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        except Exception:                                           # noqa: BLE001
            pass
    for srv in _SERVER:                                 # KISS-Matcher: peak resident memory of its server (VmHWM)
        for ln in Path(f'/proc/{srv.proc.pid}/status').read_text().splitlines():
            if ln.startswith('VmHWM:'):
                info['server_peak_gb'] = int(ln.split()[1]) / 1e6
    info['queries'] = len(rows)
    info['run_s'] = time.perf_counter() - t0
    with open(out, 'w') as f:
        for x in rows:
            f.write(json.dumps(x) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(info))
    print(f"{a.qset} {a.row} {a.step} {a.method}: {len(rows)} queries, {sum(x['est'] is not None for x in rows)} answers,"
          f" build {info['build_s']:.0f} s, host peak {info['host_peak_gb']:.1f} GB", flush=True)


def native_map(a, plan, pparts, info):
    """STD / BTC (serve mode, key frames of 10 scans ending at each 2 m entry) and KISS-Matcher (own map only)."""
    import tempfile
    import lc as L
    import xs as X
    data, qseq, mseq = QSETS[a.qset]
    Dq = Pa.source(data)
    E = Entries(a.qset, pparts, 2.0, a.step.startswith('x'))
    poses = E.poses()
    if a.method == 'kiss_cpp':
        if a.step != 'own':
            raise SystemExit('KISS-Matcher: own map only (protocol)')
        import kiss_cpp_adapter
        from ellipse_recog.spires_tls import voxel_thin
        wd = OUT / 'parts' / 'kiss_cpp' / f'own_{a.qset}'
        if not (wd / 'map.npy').exists():
            wd.mkdir(parents=True, exist_ok=True)
            b = E.blocks[0]
            P = Dq.poses(mseq)
            acc, parts = [], []
            for k, i in enumerate(b['frames']):
                acc.append(Dq.scan(mseq, int(i)).astype(np.float64) @ P[i][:3, :3].T + P[i][:3, 3])
                if len(acc) == 50 or k == len(b['frames']) - 1:
                    parts.append(voxel_thin(np.concatenate(acc), 0.1))
                    acc = []
            np.save(wd / 'map.npy', voxel_thin(np.concatenate(parts), 0.1).astype(np.float32))
        m = kiss_cpp_adapter.KISSCpp()
        m.load(wd, None)
        _SERVER.append(m)
        return (lambda p, i: m.query(np.asarray(p, np.float64))), time.perf_counter()
    paths = []
    for b in E.blocks:
        D = Pa.source(b['data'])
        kroot = X.kf_root(b['data']) if b['data'] in ('nclt', 'mulran') else OUT / 'kf' / b['data']
        ps = X.kf_clouds_at(D, kroot, b['seq'], b['frames'])
        if b['mirror']:
            mp = []
            for f in ps:
                g = Path(f).with_name(Path(f).stem + '_m.bin')
                if not g.exists():
                    c = np.fromfile(f, np.float32).reshape(-1, 4)
                    c[:, 1] *= -1
                    c.tofile(g)
                mp.append(str(g))
            ps = mp
        paths += ps
    lst = Path(tempfile.mkdtemp(prefix='kf-map-')) / 'map_list.txt'
    lst.write_text('\n'.join(paths) + '\n')
    qk = X.kf_clouds_at(Dq, X.kf_root(data) if data in ('nclt', 'mulran') else OUT / 'kf' / data, qseq,
                        queries(a.qset, a.limit))
    qmap = dict(zip(queries(a.qset, a.limit).tolist(), qk))
    r = L.Runner(a.method, 'serve', {}, str(lst))
    _SERVER.append(r)                                 # its peak memory is read at the end (server_peak_gb)
    info['entries'] = len(paths)

    def ask(p, i):
        c, score, T, native_s, nd = r.ask(qmap[i])
        return dict(T=None if T is None else poses[c] @ T, score=score, cand=[c], t_native=native_s)
    return ask, time.perf_counter()


# ---- report ------------------------------------------------------------------------------------------------------
def classify(qset, rows, own_box):
    data, qseq, _ = QSETS[qset]
    D = Pa.source(data)
    P = D.poses(qseq)
    lo, hi = np.asarray(own_box[0]) - 500, np.asarray(own_box[1]) + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, none=0)
    for x in rows:
        if x['est'] is None:
            c['none'] += 1
            continue
        T = np.asarray(x['est']).reshape(4, 4)
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            continue
        Tg = P[x['frame']]
        te = np.linalg.norm(T[:3, 3] - Tg[:3, 3])
        re = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1)))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
    return c


def thresholds():
    """Frozen thresholds: kitti00 the stage-1 split (kitti_baselines.md, SemanticKITTI poses; STD / BTC on key frames:
    part A), dcc02 part B multi-session, nclt0204 part C."""
    out = {}
    for qset, f in (('kitti00', Dm.MAIN / 'data' / 'work' / 'demos' / 'kitti_baselines' / 'sem' / 'thresholds.json'),
                    ('dcc02', Dm.OUT / 'mulran_xs' / 'thresholds.json'),
                    ('nclt0204', Dm.OUT / 'nclt_xs' / 'thresholds.json')):
        out[qset] = json.loads(f.read_text()) if f.exists() else {}
    fa = Dm.OUT / 'kitti_lc' / 'thresholds.json'
    if fa.exists():
        a = json.loads(fa.read_text())
        out['kitti00'].update({m: a[m] for m in ('std', 'btc') if m in a})
    return out


def cmd_report(a):
    plan = json.loads((OUT / 'plan.json').read_text())
    thr = thresholds()
    lines = ['# Map-size study: results (written by mapsize.py report, no agent)', '',
             'Found / near / wrong place / answers in a distractor part at the frozen thresholds of parts A-C (ours: '
             'its own decision; ours_u: the frozen pair of the query\'s data set). ms = median whole call per query. '
             '"limit" = the run failed (memory rule, error); the larger steps were not run. Steps x<km>: the same '
             'queries against the distractor parts of step <km> only (own map removed): every answer is a false '
             'positive (column "out-of-map answers").', '']
    U = json.loads((Dm.OUT / 'unified_frozen.json').read_text()) if (Dm.OUT / 'unified_frozen.json').exists() else {}
    fits = []
    for key, pl in plan.items():
        qset, row = key.split('/')
        lines += [f'## {qset}, row {row}', '', '| method | step | km | found | near | wrong | distractor | out-of-map '
                  'answers | ms | host GB | GPU GB | map build s |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for m in METHODS:
            pts = []
            for st in STEPS + tuple('x' + x for x in STEPS[1:]):
                d = OUT / 'runs' / f'{qset}_{"all" if st == "own" else row}' / st     # one own-map run per query set
                f, fail = d / f'{m}.jsonl', d / f'{m}.failed'
                if fail.exists():
                    lines.append(f'| {m} | {st} | | limit: {fail.read_text().strip()[:80]} | | | | | | | |')
                    break
                if not f.exists():
                    continue
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                t = thr[qset].get(m, {}).get('threshold')
                if m == 'ours_u' and U_PAIR[qset] in U:     # the frozen pair (theta, delta) of the query's data set
                    th, de = U[U_PAIR[qset]]['theta'], U[U_PAIR[qset]]['delta']
                    for x in rows:
                        sc, pk, g = x.get('lm_score'), x.get('lm_pick'), x.get('lm_margin')
                        if not (isinstance(sc, list) and pk is not None and g is not None and sc[int(pk)] >= th
                                and g >= de):
                            x['est'] = None
                elif t is not None:
                    for x in rows:
                        s = x.get('score')
                        if m == 'ours':                  # ours: the ratio count / max(count far, 1) (parts A-C)
                            c0, far, nfa = x.get('count'), x.get('count_far') or 0, x.get('log10_nfa')
                            s = c0 / max(far, 1) if c0 and nfa is not None and nfa < -2 else None
                        if s is None or s <= t:
                            x['est'] = None
                c = classify(qset, rows, pl['own_box'])
                xo = sum(x['est'] is not None for x in rows) if st.startswith('x') else ''
                if st.startswith('x'):
                    c = dict(found='', near='', wrong='', distractor='')
                meta = json.loads(f.with_suffix('.meta.json').read_text())
                own_km = path_km(Pa.source(QSETS[qset][0]).poses(QSETS[qset][2])[own_map_frames(qset)])
                km = own_km + meta['km']
                if st.startswith('x'):                   # out-of-map: the distractor parts only
                    km = meta['km']
                ms = 1e3 * float(np.median([x['wall_s'] for x in rows]))
                host = meta['host_peak_gb'] + meta.get('server_peak_gb', 0.0)     # Python + native server
                lines.append(f"| {m} | {st} | {km:.1f} | {c['found']} | {c['near']} | {c['wrong']} | {c['distractor']} | "
                             f"{xo} | {ms:.1f} | {host:.2f} | {meta.get('gpu_peak_gb', float('nan')):.2f} | "
                             f"{meta['build_s']:.0f} |")
                if not st.startswith('x'):
                    pts.append((km, max(c['found'], 1), ms, host))
            if len(pts) >= 3:
                k = np.log([p[0] for p in pts])
                sl = [np.polyfit(k, np.log([p[j] for p in pts]), 1)[0] for j in (1, 2, 3)]
                fits.append(f'| {qset} | {row} | {m} | {len(pts)} | {sl[0]:+.3f} | {sl[1]:+.3f} | {sl[2]:+.3f} |')
        lines.append('')
    lines += ['## Fitted laws (log-log slope against the map km: value ~ km^slope)', '',
              '| query set | row | method | points | found | ms per query | host memory |', '|---|---|---|---|---|---|---|']
    lines += fits
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'run', 'report'])
    ap.add_argument('--qset', default='kitti00')
    ap.add_argument('--row', default='all')
    ap.add_argument('--step', default='own')
    ap.add_argument('--method', default='ours')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
