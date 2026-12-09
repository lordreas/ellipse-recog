"""Baseline scale (docs/baseline_scale.md, task 1): BEVPlace++, Scan Context and EgoNN against the largest joint map
the data on disk allow, at the frozen thresholds.

  fullscale.py plan                                    plan_full.json: parts of every (plan, row), steps own..full
  fullscale.py parts --method M [--only PLAN/ROW]      descriptors of every missing part (map-size study layout)
  fullscale.py run --qset Q --row R --method M         all steps of one (query set, row) in one pass
  fullscale.py report                                  report.md (tables, laws)

Design. The map-size study (scripts/mapsize) places every distractor sequence in its own frame (yaw, shelf packing,
5 km gaps); its steps 10-300 km are prefixes of one ordered list of parts. Here the list is extended by every
sequence on disk that the study left out (the rest of the pool, KITTI 11-21, DigiForests, the last Boreas drives):
step ``full``. The own map comes first, so every step's map is the entry prefix [0, n_own + E_S) and every
out-of-map step the range [n_own, n_own + E_S). One pass per (query set, row): each query is described once; for
each step the method's search runs on the step's prefix (the true top-1 and its pose as a separate run of that step
would give), on the distractor range only (out-of-map run, best distractor), and once on the own map.

BEVPlace++ out of core: the global descriptors (8,192 float32 per entry, 32 KB) stay in the part files on disk
(memory maps); the GPU holds a float16 copy, filled in chunks; per search the float16 top-32 are re-ranked with the
exact float32 rows read from the memory maps, so the top-1 is the float32 top-1. Local features: memory maps, read
for the candidate only (as the study).

Query sets (1,000 each, evenly spread): kitti00, kitti05 (KITTI split of the BEVPlace++ code: map 0-999, queries
1200-2760), dcc02, nclt0204, nclt0317 (map 2012-01-15). kitti05 uses the parts of kitti00, nclt0317 those of
nclt0204. Thresholds: as the map-size study (KITTI: stage-1 split; MulRan: part B multi-session; NCLT: part C).
Ground truth: map builder and the evaluation (report) only.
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
sys.path.insert(0, str(HERE.parent / 'mapsize'))
import mapsize as MS  # noqa: E402

Dm, Pa = MS.Dm, MS.Pa
OUT = MS.OUT.parent / 'baseline_scale'
MS.EGONN_CUT['digiforests'] = -1.8          # ground at about -2.0 m in the levelled scans; 0.2 m above it
# query set: (data, query seq, map seq, plan of the parts, own-map part name)
QSETS = {'kitti00': ('kitti', '00', '00', 'kitti00', 'own_kitti00_1.0'),
         'kitti05': ('kitti', '05', '05', 'kitti00', 'own_kitti05_1.0'),
         'dcc02': ('mulran', 'DCC02', 'DCC01', 'dcc02', 'own_dcc02_1.0'),
         'nclt0204': ('nclt', '2012-02-04', '2012-01-15', 'nclt0204', 'own_nclt0204_1.0'),
         'nclt0317': ('nclt', '2012-03-17', '2012-01-15', 'nclt0204', 'own_nclt0204_1.0')}
KSPLIT = {'kitti00': 3000, 'kitti05': 1000}
PLAN = os.environ.get('BS_PLAN', 'plan_full.json')     # plan_1000.json: docs/baseline_scale.md section 4
STEPS = ('own', '10', '30', '100', '316', '1000') if PLAN == 'plan_1000.json' else ('own', '10', '30', '100', '300', 'full')
RUNS = 'runs1000' if PLAN == 'plan_1000.json' else 'runs'
THR_KEY = {'kitti00': 'kitti00', 'kitti05': 'kitti00', 'dcc02': 'dcc02', 'nclt0204': 'nclt0204', 'nclt0317': 'nclt0204'}
N_Q = 1000


def own_frames(q):
    data, _, mseq = QSETS[q][:3]
    D = Pa.source(data)
    fr = np.arange(KSPLIT[q]) if q in KSPLIT else np.arange(D.n(mseq))
    return Dm.keyframes(D.poses(mseq), fr, 1.0)


def queries(q):
    data, qseq = QSETS[q][:2]
    D = Pa.source(data)
    x = np.arange(KSPLIT[q] + 200, D.n(qseq)) if q in KSPLIT else D.sampled(qseq)
    return x[np.linspace(0, len(x) - 1, min(N_Q, len(x))).astype(int)]


def kf2(d, s):
    D = Pa.source(d)
    return Dm.keyframes(D.poses(s), np.arange(D.n(s)), 2.0)


# ---- plan --------------------------------------------------------------------------------------------------------
def placed_box(p):
    D = Pa.source(p['data'])
    xy = D.poses(p['seq'])[kf2(p['data'], p['seq']), :2, 3]
    c, s = math.cos(p['yaw']), math.sin(p['yaw'])
    xr = xy @ np.array([[c, -s], [s, c]]).T + np.asarray(p['offset'][:2])
    return xr.min(0), xr.max(0)


def cmd_plan(a):
    f = OUT / 'plan_full.json'
    if f.exists():
        print(f'{f} exists')
        return
    base = json.loads((MS.OUT / 'plan.json').read_text())
    rng = np.random.default_rng(20261206)
    plan = {}
    for pq in ('kitti00', 'dcc02', 'nclt0204'):
        for row in ('all', 'car'):
            pl = base[f'{pq}/{row}']
            parts = [dict(p) for p in pl['parts']]
            assert not any(p['mirror'] for p in parts)
            have = {(p['data'], p['seq']) for p in parts}
            extra = [x for x in MS.pool(pq, row) if x not in have]
            if pq == 'kitti00':        # KITTI drives other than the query sequences 00 and 05 (step full only)
                extra += [('kitti', s) for s in Pa.sequences('kitti') if s not in ('00', '05')]
            if row == 'all':
                extra += [('digiforests', s) for s in Pa.sequences('digiforests')]
            ymax = max(placed_box(p)[1][1] for p in parts)
            cx, cy, row_h = 0.0, ymax + MS.GAP, 0.0
            total = sum(p['km'] for p in parts)
            for d, s in extra:
                D = Pa.source(d)
                kf = kf2(d, s)
                km = MS.path_km(D.poses(s)[kf])
                if km < 0.05:
                    continue
                yaw = float(rng.uniform(0, 2 * math.pi))
                c, sn = math.cos(yaw), math.sin(yaw)
                xr = D.poses(s)[kf, :2, 3] @ np.array([[c, -sn], [sn, c]]).T
                lo, hi = xr.min(0), xr.max(0)
                w, h = hi - lo
                if cx > 0 and cx + w > MS.ROW_WIDTH:
                    cx, cy, row_h = 0.0, cy + row_h + MS.GAP, 0.0
                off = [float(round(cx - lo[0])), float(round(cy - lo[1])), 0.0]
                cx, row_h = cx + w + MS.GAP, max(row_h, h)
                parts.append(dict(data=d, seq=s, mirror=False, yaw=yaw, offset=off, km=km, start_km=total,
                                  keyframes=int(len(kf))))
                total += km
            steps = {st: [dict(p) for p in pl['steps'][st]] for st in ('10', '30', '100', '300')}
            steps['full'] = [dict(p, take_km=p['km']) for p in parts]
            plan[f'{pq}/{row}'] = dict(own_box=pl['own_box'], parts=parts, steps=steps)
            print(pq, row, f'{len(parts)} parts, {total:.1f} km', flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan, indent=1))


def layout(q, row):
    """Blocks in entry order (own map first, then the parts of the largest step) and the entry count of every step.
    A mirrored part (plan_1000) is computed from the mirrored scans; its poses are M P M, then placed."""
    plan = json.loads((OUT / PLAN).read_text())[f'{QSETS[q][3]}/{row}']
    data, _, mseq = QSETS[q][:3]
    blocks = [dict(data=data, seq=mseq, frames=own_frames(q), G=np.eye(4), name=QSETS[q][4], km=0.0, mirror=False)]
    for p in plan['parts']:
        full = dict(p)
        full.pop('take_km', None)
        kf = MS.part_frames(full) if p.get('frames_file') else kf2(p['data'], p['seq'])
        blocks.append(dict(data=p['data'], seq=p['seq'], frames=kf, G=MS._place(dict(G=MS.G_of(p), mirror=p['mirror'])),
                           name=MS.part_name(p, kf), km=p['km'], mirror=bool(p['mirror'])))
        if p.get('frames_file') and p['data'] != 'av2':   # rows of the full part (study layout) that hold these frames
            kfull = kf2(p['data'], p['seq'])
            blocks[-1]['src'] = (MS.part_name(dict(p, kind_frames='', mirror=False), kfull), kfull)
        if p.get('parent_frames_file'):              # a chunk: rows of the unsplit part of the same mirror flag
            par = dict(p, frames_file=p['parent_frames_file'])
            par.pop('take_km', None)
            kpar = MS.part_frames(par)
            blocks[-1]['src_chunk'] = (MS.part_name(par, kpar), kpar)
    n_own = len(blocks[0]['frames'])
    steps = {'own': dict(E=0, km=0.0, parts=0)}
    for st in STEPS[1:]:
        if st not in plan['steps']:
            continue
        sp = plan['steps'][st]
        E = 0
        for k, p in enumerate(sp):
            assert p['seq'] == blocks[k + 1]['seq'] and p['data'] == blocks[k + 1]['data']
            E += len(MS.part_frames(p)) if p['take_km'] < p['km'] - 1e-9 else len(blocks[k + 1]['frames'])
        steps[st] = dict(E=int(E), km=float(sum(p['take_km'] for p in sp)), parts=len(sp),
                         km_by_kind=plan.get('km_by_kind', {}).get(st))
    return blocks, n_own, steps, plan['own_box']


def joint_poses(blocks):
    out = []
    for b in blocks:
        P = Pa.source(b['data']).poses(b['seq'])[b['frames']]
        if b.get('mirror'):
            P = MS.MIRROR @ P @ MS.MIRROR
        out.append(np.einsum('ij,kjl->kil', b['G'], P))
    return np.concatenate(out)


# ---- parts -------------------------------------------------------------------------------------------------------
T9 = Path('/media/leonard/T9/ellipse-recog/work/baseline_scale/parts')


def on_t9(wd):
    """A new part folder lives on the T9 drive (disk budget of 2026-12-08); the part path is a link to it."""
    if wd.exists() or wd.is_symlink():
        return wd
    import shutil
    free = shutil.disk_usage('/media/leonard/T9').free / 1e9
    if free < 25:
        raise SystemExit(f'T9 has {free:.0f} GB free (floor 20 GB): stop')
    tgt = T9 / wd.parent.name / wd.name
    tgt.mkdir(parents=True, exist_ok=True)
    wd.parent.mkdir(parents=True, exist_ok=True)
    wd.symlink_to(tgt, target_is_directory=True)
    return wd

def derive(method, wd, b):
    """A part of a subset of a sequence's 2 m keyframes, written from the rows of the full part (no new descriptor).
    False if the full part is not on disk."""
    name, kfull = b['src']
    src = MS.OUT / 'parts' / method / name
    if not ((src / 'sc.npy').exists() if method == 'sc' else (src / '.done').exists()):
        return False
    idx = np.searchsorted(kfull, b['frames'])
    assert (kfull[idx] == b['frames']).all()
    wd.mkdir(parents=True, exist_ok=True)
    if method == 'sc':
        np.save(wd / 'sc.npy', np.load(src / 'sc.npy', mmap_mode='r')[idx])
        return True
    np.save(wd / 'G.npy', np.load(src / 'G.npy', mmap_mode='r')[idx])
    if method == 'bevplace':                     # local features: the rows of the full part (no copy)
        rows = idx.astype(np.int64)
        if (src / 'src.txt').exists():           # the source is itself a reference: compose
            rows = np.load(src / 'rows.npy')[rows]
            name = (src / 'src.txt').read_text().strip()
        np.save(wd / 'rows.npy', rows)
        (wd / 'src.txt').write_text(name)
        (wd / '.done').write_text('ok')
        return True
    off = np.load(src / 'off.npy')
    sl = [np.arange(off[i], off[i + 1]) for i in idx]
    rows = np.concatenate(sl) if sl else np.zeros(0, int)
    for f in ('kp', 'desc'):
        a = np.load(src / f'{f}.npy', mmap_mode='r')
        out = np.lib.format.open_memmap(wd / f'{f}.npy', 'w+', a.dtype, (len(rows),) + a.shape[1:])
        for c0 in range(0, len(rows), 1 << 20):
            out[c0:c0 + (1 << 20)] = a[rows[c0:c0 + (1 << 20)]]
        out.flush()
        del out
    np.save(wd / 'off.npy', np.r_[0, np.cumsum([len(x) for x in sl])].astype(np.int64))
    (wd / '.done').write_text('ok')
    return True


def bev_part_stream(tm, wd, D, s, frames, mirror=False):
    """The files of MS.TableBEV.part for a long part, written as they come (the study's version holds the whole part
    in memory: killed by the 10 GB rule at 19,390 entries). Same values, same file layout."""
    import torch
    wd.mkdir(parents=True, exist_ok=True)
    G = np.lib.format.open_memmap(wd / 'G.tmp.npy', 'w+', np.float32, (len(frames), 8192))
    fk, fd = open(wd / 'kp.raw', 'wb'), open(wd / 'desc.raw', 'wb')
    off, pend, row = [0], [], 0
    for k, i in enumerate(frames):
        pend.append(tm.front(MS.scan_of(D, s, int(i), mirror)))
        if len(pend) == 4 or k == len(frames) - 1:
            g, local = tm.bp.describe([im for im, _ in pend], tm.bp.WEIGHTS)
            for j, (_, kp) in enumerate(pend):
                kk = torch.from_numpy(kp).cuda()
                fd.write(np.ascontiguousarray(local[j][:, kk[:, 0], kk[:, 1]].T.half().cpu().numpy()).tobytes())
                fk.write(kp.astype(np.int16).tobytes())
                G[row] = g[j].float().cpu().numpy()
                row += 1
                off.append(off[-1] + len(kp))
            pend.clear()
    fk.close()
    fd.close()
    G.flush()
    del G
    n = off[-1]
    for name, dt, w in (('kp', np.int16, 2), ('desc', np.float16, 128)):
        src = np.memmap(wd / f'{name}.raw', dt, 'r', shape=(n, w))
        dst = np.lib.format.open_memmap(wd / f'{name}.npy', 'w+', dt, (n, w))
        for c0 in range(0, n, 1 << 20):
            dst[c0:c0 + (1 << 20)] = src[c0:c0 + (1 << 20)]
        dst.flush()
        del src, dst
        (wd / f'{name}.raw').unlink()
    (wd / 'G.tmp.npy').replace(wd / 'G.npy')
    np.save(wd / 'off.npy', np.asarray(off))
    (wd / '.done').write_text('ok')



def cmd_parts(a):
    plans = json.loads((OUT / PLAN).read_text())
    todo, seen = [], set()
    for q in QSETS:
        for row in (('all',) if PLAN == 'plan_1000.json' else ('all', 'car')):
            if a.only and f'{QSETS[q][3]}/{row}' != a.only:
                continue
            blocks, _, _, _ = layout(q, row)
            for b in blocks:
                if b['name'] not in seen:
                    seen.add(b['name'])
                    todo.append(b)
    tm = None
    k_done = 0
    upto = set()
    if a.upto:                                   # only the parts of the steps up to this km (all plans)
        for q in QSETS:
            if QSETS[q][3] != q:
                continue
            bl, _, st, _ = layout(q, 'all')
            upto |= {x['name'] for x in bl[:st[a.upto]['parts'] + 1]}
    for k, b in enumerate(todo):
        wd = MS.OUT / 'parts' / a.method / b['name']
        done = (wd / '.done').exists() if a.method != 'sc' else (wd / 'sc.npy').exists()
        if done or (a.skip and a.skip in b['name']) or (a.upto and b['name'] not in upto):
            continue
        if a.max and k_done >= a.max:
            print('more parts left', flush=True)
            return
        k_done += 1
        t0 = time.perf_counter()
        if b.get('src_chunk') and derive(a.method, wd, dict(b, src=b['src_chunk'])):
            print(f'{k + 1}/{len(todo)} {b["name"]}: {len(b["frames"])} entries, rows of {b["src_chunk"][0]}', flush=True)
            continue
        if b.get('src') and not b['mirror'] and derive(a.method, wd, b):
            print(f'{k + 1}/{len(todo)} {b["name"]}: {len(b["frames"])} entries, rows of {b["src"][0]}', flush=True)
            continue
        if a.derive_only:
            continue
        on_t9(wd)
        tm = tm or MS.table_method(a.method)
        if a.method == 'bevplace' and len(b['frames']) > 4000:
            bev_part_stream(tm, wd, Pa.source(b['data']), b['seq'], b['frames'], b.get('mirror', False))
        else:
            tm.part(wd, Pa.source(b['data']), b['seq'], b['frames'], b.get('mirror', False), b['data'])
        print(f'{k + 1}/{len(todo)} {b["name"]}: {len(b["frames"])} entries, {time.perf_counter() - t0:.0f} s',
              flush=True)
    print('parts done', a.method, len(todo), flush=True)
    del plans


def cmd_ours_parts(a):
    """Landmark parts of ours (U, the sensor values of the query's data set) for every non-mirrored part of the plan, in
    the layout of the map-size study and the size bench (mapsize/parts/ours_u_<data>/<uname>/map with its engine cache).
    Mirrored parts reuse them (scale_lookup union2). Extraction through U's landmark cache (cached frames are not
    extracted again)."""
    sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
    import lc as L
    from ellipse_recog.methods.ours_engine import build_engine, engine_cache_path
    data_q = QSETS[a.qset][0]
    pre = f'ours_u_{data_q}'
    m = L.unified('ours_u', data_q)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    blocks, _, _, _ = layout(a.qset, 'all')
    # the cut last part of every step (take_km < km) as a part of its own: the map of its first keyframes
    plan = json.loads((OUT / PLAN).read_text())[f'{QSETS[a.qset][3]}/all']
    for st, use in plan['steps'].items():
        p = use[-1]
        if p['take_km'] < p['km'] - 1e-9:          # a mirrored cut uses the landmark part of its frames (union2 mirrors it)
            kf = MS.part_frames(p)
            blocks.append(dict(data=p['data'], seq=p['seq'], frames=kf, name=MS.part_name(dict(p, mirror=False), kf), mirror=False))
    n = 0
    for b in blocks[1:]:
        if b['mirror'] or (a.only and a.only not in b['name']):
            continue
        wd = MS.OUT / 'parts' / pre / MS.uname(pre, b['name']) / 'map'
        t0 = time.perf_counter()
        if not (wd / '.built').exists():
            if b['data'] == 'av2':                   # Argoverse 2: the NCLT sensor values (32-beam scanners), section 4.3
                m_av2 = m_av2 if 'm_av2' in dir() else L.unified('ours_u', 'nclt')
                m_av2.build(Pa.source(b['data']), b['seq'], b['frames'], wd)
            else:
                m.build(Pa.source(b['data']), b['seq'], b['frames'], wd)
        if not engine_cache_path(wd, ecfg, sel).exists():
            build_engine(wd, ecfg, sel, gpu=False)
            n += 1
            print(f'{pre} {b["name"]}: {len(b["frames"])} keyframes, {time.perf_counter() - t0:.0f} s', flush=True)
        if a.max and n >= a.max:
            print('more parts left', flush=True)
            return
    print('ours parts done', pre, flush=True)


ONDEMAND = MS.OUT / 'parts' / 'bevplace_ondemand'


def cmd_ondemand(a):
    """Local features of the on-demand entries listed by pass 1 (<run>.need.json): the sweep is fetched again, its
    top view (mirrored for a mirror part) described by the network, the features at the FAST key points stored."""
    import torch
    import av2 as A
    tm = MS.TableBEV()
    D = Pa.source('av2')
    need = json.loads(Path(a.need).read_text())
    t0 = time.perf_counter()
    k = 0
    for name, row in need:
        f = ONDEMAND / name / f'{row}.npz'
        if f.exists():
            continue
        mirror = '_m_' in name
        seq = name[len('av2_'):].rsplit('_', 2 if mirror else 1)[0]
        fr = D.frames(seq)
        log, st = str(fr['log'][row]), int(fr['stamp'][row])
        rp = A.raw_path(seq, log, st)
        if not rp.exists():
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_bytes(A.get(f'{log}sensors/lidar/{st}.feather'))
        img, kp = tm.front(MS.scan_of(D, seq, row, mirror))
        g, local = tm.bp.describe([img], tm.bp.WEIGHTS)
        kk = torch.from_numpy(kp).cuda()
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, kp=kp.astype(np.int16), desc=local[0][:, kk[:, 0], kk[:, 1]].T.half().cpu().numpy())
        rp.unlink()
        k += 1
    print(f'on demand: {k} entries in {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_ours_extract(a):
    """U's landmark cache for every frame of the non-mirrored parts of a plan key that is not cached yet; frames
    k::n of that list (several processes beside each other). The map builds that follow only read the cache."""
    sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
    import lc as L
    data_q = QSETS[a.qset][0]
    m = L.unified('ours_u', data_q)
    ex = m.m.extract
    blocks, _, _, _ = layout(a.qset, 'all')
    todo = []
    for b in blocks[1:]:
        if b['mirror'] or b['data'] == 'av2':      # Argoverse 2: cached with the NCLT values (av2parts.py)
            continue
        D = Pa.source(b['data'])
        todo += [(b['data'], b['seq'], int(i)) for i in b['frames'] if not ex.path(D.uid(b['seq'], int(i))).exists()]
    mine = todo[a.k::a.n]
    t0 = time.perf_counter()
    for d, sq, i in mine:
        D = Pa.source(d)
        uid = D.uid(sq, i)
        if not ex.path(uid).exists():
            ex(L._frame(uid, D.scan(sq, i)))
    print(f'extract {a.qset} {a.k}/{a.n}: {len(mine)} of {len(todo)} frames, {time.perf_counter() - t0:.0f} s', flush=True)


# ---- methods: describe once, search on an entry range ----------------------------------------------------------
class BevScale:
    """BEVPlace++ (upstream values of the study), global table float16 on the GPU, exact float32 re-rank."""
    K = 32

    def __init__(self):
        self.t = MS.TableBEV()
        self.bp = self.t.bp

    def load(self, dirs, poses):
        import torch
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.poses = poses
        G = [np.load(d / 'G.npy', mmap_mode='r') for d in dirs]
        n = sum(len(g) for g in G)
        self.G16 = torch.empty((n, G[0].shape[1]), dtype=torch.float16, device='cuda')
        self.Gmm, self.starts, base = [], [], 0
        for d, g in zip(dirs, G):                 # read by chunks; the page cache of each chunk is dropped again, so
            fn = str(d / 'G.npy')                 # the 10 GB rule holds at 1,000 km (cgroup counts the page cache)
            with open(fn, 'rb') as fh:
                np.lib.format.read_magic(fh)
                np.lib.format.read_array_header_1_0(fh)
                off0, fd = fh.tell(), fh.fileno()
                row = g.shape[1] * 4
                for c0 in range(0, len(g), 8192):
                    nr = min(8192, len(g) - c0)
                    buf = os.pread(fd, nr * row, off0 + c0 * row)
                    blk = np.frombuffer(buf, np.float32).reshape(nr, g.shape[1])
                    self.G16[base + c0:base + c0 + nr] = torch.from_numpy(blk.copy()).cuda().half()
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            self.Gmm.append(g)
            self.starts.append(base)
            base += len(g)
        self.starts = np.asarray(self.starts)
        self.parts = []
        local = 0
        for d, b0 in zip(dirs, self.starts):
            if (d / 'src.txt').exists():               # rows of a full part (derive)
                sd = d.parent / (d / 'src.txt').read_text().strip()
                off, rows = np.load(sd / 'off.npy'), np.load(d / 'rows.npy')
                A, B = off[rows], off[rows + 1]
            else:
                sd = d
                off = np.load(d / 'off.npy')
                A, B = off[:-1], off[1:]
            self.parts.append((b0, A, B, np.load(sd / 'kp.npy', mmap_mode='r'), np.load(sd / 'desc.npy', mmap_mode='r')))
            local += int((B - A).sum()) * (2 * 2 + 128 * 2)
        self.bp.load_network(self.bp.WEIGHTS)
        self.table_bytes = dict(gpu_fp16=int(self.G16.numel() * 2), disk_global_fp32=int(n * G[0].shape[1] * 4),
                                disk_local=local)
        self.n = n

    def row(self, c):
        j = int(np.searchsorted(self.starts, c, 'right') - 1)
        return np.asarray(self.Gmm[j][c - self.starts[j]], np.float32)

    def describe(self, p):
        import torch
        bp, P = self.bp, self.t.P
        img, kp = self.t.front(p)
        g, local = bp.describe([img], bp.WEIGHTS)
        k = torch.from_numpy(kp).cuda()
        dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
        xq = torch.from_numpy(bp.metric_xy(kp, P['crop'], P['res'], P['pixel_centre'])).cuda()
        torch.cuda.synchronize()
        g32 = g[0].float()
        return dict(g16=g32.half(), g=g32.cpu().numpy(), dq=dq, xq=xq, kp=kp)

    def retrieve(self, q, lo, hi):
        import torch
        s = torch.mv(self.G16[lo:hi], q['g16'])
        k = min(self.K, hi - lo)
        top = torch.topk(s.float(), k).indices.cpu().numpy() + lo
        ex = np.array([float(self.row(int(c)) @ q['g']) for c in top])
        b = int(np.argmax(ex))
        return int(top[b]), float(ex[b]), b != 0          # flip: the float16 top-1 was not the float32 top-1

    def pose(self, q, c):
        import torch
        bp, P = self.bp, self.t.P
        j = int(np.searchsorted(self.starts, c, 'right') - 1)
        base, A, B, kpm, dm = self.parts[j]
        a, b = A[c - base], B[c - base]
        od = getattr(self, 'ondemand', {}).get(j)
        if od is not None:                 # a part without stored local features (Argoverse 2): the on-demand cache
            f = ONDEMAND / od / f'{c - base}.npz'
            if not f.exists():
                self.need.add((od, int(c - base)))
                return None, None
            z = np.load(f)
            kpm, dm, a, b = z['kp'], z['desc'], 0, len(z['kp'])
        T, n = None, 0
        if len(q['kp']) >= 2 and b > a:
            desc = torch.from_numpy(np.asarray(dm[a:b])).cuda().float()
            xy = torch.from_numpy(bp.metric_xy(np.asarray(kpm[a:b]).astype(np.int64), P['crop'], P['res'],
                                               P['pixel_centre'])).cuda()
            nn = torch.argmax(q['dq'] @ desc.T, dim=1)
            gen = torch.Generator(device='cuda').manual_seed(P['seed'])
            R, t, n = bp.rigid_ransac(q['xq'], xy[nn], P['ransac_iters'], P['ransac_thr'], gen)
            if n >= 2:
                T_kq = np.eye(4)
                T_kq[:2, :2], T_kq[:2, 3] = R.cpu().numpy(), t.cpu().numpy()
                T = self.poses[c] @ T_kq
        torch.cuda.synchronize()
        return T, (float(n) if T is not None else None)


class EgoScale:
    """EgoNN (study adapter): global descriptors in memory, local features memory-mapped; ground cut per data set."""

    def __init__(self):
        self.t = MS.TableEgoNN()

    def load(self, dirs, poses):
        self.t.load(dirs, poses)
        self.n = len(self.t.G)
        self.table_bytes = dict(host_global=int(self.t.G.nbytes),
                                disk_local=int(sum(os.path.getsize(d / 'desc.npy') + os.path.getsize(d / 'kp.npy')
                                                   for d in dirs)))

    def describe(self, p):
        g, k, d = self.t.a._embed(p)
        return dict(g=g, k=k, d=d)

    def retrieve(self, q, lo, hi):
        dd = np.linalg.norm(self.t.G[lo:hi] - q['g'], axis=1)
        c = int(np.argmin(dd))
        return c + lo, -float(dd[c]), False

    def pose(self, q, c):
        t = self.t
        j = int(np.searchsorted(t.starts, c, 'right') - 1)
        base, off, kpm, dm = t.parts[j]
        a, b = off[c - base], off[c - base + 1]
        r = t.E.ransac(q['d'], np.asarray(dm[a:b]), q['k'], np.asarray(kpm[a:b]))
        n = len(r.correspondence_set)
        return (t.poses[c] @ np.asarray(r.transformation), float(n)) if n >= 3 else (None, None)


class ScScale:
    """Scan Context (study adapter): ring-key top 10 in the range, then the column-shift distance."""

    def __init__(self):
        self.t = MS.TableSC()
        self.cache = {}

    def load(self, files, poses):
        self.t.load(files, poses)
        self.n = len(self.t.sc)
        self.table_bytes = dict(host=int(self.t.sc.nbytes + self.t.keys.nbytes))

    def describe(self, p):
        self.cache = {}
        q = self.t.desc(np.asarray(p, np.float64))
        return dict(q=q, rk=self.t.rk(q))

    def retrieve(self, q, lo, hi):
        from ellipse_recog.methods.scan_context import sc_distance
        d = np.linalg.norm(self.t.keys[lo:hi] - q['rk'], axis=1)
        k = min(10, len(d))
        cand = np.argpartition(d, k - 1)[:k] + lo
        best = None
        for c in sorted(int(x) for x in cand):
            if c not in self.cache:
                self.cache[c] = sc_distance(q['q'], self.t.sc[c])
            dist, sh = self.cache[c]
            if best is None or (dist, c) < best[:2]:
                best = (dist, c, sh)
        return best[1], 1.0 - best[0], False

    def pose(self, q, c):
        from ellipse_recog.geometry import rot_z
        dist, sh = self.cache[c]
        T = self.t.poses[c].copy()
        T[:3, :3] = T[:3, :3] @ rot_z(sh * 2 * np.pi / self.t.sc.shape[2])
        return T, 1.0 - dist


def scale_method(m):
    return {'bevplace': BevScale, 'egonn': EgoScale, 'sc': ScScale}[m]()


# ---- run ---------------------------------------------------------------------------------------------------------
def peak_host_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def cmd_run(a):
    out = OUT / RUNS / f'{a.qset}_{a.row}_{a.method}{"_dry" if a.limit else ""}.jsonl'
    if out.exists() and not a.force:
        print(f'{out} exists')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    data, qseq = QSETS[a.qset][:2]
    Dq = Pa.source(data)
    t0 = time.perf_counter()
    blocks, n_own, steps, own_box = layout(a.qset, a.row)
    if a.method == 'egonn':
        MS.EGONN_CUT.setdefault('digiforests', -1.8)
    m = scale_method(a.method)
    def ok(wd):
        return (wd / 'sc.npy' if a.method == 'sc' else wd / '.done').exists()

    full_sizes = [len(b['frames']) for b in blocks]
    dirs, have = [], []                            # have: entries available per block
    for b in blocks:
        wd = MS.OUT / 'parts' / a.method / b['name']
        if not ok(wd):
            # a missing full part: the largest cut part of the study (its entries are a prefix of the full part's)
            pre = b['name'].rsplit('_', 1)[0] + '_'
            cut = sorted((int(p.name.rsplit('_', 1)[1]), p) for p in wd.parent.glob(pre + '*')
                         if p.name.rsplit('_', 1)[1].isdigit() and ok(p) and int(p.name.rsplit('_', 1)[1]) < len(b['frames']))
            if not cut:
                break
            n, p = cut[-1]
            b['frames'] = b['frames'][:n]
            dirs.append(p if a.method != 'sc' else p / 'sc.npy')
            have.append(n)
            break                                  # nothing after a cut block
        dirs.append(wd if a.method != 'sc' else wd / 'sc.npy')
        have.append(len(b['frames']))

    def available(st):                             # blocks 1..k-1 complete, the last one needs a prefix
        k = steps[st]['parts']
        if k == 0:
            return len(have) >= 1
        if len(have) < k + 1:
            return False
        need = steps[st]['E'] - sum(full_sizes[1:k])
        return all(have[i] == full_sizes[i] for i in range(1, k)) and have[k] >= need
    avail = [st for st in STEPS if st in steps and available(st)]
    assert avail, 'own map part missing'
    blocks = blocks[:steps[avail[-1]]['parts'] + 1]
    dirs = dirs[:len(blocks)]
    steps = {st: steps[st] for st in avail}
    poses = joint_poses(blocks)
    m.load(dirs, poses)
    if a.method == 'bevplace':                 # parts without stored local features (on demand, two passes)
        m.ondemand = {j: blocks[j]['name'] for j in range(len(blocks))
                      if (MS.OUT / 'parts' / 'bevplace' / blocks[j]['name'] / 'ondemand').exists()}
        m.need = set()
    assert m.n == len(poses), (m.n, len(poses))
    load_s = time.perf_counter() - t0
    q = queries(a.qset)
    if a.limit:
        q = q[np.linspace(0, len(q) - 1, a.limit).astype(int)]
    rows = []
    for i in q:
        p = Dq.scan(qseq, int(i))
        if a.method == 'egonn':
            m.t.E.GROUND_Z = MS.EGONN_CUT[data]
        t1 = time.perf_counter()
        qd = m.describe(p)
        t_desc = time.perf_counter() - t1
        cache = {}

        def pose(c):
            if c not in cache:
                t2 = time.perf_counter()
                T, s = m.pose(qd, c)
                cache[c] = (None if T is None else [float(v) for v in np.asarray(T).ravel()], s,
                            time.perf_counter() - t2)
            return cache[c]

        def search(lo, hi):
            t2 = time.perf_counter()
            c, sim, flip = m.retrieve(qd, lo, hi)
            tr = time.perf_counter() - t2
            T, s, tp = pose(c)
            return dict(c=c, sim=sim, score=s, est=T, t_retr=tr, t_pose=tp, flip=flip)
        r = dict(frame=int(i), t_desc=t_desc, own=search(0, n_own), steps={}, x={})
        for st in steps:
            hi = n_own + steps[st]['E']
            r['steps'][st] = search(0, hi)
            if st != 'own':
                r['x'][st] = search(n_own, hi)
        rows.append(r)
    info = dict(qset=a.qset, row=a.row, method=a.method, n_own=n_own, steps=steps, own_box=own_box,
                block_names=[b['name'] for b in blocks], block_sizes=[len(b['frames']) for b in blocks],
                block_data=[b['data'] for b in blocks], load_s=load_s, queries=len(rows),
                table_bytes=m.table_bytes, host_peak_gb=peak_host_gb(), run_s=time.perf_counter() - t0)
    if a.method in ('bevplace', 'egonn'):
        try:
            import torch
            info['gpu_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        except Exception:                                           # noqa: BLE001
            pass
    if a.method == 'bevplace' and m.need:      # pass 1: the first candidates of on-demand parts; no result written
        nf = out.with_name(out.stem + '.need.json')
        nf.write_text(json.dumps(sorted(m.need)))
        print(f'{a.qset}: {len(m.need)} on-demand entries needed (pass 1), {nf}', flush=True)
        return
    info['ondemand_parts'] = len(getattr(m, 'ondemand', {}))
    with open(out, 'w') as f:
        for x in rows:
            f.write(json.dumps(x) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(info))
    print(f'{a.qset} {a.row} {a.method}: {len(rows)} queries, entries {m.n}, load {load_s:.0f} s, host peak '
          f'{info["host_peak_gb"]:.1f} GB, run {info["run_s"]:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'parts', 'run', 'report', 'ours_parts', 'ondemand', 'ours_extract'])
    ap.add_argument('--k', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    ap.add_argument('--need', default='')
    ap.add_argument('--qset', default='kitti00')
    ap.add_argument('--row', default='all')
    ap.add_argument('--method', default='bevplace')
    ap.add_argument('--only', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--skip', default='')
    ap.add_argument('--derive-only', action='store_true')
    ap.add_argument('--upto', default='')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'report':
        import report
        report.main()
        return
    {'plan': cmd_plan, 'parts': cmd_parts, 'run': cmd_run, 'ours_parts': cmd_ours_parts, 'ondemand': cmd_ondemand, 'ours_extract': cmd_ours_extract}[a.cmd](a)


if __name__ == '__main__':
    main()
