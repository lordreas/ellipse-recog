"""Quota of the lookup table (entries kept per sub-cell; design value 256) against map size, development query sets
k13 and n0526 (docs/scale_lookup.md section 15; lead's task of 2026-12-11). Only the quota changes: the table is built
with the lookup option ``quota=Q`` and the read cap per sub-cell is the same value (engine ``cell_cap = Q``), so the
lookup reads every stored entry. Everything else is the frozen final design (U of the set, finer index, member room
65,536, count check, rule A with the map-only statistics of the own map read with the same quota).

  quota.py maps   --qset k13 --steps jm300,j1000   joint maps of k13 at 300 / 1,000 km (own map + the plan's parts) in
                                                   QROOT/maps/joint, quota table of 256 (bench.py joint, folder changed)
  quota.py tables --qset Q --step S --quotas 128,512 [--check]   quota tables of a joint map, built from its blocks into
                                                   the link folder (--check: build 256 and compare with the stored one)
  quota.py nullstat --qset Q --quota q              map-only runs of the own map with quota q (rule A statistics)
  quota.py run --qset Q --step S --quota q [--fmt x8] [--limit N] [--tag T]   answers, 1,000 queries (bench.py run)
  quota.py diag --qset Q --step S --quota q [--limit N]   right entries read (ORACLE; scripts/selectivity/robust_diag.py)
  quota.py table                                    tables (rule A counts, out-of-map answers, entries, GPU, candidates)

Steps: own, 100, 300, 1000, x100 (the distractors of 100 km without the own map). Maps: k13 own, 100, x100 and n0526
own, 100, x100 are the stored maps of sections 11-13; n0526 300 = ``ours_u_n0526_jm300`` and 1000 = the joint map of
nclt0204 (``ours_u_t_nclt0204_j1000``; own map NCLT 2012-01-15, the map of n0526); k13 300 and 1000 are built here
from the parts of the same plans (300: the 100 km parts and mirrored copies, ``bench.mirror_parts``; 1,000: the step
'1000' of ``baseline_scale/plan_1000.json`` for kitti00/all, which has no KITTI part). Every map is used through a link
folder under QROOT/maps/link, so every quota table is written here and not into the stored maps' folders.
Output: data/work/demos/quota/ (maps, null, runs, diag, eval.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('selectivity', 'mapsize', 'lidar_benchmarks', 'scale_lookup'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import bench as B  # noqa: E402

QROOT = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'quota'
LINK = QROOT / 'maps' / 'link'
JOINT = QROOT / 'maps' / 'joint'
PLAN1000 = B.Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'plan_1000.json'
QUOTAS = (128, 256, 512)
STEPS = ('own', '100', '300', '1000', 'x100')
N_TIME = 400


def stored_dir(qs, step):
    """The map folder of a step (not linked)."""
    if qs == 'k13' and step in ('300', '1000'):
        return JOINT / f'ours_u_k13_{"jm300" if step == "300" else "j1000"}' / 'map'
    if qs == 'n0526' and step == '300':
        return B.joint_dir('n0526', 'jm300')
    if qs == 'n0526' and step == '1000':
        return B.joint_dir('t_nclt0204', 'j1000')
    return B.step_dir(qs, step)


def method(qs):
    return B.method(qs)


def link(qs, step):
    """The link folder of a step's map (landmark map and engine cache linked; quota tables written next to them)."""
    m = method(qs)
    return B.link_dir(stored_dir(qs, step), m.m.ecfg, m.m._map_select(), root=LINK)


def blocks_of(qs, step):
    """The blocks (map folder, placement, mirrored) of a joint map, in the order of bench.cmd_joint."""
    import mapsize as Ms
    q = B.QSETS[qs]
    if qs == 'n0526' and step == '1000':
        own, parts = B.own_dir('t_nclt0204'), json.loads(PLAN1000.read_text())['nclt0204/all']['steps']['1000']
        q = B.QSETS['t_nclt0204']
    elif step == '300':
        own, parts = B.own_dir(qs), B.mirror_parts(B.plan(qs), 300.0)
    elif qs == 'k13' and step == '1000':
        own, parts = B.own_dir(qs), json.loads(PLAN1000.read_text())['kitti00/all']['steps']['1000']
    else:
        raise ValueError(f'{qs} {step} is not a joint map')
    pre = f'ours_u_{q["data"]}'
    out = [(own, np.eye(4), False)]
    for p in parts:
        if p.get('ours_dir'):
            base = Path(p['ours_dir'])
        else:
            kf = Ms.part_frames(p)
            base = B.MS / 'parts' / pre / Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf)) / 'map'
        out.append((base, Ms._place(dict(G=Ms.G_of(p), mirror=p['mirror'])), bool(p['mirror'])))
    return out


def npz_rows(path: Path, key: str) -> int:
    import zipfile
    from numpy.lib import format as F
    with zipfile.ZipFile(path) as z, z.open(f'{key}.npy') as f:
        v = F.read_magic(f)
        sh = (F.read_array_header_1_0 if v == (1, 0) else F.read_array_header_2_0)(f)[0]
    return int(sh[0])


def cmd_maps(a):
    """k13 joint maps in QROOT (bench.cmd_joint with its folder changed; quota table of 256)."""
    B.joint_dir = lambda qs, step: JOINT / f'ours_u_{qs}_{step}' / 'map'
    for st in a.steps.split(','):
        plan = str(PLAN1000) if st == 'j1000' else str(B.MS / 'plan.json')
        B.cmd_joint(Namespace(qset=a.qset, steps=st, plan=plan, quota=256, extract=False, tmpdir=a.tmpdir))


def cmd_tables(a):
    """Quota tables of a joint map from its blocks (the selection of build_layout_quota over the whole map)."""
    import os
    from ellipse_recog.gpu.layout_cache import _source, build_layout_quota, layout_path
    from ellipse_recog.gpu.mapload import npz_mmap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    m = method(a.qset)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    lw = link(a.qset, a.step)
    cache = engine_cache_path(lw, ecfg, sel)
    lblocks, off = [], 0
    for wd, _, mirror in blocks_of(a.qset, a.step):
        mm = npz_mmap(engine_cache_path(wd, ecfg, sel), ('tuples', 'hashes'))
        lblocks.append((mm['tuples'], mm['hashes'], off, mirror))
        off += npz_rows(wd / 'landmarks.npz', 'xyz')
    assert off == npz_rows(cache, 'x'), 'the blocks do not give the objects of the joint map'
    stored = layout_path(engine_cache_path(stored_dir(a.qset, a.step), ecfg, sel), ecfg.hash_radius, 'subq256e')
    for q in (int(v) for v in a.quotas.split(',')):
        path = layout_path(cache, ecfg.hash_radius, f'subq{q}e')
        if q == 256 and stored.exists() and not a.check:
            if not path.exists():
                path.symlink_to(stored)                  # the stored table of 256 (valid: same engine cache)
            print(f'{a.qset} {a.step} q256: {path} -> {stored}', flush=True)
            continue
        if a.check:
            path = path.with_name(path.stem + '.check.npz')
        if path.exists():
            print(f'{path} exists', flush=True)
            continue
        build_layout_quota(lblocks, path, ecfg.hash_radius, q, 'even', source=json.dumps(_source(cache)),
                           tmpdir=a.tmpdir, log=lambda s: print(s, flush=True))
        if a.check:
            same = B_layout_equal(path, stored)
            print(f'check: the table of 256 built here equals the stored one: {same}', flush=True)
            os.remove(path)


def cmd_links(a):
    """Link folders of every (set, step), and links to the stored quota tables that are valid for the same engine cache
    (the tables of 128 and 256 of the earlier sections); the missing tables of maps with a full engine cache are built at
    the first load, those of joint maps by ``tables``."""
    from ellipse_recog.gpu.layout_cache import layout_path, valid
    from ellipse_recog.methods.ours_engine import engine_cache_path
    for qs in a.qset.split(','):
        m = method(qs)
        ecfg, sel = m.m.ecfg, m.m._map_select()
        for st in a.steps.split(','):
            sd = stored_dir(qs, st)
            if not (sd / 'landmarks.npz').exists():
                print(f'{qs} {st}: no map at {sd}', flush=True)
                continue
            lw = link(qs, st)
            cache = engine_cache_path(lw, ecfg, sel)
            cands = [engine_cache_path(sd, ecfg, sel)]
            if B.MS in sd.parents:
                cands.append(engine_cache_path(B.link_dir(sd, ecfg, sel), ecfg, sel))   # the bench's link folder
            for q in QUOTAS:
                path = layout_path(cache, ecfg.hash_radius, f'subq{q}e')
                if path.exists() or path.is_symlink():
                    print(f'{qs} {st} q{q}: present (valid {valid(path, cache, ecfg.hash_radius)})', flush=True)
                    continue
                src = next((layout_path(c, ecfg.hash_radius, f'subq{q}e') for c in cands
                            if valid(layout_path(c, ecfg.hash_radius, f'subq{q}e'), cache, ecfg.hash_radius)), None)
                if src is not None:
                    path.symlink_to(src)
                print(f'{qs} {st} q{q}: {"link to " + str(src) if src else "missing"}', flush=True)


def derive_half(src: Path, dst: Path, quota: int, step: int = 1 << 22) -> int:
    """A quota table of ``quota`` from a stored table of a larger quota Q (Q = 2 quota): the even selection keeps the
    entries floor(i n / quota) of a sub-cell of n entries, which are entries floor(2 i n / Q) of the larger table, i.e.
    its entries j = floor(i c / quota) with c its count in that sub-cell (c = Q: the even ones; c < Q: all n = c entries
    were kept). layout_cache.quota_keep gives exactly this rule. Grid origin, key width, cells and source stay. The
    source is read by memory map and the entry arrays are written in chunks (10 GB rule at 1,000 km)."""
    from ellipse_recog.gpu.layout_cache import quota_keep
    from ellipse_recog.gpu.mapload import NpzWriter, npz_mmap
    z = np.load(src)
    Q = int(z['quota'])
    assert Q == 2 * quota and str(z['quota_mode']) == 'even', (Q, quota)
    mm = npz_mmap(src, ('orig', 'mtup'))
    sub = z['substart'].astype(np.int64)
    n = np.diff(sub)
    keep_n = np.minimum(n, quota)                       # quota_keep keeps min(n0, quota) entries of a sub-cell
    K = int(keep_n.sum())
    ranges, s0 = [], 0
    while s0 < len(n):                                   # sub-cell ranges of about `step` entries
        s1 = min(max(int(np.searchsorted(sub, sub[s0] + step, 'right')) - 1, s0 + 1), len(n))
        ranges.append((s0, s1))
        s0 = s1

    def chunks(name):
        for s0, s1 in ranges:
            nn = n[s0:s1]
            a, b = int(sub[s0]), int(sub[s1])
            sid = np.repeat(np.arange(s1 - s0), nn)
            j = np.arange(b - a) - np.repeat(sub[s0:s1] - a, nn)
            k = quota_keep(j, nn[sid], quota, 'even')
            assert int(k.sum()) == int(keep_n[s0:s1].sum())
            yield np.asarray(mm[name][a:b])[k]
    substart = np.zeros(len(n) + 1, np.int64)
    substart[1:] = np.cumsum(keep_n)
    NS = 1 << int(z['dim'])
    cstart = np.r_[substart[::NS][:len(z['ukeys'])], K].astype(np.int64)
    tmp = dst.with_name(dst.stem + '.tmp.npz')
    w = NpzWriter(tmp)
    for key in ('version', 'source', 'radius', 'form', 'dim', 'width'):
        w.add(key, z[key].item() if z[key].shape == () else z[key])
    w.add('M', K)
    for key in ('lo', 'bits', 'ukeys'):
        w.add(key, z[key] if z[key].shape != () else z[key].item())
    w.add('cstart', cstart.astype(np.int32))
    w.add('substart', substart.astype(np.int32))
    w.add('quota', int(quota))
    w.add('quota_mode', 'even')
    w.add('M_full', int(z['M_full']))
    w.stream('orig', (K,), np.int32, chunks('orig'))
    w.stream('mtup', (K, 3), np.int32, chunks('mtup'))
    w.close()
    tmp.replace(dst)
    return K


def cmd_derive(a):
    """Quota table of 128 derived from the table of 256 of a step (``--check``: into a check file, compared with the table
    built from the blocks)."""
    from ellipse_recog.gpu.layout_cache import layout_path, valid
    from ellipse_recog.methods.ours_engine import engine_cache_path
    m = method(a.qset)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    cache = engine_cache_path(link(a.qset, a.step), ecfg, sel)
    src = layout_path(cache, ecfg.hash_radius, 'subq256e')
    dst = layout_path(cache, ecfg.hash_radius, 'subq128e')
    if a.check:
        dst = dst.with_name(dst.stem + '.derived.npz')
    elif dst.exists():
        print(f'{dst} exists', flush=True)
        return
    K = derive_half(src, dst, 128)
    print(f'{a.qset} {a.step}: quota 128 derived from 256, {K} entries kept; valid {valid(dst, cache, ecfg.hash_radius)}',
          flush=True)
    if a.check:
        ref = layout_path(cache, ecfg.hash_radius, 'subq128e')
        print(f'check: equal to the table built from the blocks: {B_layout_equal(dst, ref)}', flush=True)
        dst.unlink()


def B_layout_equal(a: Path, b: Path) -> bool:
    za, zb = np.load(a), np.load(b)
    ka = sorted(k for k in za.files if k != 'source')
    return ka == sorted(k for k in zb.files if k != 'source') and all(np.array_equal(za[k], zb[k]) for k in ka)


def cmd_nullstat(a):
    """bench.cmd_nullstat with the design q<Q> (quota Q, read cap Q, f32) on the own map's link folder."""
    B.NULL_DESIGNS[f'q{a.quota}'] = (a.quota, f'inplace:fmt=f32,sub=1,quota={a.quota}')
    own = link(a.qset, 'own')
    B.own_dir = lambda qs: own
    B.cmd_nullstat(Namespace(qset=a.qset, design=f'q{a.quota}', null_variant='', null_out=str(QROOT / 'null')))


def rule_a(qs, q):
    """Tail models of rule A (best count, lead) of quota q (as scale_chain.py: map_null.file_rule of the map-only runs)."""
    import map_null as MN
    r = MN.file_rule(np.load(null_file(qs, q)))
    ok = np.isfinite(r['best'])
    return MN.tail_model(r['best'][ok]), MN.tail_model(r['lead'][ok])


def accepted(rows, tb, tl):
    import map_null as MN
    out = []
    for r in rows:
        sc, pk, g = r.get('lm_score'), r.get('lm_pick'), r.get('lm_margin')
        if r.get('est') is None or sc is None or pk is None or g is None:
            out.append(False)
            continue
        with np.errstate(all='ignore'):
            out.append(bool(-np.log10(MN.tail_p(float(sc[int(pk)]), tb)) >= 3 and -np.log10(MN.tail_p(float(g), tl)) >= 3))
    return out


def classify(qs, rows, acc, out_map):
    """bench.classify with rule A in place of the frozen pair (ground truth: evaluation only)."""
    z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
    f = np.load(B.OUT / 'queries' / f'{qs}_frames.npy')
    T_true = {int(i): (z['T'][k], z['dist'][k]) for k, i in enumerate(f)}
    lo, hi = z['box'][0] - 500, z['box'][1] + 500
    c = dict(found=0, near=0, wrong=0, distractor=0, answers=0)
    for r, ok in zip(rows, acc):
        if not ok:
            continue
        c['answers'] += 1
        if out_map:
            continue
        Tg, _ = T_true[r['frame']]
        T = np.asarray(r['est']).reshape(4, 4)
        if not ((T[:2, 3] >= lo).all() and (T[:2, 3] <= hi).all()):
            c['distractor'] += 1
            continue
        te = np.linalg.norm(T[:3, 3] - Tg[:3, 3])
        re = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1) / 2, -1, 1)))
        c['found' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'] += 1
    return c


FIELDS = ('est', 'lm_score', 'lm_pick', 'lm_margin', 'top_t', 'g_t', 'g_votes', 'g_count')
# stored rows of the same configuration (docs/scale_lookup.md sections 12-14): quota table of 128 / 256 (f32, none),
# and for 512 the plain sub-cell layout with the read cap of 512 (it reads the entries the quota table of 512 keeps)
STORED = {128: ('member=65536+ccap=128_q128',), 256: ('member=65536+ccap=256_q256', 'member=65536+ccap=256_fin'),
          512: ('member=65536+ccap=512_subf',)}
STORED_STEP = {('n0526', '300'): 'jm300', ('n0526', '1000'): 'tj1000'}


def cmd_table(a):
    from ellipse_recog.gpu.layout_cache import layout_path
    from ellipse_recog.methods.ours_engine import engine_cache_path
    out = []
    for qs in ('k13', 'n0526'):
        m = method(qs)
        ecfg, sel = m.m.ecfg, m.m._map_select()
        for q in QUOTAS:
            tb, tl = rule_a(qs, q) if null_file(qs, q).exists() else (None, None)
            for st in STEPS:
                f = next(iter(sorted((QROOT / 'runs' / qs / st).glob(f'member=65536+ccap={q}_q{q}*.jsonl'))), None) \
                    if (QROOT / 'runs' / qs / st).exists() else None
                src = 'this study'
                sdir = B.OUT / 'runs' / qs / STORED_STEP.get((qs, st), st)
                stored = [sdir / f'{v}.jsonl' for v in STORED[q] if (sdir / f'{v}.jsonl').exists()]
                if f is None and stored:
                    f, src = stored[0], 'stored'
                if f is None:
                    continue
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                meta = json.loads(f.with_suffix('.meta.json').read_text()) if f.with_suffix('.meta.json').exists() else {}
                e = dict(qset=qs, step=st, quota=q, file=str(f.relative_to(B.Dm.MAIN)), source=src, queries=len(rows))
                if tb is not None:
                    acc = accepted(rows, tb, tl)
                    e.update(classify(qs, rows, acc, st.startswith('x')))
                e['cand_med'] = float(np.median([r['counts'].get('candidates', 0) for r in rows])) if rows and 'counts' in rows[0] else None
                e['gpu_resident_gb'] = (meta.get('map') or {}).get('gpu_resident_gb')
                e['gpu_peak_gb'] = meta.get('gpu_peak_gb')
                lay = layout_path(engine_cache_path(LINK / stored_dir(qs, st).parent.name / 'map', ecfg, sel),
                                  ecfg.hash_radius, f'subq{q}e')
                if lay.exists():
                    zl = np.load(lay)
                    e['kept'] = int(zl['M'])
                    e['triples_map'] = int(zl['M_full'])                       # all map triples (before the quota)
                if src == 'this study' and stored:                    # the same queries in the stored rows
                    y = {r['frame']: r for r in map(json.loads, stored[0].read_text().splitlines())}
                    e['equal_stored'] = sum(all(r.get(k) == y[r['frame']].get(k) for k in FIELDS if k in y[r['frame']])
                                            for r in rows if r['frame'] in y)
                    e['stored_file'] = str(stored[0].relative_to(B.Dm.MAIN))
                dg = QROOT / 'diag' / f'{qs}_{st}_q{q}.jsonl'
                if not dg.exists() and q == 256:
                    dg = Path(B.Dm.MAIN / 'data/work/demos/selectivity/robust') / f'{qs}_{st}.jsonl'
                if dg.exists():
                    d = [json.loads(x) for x in dg.read_text().splitlines() if x.strip()]
                    d = [r for r in d if r.get('positive')]                      # positives (as robust_diag table)
                    rm = np.array([r['right_map'] for r in d], float)
                    rd = np.array([r['right_read'] for r in d], float)
                    e['diag'] = dict(file=str(dg.relative_to(B.Dm.MAIN)), positives=len(d),
                                     right_map_med=float(np.median(rm)), right_read_med=float(np.median(rd)),
                                     share_read=float(rd.sum() / max(rm.sum(), 1)))
                out.append(e)
                print(json.dumps(e), flush=True)
    (QROOT / 'eval.json').write_text(json.dumps(out, indent=1))
    L = ['| set | step | quota | found / near / wrong / distractor (rule A) | out-of-map answers | entries kept (share of '
         'the map triples) | candidates per query (median) | right entries read, ORACLE: share (median read / in the '
         'map) | source |', '|---|---|---|---|---|---|---|---|---|']
    for e in out:
        x = e['step'].startswith('x')
        res = '-' if x or 'found' not in e else f"{e['found']} / {e['near']} / {e['wrong']} / {e['distractor']}"
        oom = str(e.get('answers', '-')) if x else '-'
        kept = '-'
        if e.get('kept'):
            kept = f"{e['kept'] / 1e6:.1f} M" + (f" ({100 * e['kept'] / e['triples_map']:.0f}%)" if e.get('triples_map')
                                                 else '')
        dg = e.get('diag')
        dcell = f"{dg['share_read']:.3f} ({dg['right_read_med']:.0f} / {dg['right_map_med']:.0f})" if dg else '-'
        src = 'stored'
        if e['source'] != 'stored':
            src = 'this study' + (f", {e['equal_stored']} of 1,000 equal to the stored read-cap row"
                                  if 'equal_stored' in e else '')
        L.append(f"| {e['qset']} | {e['step']} | {e['quota']} | {res} | {oom} | {kept} | {e['cand_med'] / 1e6:.2f} M | "
                 f"{dcell} | {src} |")
    (QROOT / 'table_answers.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def cmd_run(a):
    """bench.cmd_run (cached landmarks, all 1,000 queries) on the link folder of the step, quota Q, read cap Q."""
    lw = link(a.qset, a.step)
    B.step_dir = lambda qs, step: lw
    B.cmd_run(Namespace(qset=a.qset, step=a.step, variants=f'member=65536+ccap={a.quota}', limit=a.limit,
                        tag=f'_q{a.quota}{a.fmt}{a.tag}', gpu_gb=10.0, lookup=f'inplace:fmt={a.fmt},sub=1,quota={a.quota}',
                        runs=str(QROOT / 'runs'), maps_link='', codes='', hash_radius=0.0, frontend=False))


def null_file(qs, q):
    """Rule-A statistics of quota q: 256 the stored q256 design; 512 the stored sub512 design (plain sub-cell layout,
    read cap 512: the entries the quota table of 512 keeps); 128 the map-only runs of this study."""
    return {256: B.OUT / 'null' / f'{qs}_q256.npz', 512: B.OUT / 'null' / f'{qs}_sub512.npz',
            128: QROOT / 'null' / f'{qs}_q128.npz'}[q]


def cmd_diag(a):
    """robust_diag.py run on the step's link folder with quota Q (output and rule-A file of this study)."""
    import robust_diag as RD
    d = QROOT / 'null_as256' / f'q{a.quota}'                 # robust_diag reads <qset>_q256.npz: the file of quota Q
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{a.qset}_q256.npz'
    if not f.exists():
        f.symlink_to(null_file(a.qset, a.quota))
    RD.NULL = d
    RD.OUTD = QROOT / 'diag'
    RD.cmd_run(Namespace(qset=a.qset, step=a.step, map_dir=str(link(a.qset, a.step)), limit=a.limit,
                         variant=f'member=65536+ccap={a.quota}', lookup=f'inplace:fmt=none,sub=1,quota={a.quota}',
                         gpu_gb=10.0, tag=f'_q{a.quota}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['maps', 'tables', 'links', 'derive', 'nullstat', 'run', 'diag', 'table'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--step', default='own')
    ap.add_argument('--steps', default='jm300,j1000')
    ap.add_argument('--quota', type=int, default=256)
    ap.add_argument('--quotas', default='128,512')
    ap.add_argument('--fmt', default='x8')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--tmpdir', default=None)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
