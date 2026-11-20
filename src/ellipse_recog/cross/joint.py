"""Joint map of several datasets in one frame (docs/cross_dataset.md, step B).

Every part (a dataset map, or a distractor copy of one) is turned about the vertical by its own yaw (fixed seed) and
moved to its own place: the parts are laid out in rows (shelf packing of their x, y boxes) with ``gap`` metres between
boxes, so that no two parts share a place (the query range is 100 m, the chance table reaches 40 m + 20 m, the local
term 18 m). The joint map is one ``LandmarkMap``: the objects, observation records and keyframes of all parts with the
indices shifted, so every per-keyframe view, and so every map tuple, is the one of the part's own map.

Distractor copies (step E, a test of cost and chance answers only): the part's map mirrored (y -> -y in its own frame,
so no copy is a true match of a query: a proper rigid motion cannot map a scene onto its mirror image unless the scene
is mirror-symmetric), a fixed random share of its objects kept (``keep``; the observations of the removed ones are
dropped) and every kept object moved by independent Gaussian noise (``jitter`` m), so two copies of one part differ.

``placement.json`` holds per part: name, source map, yaw, offset, the 4 x 4 transform G (own frame -> joint frame),
mirror, keep, jitter, object and keyframe index ranges, length in km. The region lookup (evaluation only) names the part
of a joint-frame position by the nearest map keyframe.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..landmarks.map import LandmarkMap
from .data import COMBINED, JOINT_MAPS, MAPS, map_length_km, members


@dataclass
class Part:
    name: str                          # part name (dataset map name, or e.g. 'fw~3' for a distractor copy)
    source: str                        # map name in data.MAPS
    mirror: bool = False
    keep: float = 1.0
    jitter: float = 0.0
    seed: int = 0
    yaw: float = 0.0
    offset: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    G: list | None = None              # 4 x 4 own -> joint
    objects: list = field(default_factory=lambda: [0, 0])     # [start, end) in the joint map
    keyframes: list = field(default_factory=lambda: [0, 0])
    km: float = 0.0
    kind: str = 'real'                 # 'real' | 'distractor'
    kf_range: list | None = None       # keyframes [a, b) of the source map only (a stretch of the route)
    members: list | None = None        # maps that share the part's frame (data.COMBINED): name, keyframe range


def _transform(yaw: float, offset, mirror: bool) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    G = np.eye(4)
    G[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if mirror:
        G[:3, :3] = G[:3, :3] @ np.diag([1.0, -1.0, 1.0])
    G[:3, 3] = offset
    return G


def _apply(G: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float64) @ G[:3, :3].T + G[:3, 3]


def _stretch(lm: LandmarkMap, a: int, b: int) -> LandmarkMap:
    """The map of keyframes [a, b): their observations, the objects they saw, keyframe indices from 0."""
    sel = (lm.obs_kf >= a) & (lm.obs_kf < b)
    used = np.zeros(len(lm.xyz), bool)
    used[lm.obs_owner[sel & (lm.obs_owner >= 0)]] = True
    new = np.full(len(lm.xyz), -1, np.int64)
    new[used] = np.arange(int(used.sum()))
    owner = np.where(lm.obs_owner[sel] >= 0, new[np.maximum(lm.obs_owner[sel], 0)], -1).astype(np.int32)
    return LandmarkMap(lm.xyz[used], lm.saliency[used], lm.size[used], lm.n_obs[used], {}, lm.keyframes[a:b], lm.kind,
                       (lm.obs_kf[sel] - a).astype(np.int32), owner, None if lm.tag is None else lm.tag[used])


def _copy_map(lm: LandmarkMap, part: Part) -> LandmarkMap:
    """The part's own-frame map after the stretch, keep and jitter rules (identity for a real part)."""
    if part.kf_range is not None:
        lm = _stretch(lm, *part.kf_range)
    if part.keep >= 1.0 and part.jitter <= 0.0:
        return lm
    rng = np.random.default_rng(part.seed)
    keep = rng.random(len(lm.xyz)) < part.keep
    new = np.full(len(lm.xyz), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))
    xyz = lm.xyz[keep] + rng.normal(0.0, part.jitter, (int(keep.sum()), 3)) if part.jitter > 0 else lm.xyz[keep]
    owner = np.where(lm.obs_owner >= 0, new[np.maximum(lm.obs_owner, 0)], -1).astype(np.int32)
    return LandmarkMap(xyz, lm.saliency[keep], lm.size[keep], lm.n_obs[keep], {}, lm.keyframes, lm.kind, lm.obs_kf,
                       owner, None if lm.tag is None else lm.tag[keep])


def build(name: str, parts: list[Part], *, seed: int = 20261120, gap: float = 5000.0, row_width: float = 200_000.0,
          fixed: dict | None = None, log=print) -> Path:
    """Write the joint map ``JOINT_MAPS/<name>/landmarks.npz`` and ``placement.json``; nothing is rebuilt if the folder
    exists. The yaw of part k is the k-th draw of ``default_rng(seed)`` (uniform in [0, 2 pi)). ``fixed``: part name ->
    the placement dict of another joint map (yaw, offset): the part keeps that place (leave-one-out maps keep the places
    of the full joint map); the other parts are laid out after the fixed ones."""
    wd = JOINT_MAPS / name
    if (wd / 'landmarks.npz').exists():
        return wd
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cx = cy = row_h = 0.0
    if fixed:                                      # the new parts start in a new row after the fixed ones
        for p in fixed.values():
            G = np.asarray(p['G'])
            lm = LandmarkMap.load(MAPS[p['source']] / 'landmarks.npz')
            cy = max(cy, float(_apply(G, lm.xyz)[:, 1].max()) + gap)
    xs, sal, size, nobs, kfs, okf, oown, tags = [], [], [], [], [], [], [], []
    n_obj = n_kf = 0
    any_tag = False
    for part in parts:
        lm = _copy_map(LandmarkMap.load(MAPS[part.source] / 'landmarks.npz'), part)
        if lm.obs_kf is None:
            raise RuntimeError(f'{part.source}: the map has no observation records')
        if fixed and part.name in fixed:
            fp = fixed[part.name]
            assert fp['source'] == part.source and bool(fp['mirror']) == part.mirror
            part.yaw, off = float(fp['yaw']), list(fp['offset'])
        else:
            part.yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            R = _transform(part.yaw, [0.0, 0.0, 0.0], part.mirror)
            xr = _apply(R, lm.xyz)
            lo, hi = xr[:, :2].min(0), xr[:, :2].max(0)
            w, h = hi - lo
            if cx > 0 and cx + w > row_width:          # next row
                cx, cy, row_h = 0.0, cy + row_h + gap, 0.0
            off = [float(round(cx - lo[0])), float(round(cy - lo[1])), 0.0]
            cx, row_h = cx + w + gap, max(row_h, h)
        G = _transform(part.yaw, off, part.mirror)
        part.offset, part.G = off, G.tolist()
        part.objects = [n_obj, n_obj + len(lm.xyz)]
        part.keyframes = [n_kf, n_kf + len(lm.keyframes)]
        part.km = map_length_km(lm.keyframes)
        if part.kind == 'real' and part.source in COMBINED and part.kf_range is None:
            part.members = members(part.source)
            part.km = float(sum(m['km'] for m in part.members))
        xs.append(_apply(G, lm.xyz))
        sal.append(lm.saliency)
        size.append(lm.size)
        nobs.append(lm.n_obs)
        kfs.append(np.einsum('ij,kjl->kil', G, lm.keyframes))
        okf.append(lm.obs_kf.astype(np.int64) + n_kf)
        oown.append(np.where(lm.obs_owner >= 0, lm.obs_owner.astype(np.int64) + n_obj, -1))
        any_tag |= lm.tag is not None
        tags.append(np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag, np.int8))
        n_obj += len(lm.xyz)
        n_kf += len(lm.keyframes)
        log(f'  part {part.name}: {len(lm.xyz)} objects, {len(lm.keyframes)} keyframes, {part.km:.2f} km, '
            f'yaw {math.degrees(part.yaw):.1f} deg, offset {off[:2]}')
    from ..gpu.limits import PK_MBITS, QUAD8_ANCHOR_BITS
    if n_obj >= 1 << PK_MBITS:
        log(f'  warning: {n_obj} map objects, above the 2^{PK_MBITS} of the pooled-pair keys of the kernels')
    elif n_obj >= 1 << QUAD8_ANCHOR_BITS:
        log(f'  warning: {n_obj} map objects, above the 2^{QUAD8_ANCHOR_BITS} of the anchor of the 8-byte map quads')
    jm = LandmarkMap(np.concatenate(xs), np.concatenate(sal), np.concatenate(size), np.concatenate(nobs), {},
                     np.concatenate(kfs), 'objects', np.concatenate(okf).astype(np.int32),
                     np.concatenate(oown).astype(np.int32), np.concatenate(tags) if any_tag else None)
    wd.mkdir(parents=True, exist_ok=True)
    jm.save(wd / 'landmarks.npz')
    info = dict(name=name, seed=seed, gap=gap, row_width=row_width, objects=n_obj, keyframes=n_kf,
                km=float(sum(p.km for p in parts)), parts=[asdict(p) for p in parts],
                box=[jm.xyz.min(0).tolist(), jm.xyz.max(0).tolist()], build_s=time.perf_counter() - t0)
    (wd / 'placement.json').write_text(json.dumps(info, indent=1))
    (wd / '.built').write_text(json.dumps({k: v for k, v in info.items() if k != 'parts'}, indent=1))
    log(f'joint map {name}: {n_obj} objects, {n_kf} keyframes, {info["km"]:.1f} km, box {info["box"]}')
    return wd


def _sub_map(jm: LandmarkMap, part: dict) -> LandmarkMap:
    """The objects, keyframes and observation records of one part of a joint map (joint-frame positions)."""
    a, b = part['objects']
    ka, kb = part['keyframes']
    sel = (jm.obs_kf >= ka) & (jm.obs_kf < kb)
    own = jm.obs_owner[sel].astype(np.int64)
    return LandmarkMap(jm.xyz[a:b], jm.saliency[a:b], jm.size[a:b], jm.n_obs[a:b], {}, jm.keyframes[ka:kb], jm.kind,
                       (jm.obs_kf[sel] - ka).astype(np.int32), np.where(own >= 0, own - a, -1).astype(np.int32), None)


def union_caches(name: str, methods: dict, log=print, shard: tuple[int, int] | None = None,
                 out_dir: Path | None = None) -> None:
    """Engine caches of joint map ``name`` as the union of the parts' own caches: every part keeps the map tuples and
    the stop list of its own map (the method's frozen ``map_select``, a share of the part's own tuples), the object
    indices shifted by the part's start. Real parts read the caches of their own maps (``MAPS``; a combined part the
    caches of its members); a distractor part gets its own cache, built by ``build_engine`` on its objects (joint-frame
    positions, its own folder ``OWN_MAPS/parts_<name>/<part>``). The descriptors of a real part are those of its own
    frame: a rigid motion changes them only by rounding (1e-12 m), and the in-place lookup recomputes every descriptor
    from the map objects and visits every cell within the radius plus a margin, so the candidates are the same.
    Object indices are stored as int32 (the kernels read int32; the engine writes int64), descriptors as float64.

    ``methods``: method name -> (EngineConfig, map_select). Writes ``engine_cache_path(<joint folder>, ecfg, sel)``
    (``out_dir``: the same file name in that folder instead)."""
    import gc
    from ..core.engine import config_to_dict
    from ..methods.ours_engine import boreas_views, build_engine, engine_cache_path
    from .data import OWN_MAPS
    wd = JOINT_MAPS / name
    info = placement(wd)
    jm = LandmarkMap.load(wd / 'landmarks.npz')
    for method, (ecfg, sel) in methods.items():
        path = engine_cache_path(wd, ecfg, sel)
        if out_dir is not None:
            path = Path(out_dir) / path.name
        if path.exists():
            log(f'  {method}: {path.name} exists')
            continue
        t0 = time.perf_counter()
        pieces, total, meta = [], 0, []
        for j, p in enumerate(info['parts']):
            if shard is not None:                   # build only the distractor part caches of this shard, no union
                if p.get('kind', 'real') == 'real' or j % shard[1] != shard[0]:
                    continue
                pwd = OWN_MAPS / f'parts_{name}' / p['name']
                if not (pwd / 'landmarks.npz').exists():
                    pwd.mkdir(parents=True, exist_ok=True)
                    _sub_map(jm, p).save(pwd / 'landmarks.npz')
                if not engine_cache_path(pwd, ecfg, sel).exists():
                    build_engine(pwd, ecfg, sel, gpu=False, log=log)
                    gc.collect()
                continue
            if p.get('kind', 'real') == 'real' and not p.get('kf_range') and p.get('keep', 1.0) >= 1.0 \
                    and p.get('jitter', 0.0) <= 0.0:
                mem = p.get('members') or [dict(name=p['source'], objects=[0, p['objects'][1] - p['objects'][0]])]
                for m in mem:
                    src = engine_cache_path(MAPS[m['name']], ecfg, sel)
                    if not src.exists():
                        build_engine(MAPS[m['name']], ecfg, sel, gpu=False, log=log)
                    pieces.append((src, p['objects'][0] + m['objects'][0]))
            else:
                pwd = OWN_MAPS / f'parts_{name}' / p['name']
                if not (pwd / 'landmarks.npz').exists():
                    pwd.mkdir(parents=True, exist_ok=True)
                    _sub_map(jm, p).save(pwd / 'landmarks.npz')
                src = engine_cache_path(pwd, ecfg, sel)
                if not src.exists():
                    build_engine(pwd, ecfg, sel, gpu=False, log=log)
                    gc.collect()
                pieces.append((src, p['objects'][0]))
        if shard is not None:
            log(f'  {method}: shard {shard[0]} of {shard[1]} built')
            continue
        # streamed (docs/scale_limits.md item 4): the parts' caches as memory maps, the union written chunk by chunk,
        # so neither the parts nor the union exist in RAM whole (the same arrays as the whole-array union of before)
        from ..gpu.mapload import CHUNK, NpzWriter, npz_mmap, read_rows
        srcs = []
        for src, off in pieces:
            mm = npz_mmap(src, ('tuples', 'hashes'))
            z = np.load(src, allow_pickle=False)
            ms = json.loads(str(z['meta'])).get('map_select', {})
            del z
            srcs.append((src, off, mm['tuples'], mm['hashes']))
            meta.append(dict(source=str(src), offset=int(off), tuples=int(len(mm['tuples'])),
                             tuples_in=ms.get('tuples_in'), limit=ms.get('limit')))
        total = int(sum(len(t) for _, _, t, _ in srcs))
        width_t, width_h = srcs[0][2].shape[1], srcs[0][3].shape[1]
        tmax = [-1]

        def tuple_chunks():
            for _, off, t, _ in srcs:
                for c0 in range(0, len(t), CHUNK):
                    c = read_rows(t, c0, c0 + CHUNK).astype(np.int64) + off
                    if len(c):
                        tmax[0] = max(tmax[0], int(c.max()))
                    yield c.astype(np.int32)

        def hash_chunks():
            for _, _, _, h in srcs:
                for c0 in range(0, len(h), CHUNK):
                    yield read_rows(h, c0, c0 + CHUNK).astype(np.float64)

        views = boreas_views(jm)
        tmp = path.with_name(path.stem + '.tmp.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        w = NpzWriter(tmp)
        w.add('x', jm.xyz)
        w.add('scale_sigma', 0.0)
        w.add('has_views', True)
        w.add('views_flat', np.concatenate(views).astype(np.int64))
        w.add('views_len', np.array([len(v) for v in views], np.int64))
        del views
        w.stream('tuples', (total, width_t), np.int32, tuple_chunks())
        assert tmax[0] < len(jm.xyz)
        w.stream('hashes', (total, width_h), np.float64, hash_chunks())
        w.add('cfg', json.dumps(config_to_dict(ecfg), default=str))
        w.add('meta', json.dumps(dict(source=str(wd), union=meta, map_select=dict(rule=sel.get('rule'), union=True,
                                                                                  tuples=total))))
        w.add('version', 1)
        w.close()
        del srcs
        tmp.replace(path)
        log(f'  {method}: union of {len(pieces)} caches, {total} map tuples, {time.perf_counter() - t0:.0f} s')
        gc.collect()


def placement(wd: Path) -> dict:
    return json.loads((Path(wd) / 'placement.json').read_text())


class Regions:
    """Part of a joint-frame position (evaluation only): the part of the nearest map keyframe (x, y)."""

    def __init__(self, wd: Path):
        from scipy.spatial import cKDTree
        info = placement(wd)
        self.parts = info['parts']
        lm = np.load(Path(wd) / 'landmarks.npz')
        kf = lm['keyframes'][:, :2, 3]
        self.label = np.empty(len(kf), object)
        for p in self.parts:
            a, b = p['keyframes']
            self.label[a:b] = p['name']
            for m in p.get('members') or []:          # maps that share one frame: the member of the keyframe
                self.label[a + m['keyframes'][0]:a + m['keyframes'][1]] = m['name']
        self.tree = cKDTree(kf)

    def part_of(self, dataset: str) -> dict | None:
        """The real part that holds the map of ``dataset`` (itself or as a member), or None."""
        for p in self.parts:
            if p.get('kind', 'real') != 'real':
                continue
            if p['name'] == dataset or any(m['name'] == dataset for m in p.get('members') or []):
                return p
        return None

    def G(self, name: str) -> np.ndarray:
        p = self.part_of(name)
        if p is None:
            raise KeyError(name)
        return np.asarray(p['G'], np.float64)

    def of(self, xy) -> tuple[str, float]:
        d, i = self.tree.query(np.asarray(xy, np.float64)[:2])
        return str(self.label[i]), float(d)
