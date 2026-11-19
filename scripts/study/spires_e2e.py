"""End-to-end localisation on Oxford Spires, Christ Church (docs/spires_e2e.md, 2026-11-19).

Map: ``2024-03-18-christ-church-02`` (607 keyframes, one per metre of travel); queries: ``2024-03-18-christ-church-03``
(252, one per metre). The methods are the kernel methods of configs/spires/e2e.toml with the frozen Boreas values.

Landmark sets (``--set``), from the landmark caches of scripts/study/extractor_planes.py
(``data/work/demos/extractors/spires[_sub]/cache/<uid>.npz``; computed from the points and the IMU only):

  obj1     today's objects (frozen values), extracted on the cloud levelled with the IMU gravity; one scan
  objsub   the same on the submap of 1 s (11 scans joined with scan-to-scan GICP odometry, no ground truth)
  clu1     plane clusters (no vertical), one scan
  clusub   plane clusters, submap of 1 s
  objc1    obj1 plus the three-plane corners with the 1.6 m support (Landmarks.tag 1), a corner within 0.4 m of an
           object dropped (landmarks/objects_corners.combine)
  objcsub  objsub plus the corners of the submap

Frames. The cached positions are in the scan frame. For the object sets (``obj*``) the method gets them levelled with
the IMU (x_level = R x_scan, R = the smallest rotation that turns the IMU "up" into +z; the triples and today's bins need
the vertical) and its answer T is turned back: T_scan = T [R 0; 0 1]. The cluster sets go to the method in the scan
frame (no levelling). The map: the landmarks of every map keyframe moved with its true pose (map builder) and merged as
``landmarks.map.build_landmark_map`` does (0.6 m, seen in at least 2 keyframes; per tag for the corner sets).

Ground truth: read by the map builder (keyframe poses) and the evaluation (query poses, hall / staircase, distance to
the map drive) only; a method's ``localize`` gets a frame with no points and the query landmarks.

Evaluation (fixed rule): found = answered within 2 m and 5 deg of the truth; wrong place = answered beyond 15 m; near =
answered, not found, within 15 m. No ICP.

  run     --set S --methods m1 m2 ... [--run-id ID]   results in data/work/runs/<ID> (default scale-x-spires-<set>)
  report  [--runs ID ...]                             tables in data/work/demos/spires_e2e/
  counts  --set S [--methods ...]                     query and map tuples with a corner (tag), offline

    scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/study/spires_e2e.py run --set obj1 --methods v3_quat_nb_q ours_gpu_tri_comb
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

EXT = work_root() / 'demos' / 'extractors'
OUT = work_root() / 'demos' / 'spires_e2e'
MAPS = work_root() / 'maps' / 'spires_cc'
CONFIG = REPO / 'configs' / 'spires' / 'e2e.toml'
SPIRES_QUERY = '2024-03-18-christ-church-03'
STAIRCASE_Z = 5.3               # sensor below this height in the site frame: the staircase (docs/extractor_planes.md)
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
MERGE_RADIUS, MIN_OBS, DEDUP = 0.6, 2, 0.4
# set -> (cache folder, landmark key, corners key or None, level with the IMU); folders under EXT, or under OUT for the
# caches of this script (``extract``)
SETS = {
    'obj1': ('spires', 'objects', None, True),
    'objsub': ('spires_sub', 'objects', None, True),
    'clu1': ('spires', 'plane_clusters', None, False),
    'clusub': ('spires_sub', 'plane_clusters', None, False),
    'objc1': ('spires', 'objects', 'plane_corners_r16', True),
    'objcsub': ('spires_sub', 'objects', 'plane_corners_r16', True),
    # the one changed value of experiment 1: today's objects with a horizontal minimum range of 1.0 m instead of the
    # 2.5 m of the vehicle body (1.0 m: the value of docs/extractor_planes.md for this hand-held sensor)
    'obj1r10': ('r10/spires', 'objects_r10', None, True),
    'objsubr10': ('r10/spires_sub', 'objects_r10', None, True),
}
MIN_RANGE_CHANGED = 1.0
OBJECTS_FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)


def cache_dir(folder: str) -> Path:
    return (OUT if folder.startswith('r10/') else EXT) / folder / 'cache'


def level_rotation(up: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns ``up`` into +z (as scripts/study/extractor_planes.level_rotation)."""
    from scipy.spatial.transform import Rotation
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s, c = np.linalg.norm(v), float(up @ z)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def items() -> tuple[pd.DataFrame, pd.DataFrame]:
    it = pd.read_csv(EXT / 'spires' / 'items.csv')
    return it[it['set'] == 'map'].reset_index(drop=True), it[it['set'] == 'query'].reset_index(drop=True)


def landmarks(set_name: str, uids) -> tuple[dict, dict, dict]:
    """Landmarks (scan frame) of every uid, the true pose of every uid (map builder and evaluation only) and the
    number of corners dropped as duplicates."""
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.landmarks.objects_corners import combine
    folder, key, ckey, _ = SETS[set_name]
    out, truth, dropped = {}, {}, {}
    for u in uids:
        z = np.load(cache_dir(folder) / f'{u}.npz')
        lm = Landmarks(z[f'{key}_xyz'].astype(np.float32), z[f'{key}_sal'], z[f'{key}_size'], {}, key)
        if ckey is not None:
            c = Landmarks(z[f'{ckey}_xyz'].astype(np.float32), z[f'{ckey}_sal'], z[f'{ckey}_size'], {}, 'plane_corners')
            lm, dropped[u] = combine(lm, c, DEDUP)
        out[u], truth[u] = lm, z['T']
    return out, truth, dropped


def _frame(uid: str):
    from ellipse_recog.api import Frame
    e = np.zeros((0, 3), np.float32)
    return Frame(uid, e, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((1, 1, 3), np.uint8), np.eye(3),
                 np.eye(4))


def build_map(set_name: str, M: pd.DataFrame, lms: dict, truth: dict) -> Path:
    """Map workdir with landmarks.npz (the map builder: keyframe landmarks moved with the true poses, merged)."""
    from ellipse_recog.api import MapFrame
    from ellipse_recog.landmarks.map import build_landmark_map
    wd = MAPS / set_name
    if (wd / 'landmarks.npz').exists():
        return wd
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames = (MapFrame(_frame(u), truth[u]) for u in M['uid'])
    lm = build_landmark_map(frames, lambda f: lms[f.uid], merge_radius=MERGE_RADIUS, min_obs=MIN_OBS)
    lm.save(wd / 'landmarks.npz')
    info = dict(set=set_name, keyframes=len(M), landmarks=len(lm), build_s=time.perf_counter() - t0,
                tagged=int((lm.tag > 0).sum()) if lm.tag is not None else 0,
                merge_radius=MERGE_RADIUS, min_obs=MIN_OBS, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (wd / '.built').write_text(json.dumps(info, indent=1))
    print(f'map {set_name}: {info}', flush=True)
    return wd


def _stats(text: str) -> dict:
    out = {}
    for tok in str(text).split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def _git() -> str:
    from ellipse_recog.eval.runner import git_commit
    return git_commit()


def cmd_run(a):
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.geometry import pose_errors
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.spires import SpiresSequence
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    M, Q = items()
    if a.limit:                                         # smoke test only
        Q = Q.iloc[:a.limit]
    lms, truth, dropped = landmarks(a.set, list(M['uid']) + list(Q['uid']))
    wd = build_map(a.set, M, lms, truth)
    level = SETS[a.set][3]
    seq = SpiresSequence(SPIRES_QUERY)
    # query input: levelled with the IMU (object sets) or the scan frame; no ground truth
    qin = {}
    for r in Q.itertuples():
        lm = lms[r.uid]
        R = level_rotation(seq.up_lidar(seq.times[int(r.scan)])) if level else np.eye(3)
        x = (np.asarray(lm.xyz, np.float64) @ R.T).astype(np.float32)
        qin[r.uid] = (Landmarks(x, lm.saliency, lm.size, {}, lm.kind, 0.0, lm.tag), R)
    # evaluation only
    kf_pos = np.array([truth[u][:3, 3] for u in M['uid']])
    run_id = a.run_id or f'scale-x-spires-{a.set}'
    rd = work_root() / 'runs' / run_id
    (rd / 'results').mkdir(parents=True, exist_ok=True)
    man_path = rd / 'manifest.json'
    man = json.loads(man_path.read_text()) if man_path.exists() else dict(set=a.set, methods={}, maps={})
    man.update(set=a.set, level=level, map_dir=str(wd), map=json.loads((wd / '.built').read_text()), git=_git(),
               queries=len(Q), keyframes=len(M), config=str(CONFIG.relative_to(REPO)))
    for name in a.methods:
        path = rd / 'results' / f'{name}.jsonl'
        if path.exists() and not a.force:
            print(f'{run_id}/{name}: exists, skipped', flush=True)
            continue
        p = dict(cfg[name])
        m = make_method(p.pop('method'), p)
        m.name = name
        t0 = time.perf_counter()
        m.load_map(wd)
        load_s = time.perf_counter() - t0
        provider = {}
        m.extract = lambda frame: provider[frame.uid]          # the query landmarks (no ground truth)
        rows = []
        for r in Q.itertuples():
            lm, R = qin[r.uid]
            provider[r.uid] = lm
            status, err = 'ok', ''
            try:
                est = m.localize(_frame(r.uid), None)
            except Exception as e:                              # recorded per query
                from ellipse_recog.api import Estimate
                est, status, err = Estimate.none(), 'error', f'{type(e).__name__}: {e}'[-300:]
            T = None
            if est.T_map_lidar is not None:
                L = np.eye(4)
                L[:3, :3] = R
                T = np.asarray(est.T_map_lidar) @ L
            elif status == 'ok':
                status = 'none'
            Tg = truth[r.uid]
            te, re = pose_errors(T, Tg)
            st = _stats(est.debug.get('text', ''))
            rows.append(dict(
                method=name, uid=r.uid, scan=int(r.scan), part='staircase' if Tg[2, 3] < STAIRCASE_Z else 'hall',
                view_m=float(np.min(np.linalg.norm(kf_pos - Tg[:3, 3], axis=1))), status=status, error=err,
                est=None if T is None else [float(v) for v in T.ravel()], gt=[float(v) for v in Tg.ravel()],
                te=te if np.isfinite(te) else None, re=re if np.isfinite(re) else None,
                n=len(lm), n_tag=int((lm.tag > 0).sum()) if lm.tag is not None else 0,
                corners_dropped=int(dropped.get(r.uid, 0)),
                **{k: st[k] for k in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'count', 'votes')
                   if k in st},
                log10_nfa=float(est.debug['log10_nfa']) if 'log10_nfa' in est.debug else None,
                count_far=int(est.debug['count_far']) if 'count_far' in est.debug else None,
                chance_p=float(est.debug['chance_p']) if 'chance_p' in est.debug else None,
                **_groups_vs_truth(est.debug, Tg, R),
                **{f't_{k}': float(v) for k, v in est.timing.items()}))
        with open(path, 'w') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
        d = pd.DataFrame(rows)
        info = dict(config=m.config(), load_map_s=load_s, map_landmarks=int(len(m.lmap.xyz)),
                    map_tuples=_map_tuples(m), gpu_resident_mb=float(d['t_gpu_resident_mb'].median())
                    if 't_gpu_resident_mb' in d else None)
        man['methods'][name] = info
        man_path.write_text(json.dumps(man, indent=1, default=str))
        s = summary(d)
        print(f"{run_id}/{name}: found {s['found']} near {s['near']} wrong {s['wrong']} answered {s['answered']} "
              f"of {len(d)}; engine {s['ms']:.2f} ms; map tuples {info['map_tuples']}", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


def _groups_vs_truth(debug: dict, Tg: np.ndarray, R: np.ndarray) -> dict:
    """Diagnosis on the evaluation side: horizontal distance of the top group (decision order: highest count, ties
    by votes; the accepted one first) to the true position; whether a group within 2 m of the truth exists (with its
    count); the rival of the ratio rule (the best group more than 5 m from the top group): its distance to the truth
    and its heading difference to the true heading of the query frame (``R``: the levelling of the query input)."""
    t = debug.get('group_t')
    if t is None or not len(t):
        return dict(top_dist=None, true_group_count=None, rival_dist=None, rival_dyaw=None)
    t = np.asarray(t, np.float64)
    d = np.linalg.norm(t[:, :2] - Tg[:2, 3], axis=1)
    cnt = np.asarray(debug['group_count'])
    near = d <= 2.0
    out = dict(top_dist=float(d[0]), true_group_count=int(cnt[near].max()) if near.any() else None, rival_dist=None,
               rival_dyaw=None)
    far = np.flatnonzero(np.linalg.norm(t[:, :2] - t[0, :2], axis=1) > 5.0)
    if len(far):
        j = far[np.argmax(cnt[far])]                     # first of the largest count in decision order
        Rq = Tg[:3, :3] @ R.T
        yaw_true = np.arctan2(Rq[1, 0], Rq[0, 0])
        dy = (float(np.asarray(debug['group_yaw'])[j]) - yaw_true + np.pi) % (2 * np.pi) - np.pi
        out.update(rival_dist=float(d[j]), rival_dyaw=float(np.degrees(abs(dy))))
    return out


def _map_tuples(m) -> int | None:
    be = getattr(m, 'backend', None)
    for attr in ('n_tuples', 'T'):
        if be is not None and hasattr(be, attr):
            return int(getattr(be, attr))
    return None


# ---- tables ------------------------------------------------------------------------------------------
def classify(d: pd.DataFrame) -> pd.Series:
    ans = d['est'].notna()
    te = d['te'].astype(float)
    re = d['re'].astype(float)
    found = ans & (te <= FOUND_M) & (re <= FOUND_DEG)
    wrong = ans & (te > WRONG_M)
    near = ans & ~found & ~wrong
    return pd.Series(np.select([found, near, wrong], ['found', 'near', 'wrong'], 'none'), index=d.index)


def summary(d: pd.DataFrame) -> dict:
    c = classify(d)
    f = c == 'found'
    wm = (d['t_gpu_peak_mb'] - d['t_gpu_resident_mb']) if 't_gpu_peak_mb' in d else pd.Series(np.nan, index=d.index)
    return dict(queries=len(d), answered=int((c != 'none').sum()), found=int(f.sum()), near=int((c == 'near').sum()),
                wrong=int((c == 'wrong').sum()), found_hall=int((f & (d['part'] == 'hall')).sum()),
                found_stair=int((f & (d['part'] == 'staircase')).sum()),
                te_med=float(d.loc[f, 'te'].median()) if f.any() else np.nan,
                re_med=float(d.loc[f, 're'].median()) if f.any() else np.nan,
                cand_med=float(d['candidates'].median()) if 'candidates' in d else np.nan,
                n_med=float(d['n'].median()), ms=1000 * float(d['t_backend_s'].median()) if 't_backend_s' in d
                else np.nan, ms_p90=1000 * float(d['t_backend_s'].quantile(0.9)) if 't_backend_s' in d else np.nan,
                wm_med=float(wm.median()), wm_max=float(wm.max()),
                errors=int((d['status'] == 'error').sum()))


def failure_modes(d: pd.DataFrame) -> list[str]:
    c = classify(d)
    none = c == 'none'
    top = d['top_dist'].astype(float)
    true_top = none & (top <= 2.0)
    ratio_fail = d['count'].astype(float) < 3 * np.maximum(d['count_far'].astype(float), 1)
    bound_fail = d['log10_nfa'].astype(float) >= -2
    r_only, b_only, both = true_top & ratio_fail & ~bound_fail, true_top & ~ratio_fail & bound_fail, \
        true_top & ratio_fail & bound_fail
    has_true = d['true_group_count'].notna()
    no_groups = none & d['top_dist'].isna()
    return [str(int((c == 'found').sum())), str(int(((c == 'near') | (c == 'wrong')).sum())),
            f'{int(r_only.sum())} / {int(b_only.sum())} / {int(both.sum())}',
            f"{d.loc[true_top, 'count'].median():.0f}, {d.loc[true_top, 'count_far'].median():.0f}"
            if true_top.any() else '-',
            str(int((none & ~true_top & has_true).sum())), str(int((none & ~has_true & ~no_groups).sum())),
            str(int(no_groups.sum()))]


def load_run(run_id: str) -> tuple[dict, dict]:
    rd = work_root() / 'runs' / run_id
    man = json.loads((rd / 'manifest.json').read_text())
    out = {}
    for p in sorted((rd / 'results').glob('*.jsonl')):
        out[p.stem] = pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])
    return man, out


BANDS = (0, 1, 2, 5, 10)


def cmd_report(a):
    OUT.mkdir(parents=True, exist_ok=True)
    runs = a.runs or sorted(p.name for p in (work_root() / 'runs').glob('scale-x-spires-*'))
    lines = ['# Spires Christ Church 03 against 02: end-to-end runs', '',
             f'Found = answered within {FOUND_M} m and {FOUND_DEG} deg; wrong place = answered beyond {WRONG_M} m; '
             'near = the other answers. Engine time = the method\'s back-end time per query (median, p90); working '
             'memory = GPU peak minus resident (median / largest); map tuples = after the stop list.', '',
             '| Run | Set | Method | Answered | Found (hall / staircase) | Near | Wrong | Error of found: m, deg (median) '
             '| Landmarks per query (median) | Candidates (median) | Engine ms (median, p90) | Working MB '
             '(median / max) | Map landmarks | Map tuples | Resident MB |',
             '|' + '---|' * 15]
    bands = ['', '## Found against the distance to the nearest map keyframe', '',
             '| Run | Method | ' + ' | '.join(f'{lo}-{hi} m' for lo, hi in zip(BANDS[:-1], BANDS[1:])) + ' |',
             '|' + '---|' * (len(BANDS) + 1)]
    rows = []
    for rid in runs:
        man, res = load_run(rid)
        for name, d in res.items():
            s = summary(d)
            mi = man['methods'].get(name, {})
            rows.append(dict(run=rid, set=man['set'], method=name, **s, map_landmarks=mi.get('map_landmarks'),
                             map_tuples=mi.get('map_tuples'), resident=mi.get('gpu_resident_mb')))
            lines.append(f"| {rid} | {man['set']} | {name} | {s['answered']} | {s['found']} ({s['found_hall']} / "
                         f"{s['found_stair']}) | {s['near']} | {s['wrong']} | {s['te_med']:.2f}, {s['re_med']:.2f} | "
                         f"{s['n_med']:.0f} | {s['cand_med']:.0f} | {s['ms']:.2f}, {s['ms_p90']:.2f} | "
                         f"{s['wm_med']:.1f} / {s['wm_max']:.1f} | {mi.get('map_landmarks')} | {mi.get('map_tuples')} | "
                         f"{mi.get('gpu_resident_mb', float('nan')):.1f} |")
            c = classify(d)
            cut = pd.cut(d['view_m'], BANDS, right=False)
            cells = []
            for band in cut.cat.categories:
                sel = (cut == band).to_numpy()
                cells.append(f"{int((c[sel] == 'found').sum())} / {int(sel.sum())}" if sel.any() else '-')
            bands.append(f'| {rid} | {name} | ' + ' | '.join(cells) + ' |')
    diag = ['', '## Why queries are not found (diagnosis with the truth, evaluation side)', '',
            'Top group = the first group in decision order (highest count, ties by votes). "Top true" = its position '
            'within 2 m of the truth (horizontal). Refused by: ratio = top count below 3 x the best group more than 5 m '
            'away; bound = log10 NFA not below -2. Median counts over the "top true, refused" queries.', '',
            '| Run | Method | Found | Other answer | Top true, refused: ratio only / bound only / both | Top count, rival '
            'count (median) | True group not on top | No group within 2 m | No groups |', '|' + '---|' * 9]
    for rid in runs:
        man, res = load_run(rid)
        for name, d in res.items():
            diag.append(f'| {rid} | {name} | ' + ' | '.join(failure_modes(d)) + ' |')
    txt = '\n'.join(lines + bands + diag) + '\n'
    (OUT / 'summary.md').write_text(txt)
    pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
    print(txt)


def cmd_counts(a):
    """Corners in the queries and tuples with a corner (query pool after the cap, by the CPU twin of the kernels'
    rule; map tuples of the engine caches of the runs)."""
    from ellipse_recog.core.tuples import weighted_cap
    from ellipse_recog.methods.ours import _map_rule_pool, wide_pool
    from ellipse_recog.tuplehash.descriptors import Descriptor
    from ellipse_recog.tuplehash.index import SpatialConfig
    M, Q = items()
    lms, _, dropped = landmarks(a.set, list(Q['uid']))
    scfg = SpatialConfig(noise=0.1, hash_radius=0.8, fit_radius=0.5, verification_radius=0.8,
                         neighborhood_radius=25.0, min_span=4.0, max_span=40.0)
    rows = []
    for u in Q['uid']:
        lm = lms[u]
        tag = lm.tag if lm.tag is not None else np.zeros(len(lm), np.int8)
        x = np.asarray(lm.xyz, np.float64)
        row = dict(uid=u, n=len(lm), corners=int((tag > 0).sum()), dropped=int(dropped.get(u, 0)))
        quads = _map_rule_pool(10 ** 9)(x, None, Descriptor('frame', 3, 4), scfg, 'geometry') if len(x) >= 4 else \
            np.zeros((0, 4), int)
        tri = wide_pool(x, Descriptor('frame', 3, 3), scfg, 8) if len(x) >= 3 else np.zeros((0, 3), int)
        if len(tri):
            from ellipse_recog.tuplehash.descriptors import pairs
            span = np.linalg.norm(x[tri][:, pairs(3)[:, 0]] - x[tri][:, pairs(3)[:, 1]], axis=-1).max(1)
            tri = tri[np.argsort(-span, kind='stable')]
        for nm, pool in (('quads', quads), ('triples', tri)):
            has = (tag[pool] > 0).any(1) if len(pool) else np.zeros(0, bool)
            row[f'{nm}_all'] = len(pool)
            for w in (1.0, 2.0, 4.0):
                k = weighted_cap(has, 1024, w)
                row[f'{nm}_kept_w{w:g}'] = len(k)
                row[f'{nm}_tag_w{w:g}'] = int(has[k].sum())
        rows.append(row)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f'counts_{a.set}.csv', index=False)
    print(f'{a.set}: queries {len(d)}, with >= 1 corner {int((d.corners > 0).sum())}, corners median '
          f'{d.corners.median():.0f}, total {int(d.corners.sum())}, dropped as duplicates {int(d.dropped.sum())}')
    print(d.describe().T[['mean', '50%', 'max']].to_string())


# ---- the changed value: today's objects with the minimum range of the hand-held sensor ------------------------------
_SEQS: dict = {}


def _extract_one(job):
    """Objects (frozen values, minimum range ``MIN_RANGE_CHANGED``) of one scan or submap, levelled with the IMU as
    extractor_planes.objects_levelled; positions back in the scan frame. Near field: the share of the levelled points
    within 2.5 m (horizontal), i.e. the points that the frozen minimum range removes."""
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    from ellipse_recog.spires import SpiresSequence
    dataset, name, scan, uid, dst = job
    if (dst / f'{uid}.npz').exists():
        return uid, 'cached'
    if name not in _SEQS:
        _SEQS[name] = SpiresSequence(name)
    s = _SEQS[name]
    k = int(scan)
    try:
        if dataset == 'spires_sub':
            from ellipse_recog.spires_submap import icp_submap
            pts = icp_submap(s, k, 1.0, threads=1)
        else:
            pts = s.points(k)
        R = level_rotation(s.up_lidar(s.times[k]))
        p = (pts.astype(np.float64) @ R.T).astype(np.float32)
        n = len(p)
        f = Frame('x', p, np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros((0, 0, 3), np.uint8), np.eye(3),
                  np.eye(4))
        t0 = time.perf_counter()
        lm = Objects(**OBJECTS_FROZEN, min_range=MIN_RANGE_CHANGED).extract(f)
        dt = time.perf_counter() - t0
        r = np.linalg.norm(p[:, :2], axis=1)
        T = np.load(EXT / dataset / 'cache' / f'{uid}.npz')['T']          # truth: copied for the map builder only
        info = dict(n_points=n, near_25=float((r <= 2.5).mean()), near_10=float((r <= 1.0).mean()), t_objects=dt)
        tmp = dst / f'{uid}.tmp.npz'
        np.savez(tmp, T=T, info=json.dumps(info), objects_r10_xyz=lm.xyz.astype(np.float64) @ R,
                 objects_r10_size=np.asarray(lm.size, np.float32), objects_r10_sal=np.asarray(lm.saliency, np.float32))
        tmp.replace(dst / f'{uid}.npz')
        return uid, 'ok'
    except Exception as e:
        return uid, f'error {type(e).__name__}: {e}'


def cmd_extract(a):
    import multiprocessing as mp
    it = pd.read_csv(EXT / 'spires' / 'items.csv')
    for dataset in a.datasets:
        dst = OUT / 'r10' / dataset / 'cache'
        dst.mkdir(parents=True, exist_ok=True)
        jobs = [(dataset, r.sequence, r.scan, r.uid, dst) for r in it.itertuples()]
        t0 = time.time()
        with mp.get_context('fork').Pool(a.workers) as pool:
            for i, (uid, st) in enumerate(pool.imap_unordered(_extract_one, jobs, chunksize=2)):
                if st.startswith('error') or i % 100 == 0:
                    print(f'  {dataset} {i}/{len(jobs)} {uid} {st} ({time.time() - t0:.0f} s)', flush=True)
        print(f'{dataset}: done in {time.time() - t0:.0f} s', flush=True)


def cmd_nearfield(a):
    """Near field of the query scans (levelled points within 2.5 m and 1.0 m, horizontal) and the objects per query
    with the frozen and the changed minimum range, hall and staircase (truth only for the split)."""
    _, Q = items()
    rows = []
    for dataset, old in (('spires', 'spires'), ('spires_sub', 'spires_sub')):
        for u in Q['uid']:
            z = np.load(OUT / 'r10' / dataset / 'cache' / f'{u}.npz')
            o = np.load(EXT / old / 'cache' / f'{u}.npz')
            info = json.loads(str(z['info']))
            rows.append(dict(dataset=dataset, uid=u, part='staircase' if z['T'][2, 3] < STAIRCASE_Z else 'hall',
                             near_25=info['near_25'], near_10=info['near_10'], n_frozen=len(o['objects_xyz']),
                             n_r10=len(z['objects_r10_xyz'])))
    d = pd.DataFrame(rows)
    t = d.groupby(['dataset', 'part'])[['near_25', 'near_10', 'n_frozen', 'n_r10']].median()
    t['queries'] = d.groupby(['dataset', 'part']).size()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'nearfield.md').write_text('Median per query: share of the levelled points within 2.5 m and 1.0 m '
                                      '(horizontal); objects with the frozen (2.5 m) and the changed (1.0 m) minimum '
                                      'range.\n\n' + t.round(3).to_string() + '\n')
    print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report', 'counts', 'extract', 'nearfield'])
    ap.add_argument('--datasets', nargs='*', default=['spires', 'spires_sub'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--set', choices=list(SETS))
    ap.add_argument('--methods', nargs='*', default=[])
    ap.add_argument('--run-id')
    ap.add_argument('--runs', nargs='*')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='run: first n queries only (smoke test)')
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report, 'counts': cmd_counts, 'extract': cmd_extract,
     'nearfield': cmd_nearfield}[a.cmd](a)


if __name__ == '__main__':
    main()
