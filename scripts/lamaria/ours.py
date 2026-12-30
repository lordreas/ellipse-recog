"""Ours on LaMAria: the one engine of the repository on the stable OKVIS2-X landmarks, as a loop closure.

  ours.py run --variant NAME [--config configs/lamaria/ours.toml] [--set section.key=value ...] [unit ...]

Front-end (no matching logic; reads prep.py files, never the ground truth):
- query at selected keyframe i (time t_i): the landmarks of its causal snapshot last seen within ``window_s``,
  observed by at least ``min_kf`` keyframes, within ``max_range`` of the device, at their positions estimated at t_i,
  moved into a levelled frame at the device: origin at the IMU position, z up (OKVIS world W is gravity aligned),
  heading of the most horizontal IMU axis of the run (roll and pitch from gravity; no map information);
- map: the views of the map keyframes (selected keyframes of the map run); view k = the landmarks of the snapshot of k
  (last seen within ``window_s``), observed by at least ``map_min_kf`` keyframes (last causal record), at their last
  causal estimate in W, within ``max_range`` of the device at t_k; the map landmarks are the union of the views.
  Within a run (loop closure) only landmarks last seen at least ``gap_s`` before the block start enter: the map is
  rebuilt at the start of every block of ``block_s`` seconds for the queries of the block (block rule of lc.py; a
  query at t_i sees landmarks last seen at least 60 s and at most 60 + block_s s before t_i). Across runs and in
  the control the map is the whole other run.
Engine (core/engine.py, values in [engine]): triples with the known vertical, votes over x, y, z, yaw, groups,
pooled fits, count. Count check (core/lmrules.py rule test2, pick b) on the first ``test2.top`` groups: score s of the
pick and lead g over the best other place more than 5 m away. Decision: the map-null rule A of
scripts/lidar_benchmarks/map_null.py (frozen form of docs/map_null.md): the map's own views run as queries against the
map (list of 50, hypotheses within 30 m of the view dropped, first 5), tail model of b and l, S = -log10 P(b >= s),
G = -log10 P(l >= g); answer when S >= 3 and G >= 3 (eps 1e-3) and the map has at least 20 views. Within a run a view
runs once, against the first block map whose cutoff is at or after its time; the statistics of block b pool the views
of blocks <= b (lc.py rule).

Output: data/work/demos/lamaria/ours/<variant>/<unit>.jsonl (one line per query: scores, S, G, answer pose of the IMU
in the map frame W) and <unit>.meta.json; null views: ours/<variant>/null/<map run or unit>.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts' / 'lidar_benchmarks'))
import common as C  # noqa: E402
import prep as P  # noqa: E402
import units as U  # noqa: E402

CONFIG = REPO / 'configs' / 'lamaria' / 'ours.toml'


def load_config(path: Path, sets: list[str]) -> dict:
    d = tomllib.loads(Path(path).read_text())
    for kv in sets:
        k, v = kv.split('=', 1)
        keys = k.split('.')
        node = d
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = json.loads(v)
    return d


def engine_config(d: dict):
    from ellipse_recog.core.engine import config_from_dict
    e = dict(d['engine'])
    e['extra'] = dict(e.get('extra', {}))
    return config_from_dict(e)


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Run:
    """The prep.py files of one run."""

    def __init__(self, seq: str):
        d = P.out_dir(seq)
        self.seq = seq
        self.lm = dict(np.load(d / 'landmarks.npz'))
        self.sn = dict(np.load(d / 'snaps.npz'))
        kf = dict(np.load(d / 'keyframes.npz'))
        self.t, self.T_WS = kf['t_ns'], kf['T_WS']
        self.sel = self.sn['kf']                      # keyframe index of every selected snapshot
        self.t_sel = self.t[self.sel]
        self.s_of_kf = {int(k): s for s, k in enumerate(self.sel)}
        # heading axis: the IMU axis that is most horizontal over the run (fixed per run)
        self.axis = int(np.argmin(np.median(np.abs(self.T_WS[:, 2, :3]), axis=0)))

    def heading(self, k: int) -> float:
        R = self.T_WS[k, :3, :3]
        return math.atan2(R[1, self.axis], R[0, self.axis])

    def rows(self, s: int) -> slice:
        return slice(int(self.sn['ptr'][s]), int(self.sn['ptr'][s + 1]))

    def query(self, s: int, fe: dict):
        """Levelled query landmarks of selected snapshot s and T_W_lev (pose of the levelled frame in W)."""
        r = self.rows(s)
        k = int(self.sel[s])
        t, T = self.t[k], self.T_WS[k]
        m = (self.sn['n_kf'][r] >= fe['min_kf']) & (self.sn['last_obs_t'][r] >= t - fe['window_s'] * 1e9)
        off = self.sn['x'][r][m] - T[:3, 3]
        keep = select(off, self.sn['n_kf'][r][m], fe)
        Rz = rotz(self.heading(k))
        T_W_lev = np.eye(4)
        T_W_lev[:3, :3], T_W_lev[:3, 3] = Rz, T[:3, 3]
        return off[keep] @ Rz, T_W_lev

    def view(self, s: int, fe: dict, stable: np.ndarray) -> np.ndarray:
        """Map landmark indices of the view of selected snapshot s (``stable``: landmarks allowed in the map)."""
        r = self.rows(s)
        k = int(self.sel[s])
        t, p = self.t[k], self.T_WS[k, :3, 3]
        lm = np.unique(self.sn['lm'][r][self.sn['last_obs_t'][r] >= t - fe['window_s'] * 1e9])
        lm = lm[stable[lm]]
        return lm[select(self.lm['x'][lm] - p, self.lm['n_kf'][lm], fe)]


def select(off: np.ndarray, n_kf: np.ndarray, fe: dict) -> np.ndarray:
    """The landmark selection of the front-end (the same rule for a query and a map view), on offsets from the
    device in W (z up): range at most ``max_range`` (and at least ``min_range``); optional ``ground_below``: drop the
    landmarks more than this below the device; optional ``thin_m``: non-maximum suppression, a landmark is kept when
    no kept landmark with more observing keyframes lies within ``thin_m`` (ties: lower index); optional
    ``max_landmarks``: at most this many, the nearest ones. Returns indices."""
    d = np.linalg.norm(off, axis=1)
    keep = np.flatnonzero((d <= fe['max_range']) & (d >= fe.get('min_range', 0.0)))
    if fe.get('ground_below'):
        keep = keep[off[keep, 2] >= -float(fe['ground_below'])]
    if fe.get('thin_m') and len(keep) > 1:
        from scipy.spatial import cKDTree
        order = keep[np.lexsort((keep, -n_kf[keep]))]
        tree = cKDTree(off[order])
        taken = np.zeros(len(order), bool)
        blocked = np.zeros(len(order), bool)
        for a, nb in enumerate(tree.query_ball_point(off[order], float(fe['thin_m']))):
            if blocked[a]:
                continue
            taken[a] = True
            blocked[nb] = True
        keep = np.sort(order[taken])
    if fe.get('max_landmarks') and len(keep) > int(fe['max_landmarks']):     # the nearest ones (precise)
        keep = np.sort(keep[np.argsort(d[keep], kind='stable')[:int(fe['max_landmarks'])]])
    return keep


class MapState:
    """Engine, count-check grid and the map landmarks of one map."""

    def __init__(self, R: Run, cfg: dict, ecfg, cutoff_ns: float | None):
        from ellipse_recog.core.engine import Engine
        from ellipse_recog.core.types import LandmarkSet
        from ellipse_recog.gpu.lmrule_kernels import LmGrid
        fe = cfg['frontend']
        stable = R.lm['n_kf'] >= fe['map_min_kf']
        last_s = len(R.sel)
        if cutoff_ns is not None:
            stable &= R.lm['last_obs_t'] <= cutoff_ns
            last_s = int(np.searchsorted(R.t_sel, cutoff_ns + fe['window_s'] * 1e9, side='right'))
        t0 = time.perf_counter()
        views = [R.view(s, fe, stable) for s in range(last_s)]
        views = [v for v in views if len(v) >= 3]
        self.n_views = len(views)
        self.engine = self.grid = None
        self.n_landmarks = self.n_tuples = 0
        if views:
            ids = np.unique(np.concatenate(views))
            local = [np.searchsorted(ids, v) for v in views]
            x = R.lm['x'][ids]
            self.engine = Engine(LandmarkSet(x, views=local), ecfg)
            self.n_landmarks, self.n_tuples = len(ids), len(self.engine.map_tuples)
            if self.engine.grid is None:
                self.engine = None
            else:
                t2 = cfg['test2']
                self.grid = LmGrid(x, None, t2['radius'], t2['density_radius'])     # reach of test 2 = its count radius
        self.build_s = time.perf_counter() - t0


def lm_options(cfg: dict) -> dict:
    from ellipse_recog.core import lmrules as LR
    t2 = cfg['test2']
    return LR.parse(dict(rule='test2', pick='b', top=t2['top'], other_m=t2['other_m'],
                         density_radius=t2['density_radius'], radius=t2['radius'], theta=-1e9, margin=-1e9,
                         perturb=t2.get('perturb')))


def localize(ms: MapState, x: np.ndarray, o: dict, top: int) -> dict:
    """Engine and count check on one levelled query; the groups in decision order (count, then votes)."""
    from ellipse_recog.core import lmrules as LR
    from ellipse_recog.core.types import LandmarkSet
    out = dict(n=int(len(x)))
    if ms.engine is None or len(x) < 3:
        return out
    t0 = time.perf_counter()
    res = ms.engine.localize(LandmarkSet(x))
    g = res.groups
    out.update(tuples=int(res.stats.get('tuples', 0)), fits=int(res.stats.get('fits', 0)),
               groups=int(res.stats.get('groups', 0)))
    if not g or not len(g.get('count', [])):
        out['ms'] = 1e3 * (time.perf_counter() - t0)
        return out
    k = min(top, len(g['count']))
    R, t = g['R'][:k], g['t'][:k]
    c3 = ms.grid.assign(LR.poses(R, t, True, o['perturb']), x, np.zeros(len(x), np.int32), two_d=False,
                        count_radius=o['radius'])['c3']
    _, lead, det = LR.decide(dict(o, top=k), t, {'c3': c3}, None, 0.0)
    out.update(score=[float(v) for v in det['score']], pick=int(det['pick']), lead=float(lead),
               top_t=np.round(t, 4).tolist(), R_pick=R[det['pick']].tolist(), t_pick=t[det['pick']].tolist())
    if top <= 8:                                   # queries: every group of the list (diagnosis of the vote)
        out.update(grp_t=np.round(g['t'], 3).tolist(),
                   grp_yaw=np.round(np.arctan2(g['R'][:, 1, 0], g['R'][:, 0, 0]), 4).tolist(),
                   grp_count=[int(v) for v in g['count']], grp_votes=[float(v) for v in g['votes']])
    out['ms'] = 1e3 * (time.perf_counter() - t0)
    return out


def view_record(R: Run, s: int, r: dict, k_list: int) -> dict:
    k = int(R.sel[s])
    sc = np.full(k_list, np.nan)
    tt = np.full((k_list, 3), np.nan)
    if 'score' in r:
        n = len(r['score'])
        sc[:n] = r['score']
        tt[:n] = r['top_t']
    return dict(view=s, n=r['n'], pos=R.T_WS[k, :3, 3].copy(), score=sc, t=tt)


def null_from(views: list[dict], cfg: dict):
    """Tail models of the best count b and the lead l of the views (map_null.file_rule, tail_model)."""
    import map_null as MN
    nl = cfg['null']
    if not views:
        return None
    z = dict(view=np.array([v['view'] for v in views]), score=np.stack([v['score'] for v in views]),
             t=np.stack([v['t'] for v in views]), pos=np.stack([v['pos'] for v in views]))
    r = MN.file_rule(z, nl['drop_m'], nl['top'])
    ok = np.isfinite(r['best'])
    if ok.sum() < nl['min_views']:
        return dict(views=int(ok.sum()))
    tb, tl = MN.tail_model(r['best'][ok], nl['quantile']), MN.tail_model(r['lead'][ok], nl['quantile'])
    return dict(views=int(ok.sum()), tb=tb, tl=tl, theta=float(MN.level(tb, nl['eps'])),
                delta=float(MN.level(tl, nl['eps'])))


def null_scores(nm, s: float, g: float) -> tuple[float, float]:
    import map_null as MN
    if nm is None or 'tb' not in nm:
        return 0.0, 0.0
    S = float(-np.log10(MN.tail_p(np.array([s]), nm['tb'])[0]))
    G = float(-np.log10(MN.tail_p(np.array([g]), nm['tl'])[0]))
    return S, G


def query_record(R: Run, k: int, T_W_lev: np.ndarray, r: dict, nm, cfg: dict) -> dict:
    rec = dict(kf=int(k), t_ns=int(R.t[k]), **{a: r[a] for a in r if a not in ('R_pick', 't_pick')})
    rec['T_lev_S'] = np.round((C.inv(T_W_lev[None])[0] @ R.T_WS[k])[:3], 7).tolist()   # IMU in the levelled frame
    if 'score' in r:
        s, g = r['score'][r['pick']], r['lead']
        S, G = null_scores(nm, s, g)
        T_M_lev = np.eye(4)
        T_M_lev[:3, :3], T_M_lev[:3, 3] = r['R_pick'], r['t_pick']
        T_M_S = T_M_lev @ C.inv(T_W_lev[None])[0] @ R.T_WS[k]          # IMU pose in the map frame W
        a = cfg['null']
        acc = nm is not None and 'tb' in nm and S >= -math.log10(a['eps']) and G >= -math.log10(a['eps'])
        rec.update(s=float(s), g=float(g), S=S, G=G, accepted=bool(acc), T=np.round(T_M_S[:3], 6).tolist(),
                   null_views=nm.get('views', 0) if nm else 0, theta=nm.get('theta') if nm else None,
                   delta=nm.get('delta') if nm else None)
    return rec


def run_whole(name: str, info: dict, cfg: dict, ecfg, out: Path, cache: dict) -> dict:
    """Across and control units: the whole map run (map and its null views cached per map run)."""
    o = lm_options(cfg)
    nl = cfg['null']
    fe = cfg['frontend']
    Q = cache.setdefault(('run', info['query']), Run(info['query']))
    M = cache.setdefault(('run', info['map']), Run(info['map']))
    key = ('map', info['map'])
    if key not in cache:
        cache.clear() if len(cache) > 6 else None
        cache[('run', info['query'])], cache[('run', info['map'])] = Q, M
        ms = MapState(M, cfg, ecfg, None)
        nf = out / 'null' / f"{info['map']}__whole.npz"
        if nf.exists():
            z = np.load(nf)
            views = [dict(view=int(z['view'][i]), n=int(z['n'][i]), pos=z['pos'][i], score=z['score'][i], t=z['t'][i])
                     for i in range(len(z['view']))]
        else:
            views = []
            for s in range(len(M.sel)):
                x, _ = M.query(s, fe)
                views.append(view_record(M, s, localize(ms, x, o, nl['list']), nl['list']))
            nf.parent.mkdir(parents=True, exist_ok=True)
            np.savez(nf, view=[v['view'] for v in views], n=[v['n'] for v in views], pos=np.stack([v['pos'] for v in views]),
                     score=np.stack([v['score'] for v in views]), t=np.stack([v['t'] for v in views]))
        cache[key] = (ms, null_from(views, cfg))
    ms, nm = cache[key]
    u = U.load(name)
    recs = []
    for i, k in enumerate(u['q_kf']):
        s = Q.s_of_kf[int(k)]
        x, T_W_lev = Q.query(s, fe)
        recs.append(dict(query=i, **query_record(Q, int(k), T_W_lev, localize(ms, x, o, int(cfg['test2']['top'])), nm, cfg)))
    meta = dict(map_landmarks=ms.n_landmarks, map_tuples=ms.n_tuples, map_views=ms.n_views, map_build_s=ms.build_s,
                null_views=nm.get('views') if nm else 0, theta=nm.get('theta') if nm else None,
                delta=nm.get('delta') if nm else None)
    return dict(recs=recs, meta=meta)


def run_within(name: str, info: dict, cfg: dict, ecfg, out: Path) -> dict:
    o = lm_options(cfg)
    nl, fe, bl = cfg['null'], cfg['frontend'], cfg['blocks']
    R = Run(info['query'])
    u = U.load(name)
    q_kf = u['q_kf']
    t_q = R.t[q_kf]
    t0 = float(R.t_sel[0])
    B, GAP = bl['block_s'] * 1e9, bl['gap_s'] * 1e9
    nb = int(math.ceil((float(R.t_sel[-1]) - t0 + 1) / B))
    views, recs, blocks = [], [], []
    prev_cut = -np.inf
    for b in range(nb):
        Tb = t0 + b * B
        cut = Tb - GAP
        qi = np.flatnonzero((t_q >= Tb) & (t_q < Tb + B))
        new_v = np.flatnonzero((R.t_sel > prev_cut) & (R.t_sel <= cut))
        prev_cut = max(prev_cut, cut)
        if cut < t0:
            for i in qi:
                recs.append(dict(query=int(i), kf=int(q_kf[i]), t_ns=int(t_q[i]), n=0, block=b))
            continue
        ms = MapState(R, cfg, ecfg, cut)
        for s in new_v:
            x, _ = R.query(int(s), fe)
            views.append(view_record(R, int(s), localize(ms, x, o, nl['list']), nl['list']))
        nm = null_from(views, cfg)
        for i in qi:
            s = R.s_of_kf[int(q_kf[i])]
            x, T_W_lev = R.query(s, fe)
            rec = query_record(R, int(q_kf[i]), T_W_lev, localize(ms, x, o, int(cfg['test2']['top'])), nm, cfg)
            recs.append(dict(query=int(i), block=b, **rec))
        blocks.append(dict(block=b, cutoff_ns=cut, map_landmarks=ms.n_landmarks, map_tuples=ms.n_tuples,
                           map_views=ms.n_views, build_s=round(ms.build_s, 2), null_views=nm.get('views') if nm else 0,
                           theta=nm.get('theta') if nm else None, delta=nm.get('delta') if nm else None,
                           queries=int(len(qi))))
        print(f"{name} block {b}/{nb}: map {ms.n_landmarks} landmarks {ms.n_tuples} tuples {ms.n_views} views "
              f"({ms.build_s:.1f} s), null views {blocks[-1]['null_views']}, theta {blocks[-1]['theta']}", flush=True)
    nf = out / 'null' / f'{name}__blocks.npz'
    nf.parent.mkdir(parents=True, exist_ok=True)
    if views:
        np.savez(nf, view=[v['view'] for v in views], n=[v['n'] for v in views], pos=np.stack([v['pos'] for v in views]),
                 score=np.stack([v['score'] for v in views]), t=np.stack([v['t'] for v in views]))
    return dict(recs=recs, meta=dict(blocks=blocks))


def seq_rule(recs: list[dict], R: Run, cfg: dict) -> None:
    """The decision by agreement of consecutive answers (core/sequence_rule.py; section [sequence] of the config):
    per query the number of the K previous queries whose answer agrees within (max_t, max_deg) and within the finer
    (fine_t, fine_deg); fields agree, agree_fine, accepted_seq (agree >= m). The answer of a query is the pose T of
    the count check's pick, without any threshold. Queries in time order; only earlier answers are used."""
    from ellipse_recog.core.sequence_rule import agreement
    sq = cfg.get('sequence', {})
    K, m = int(sq.get('K', 5)), int(sq.get('m', 2))
    recs.sort(key=lambda r: r['t_ns'])
    ans = []
    for r in recs:
        if 'T' in r:
            A = np.eye(4)
            A[:3] = np.asarray(r['T'])
            ans.append(A)
        else:
            ans.append(None)
    odo = np.stack([R.T_WS[int(r['kf'])] for r in recs])
    a = agreement(ans, odo, K, float(sq.get('max_t', 0.5)), float(sq.get('max_deg', 2.0)))
    af = agreement(ans, odo, K, float(sq.get('fine_t', 0.25)), float(sq.get('fine_deg', 1.0)))
    for r, x, xf in zip(recs, a, af):
        r.update(agree=int(x), agree_fine=int(xf), accepted_seq=bool(x >= m), seq_K=K, seq_m=m)


def js(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'seqrule'])
    ap.add_argument('units', nargs='*')
    ap.add_argument('--variant', required=True)
    ap.add_argument('--config', default=str(CONFIG))
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--gpu-gb', type=float, default=10.0)
    ap.add_argument('--split', default='dev', help='units of this split when no unit is named (dev | report)')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_intermixed_args()
    if a.cmd == 'seqrule':           # the rule on a stored run (no engine): rewrites the jsonl with the fields
        out = C.LAM / 'ours' / a.variant
        cfg = load_config(Path(a.config), a.set)
        for f in sorted(out.glob('*.jsonl')) if not a.units else [out / f'{n}.jsonl' for n in a.units]:
            recs = [json.loads(x) for x in open(f)]
            info = U.unit(f.stem)
            seq_rule(recs, Run(info['query']), cfg)
            with open(f, 'w') as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, default=js) + '\n')
            print(f.stem, 'accepted by the sequence rule', sum(r['accepted_seq'] for r in recs), flush=True)
        return
    from ellipse_recog.core.engine import limit_gpu_memory
    limit_gpu_memory(a.gpu_gb)
    cfg = load_config(Path(a.config), a.set)
    ecfg = engine_config(cfg)
    out = C.LAM / 'ours' / a.variant
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(config=a.config, sets=a.set, cfg=cfg), indent=1, default=str))
    names = a.units or [n['name'] for n in U.all_units() if n['split'] == a.split
                        and (C.UNITS / f"{n['name']}.json").exists()]
    if a.split == 'report' or any(U.unit(n)['split'] == 'report' for n in names):
        lock = C.LAM / 'FROZEN'
        if not lock.exists():
            raise SystemExit('report units are locked until the design is frozen (file data/work/demos/lamaria/FROZEN)')
    # whole-map units grouped by map run, so that each map and its null views are built once
    names = sorted(names, key=lambda n: (U.unit(n)['kind'] == 'within', U.unit(n)['map'], n))
    cache = {}
    for name in names:
        f = out / f'{name}.jsonl'
        if f.exists() and not a.force:
            print(f'{f} exists', flush=True)
            continue
        info = U.load(name)['info']
        t0 = time.perf_counter()
        r = (run_within if info['kind'] == 'within' else
             lambda *x: run_whole(*x, cache))(name, info, cfg, ecfg, out)
        seq_rule(r['recs'], Run(info['query']), cfg)
        with open(f, 'w') as fh:
            for rec in r['recs']:
                fh.write(json.dumps(dict(unit=name, **rec), default=js) + '\n')
        meta = dict(r['meta'], unit=name, variant=a.variant, seconds=round(time.perf_counter() - t0, 1),
                    queries=len(r['recs']), answers=int(sum(bool(x.get('accepted')) for x in r['recs'])))
        (out / f'{name}.meta.json').write_text(json.dumps(meta, indent=1, default=js))
        print(f"{name}: {meta['queries']} queries, {meta['answers']} answers, {meta['seconds']} s", flush=True)


if __name__ == '__main__':
    main()
