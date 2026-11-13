"""Step 4 (item V3): the shared engine on the EuRoC landmark sets.

Every query window of every sequence is localised in the map of every other sequence (same room: in the map;
other room: "not in map"). Part: 'tune' if the query sequence is in room V1, else 'report' (V2, Machine Hall).
The engine runs with an accept-all line (``accept_count = accept_slope = 0``) and every best group is stored;
``decide.py`` then picks the line on the tune part (zero wrong answers) and applies it to both parts. The line
decision of the engine only accepts or rejects the best group, so this equals running with the line.

Found: position error <= 0.25 m and rotation error <= 5 deg (strict: 0.1 m, 2 deg).
Query frames: 'full' uses the body frame S at the window end; 'gravity' uses S levelled by the VIO's own roll
and pitch at the window end (never ground truth).

Usage: env -u PYTHONPATH uv run python scripts/vio/run_engine.py --cfg configs/euroc/radius.toml --variant radius
Output: data/work/demos/euroc/raw/<variant>.csv (+ debug/<variant>/*.npz for chosen queries via --debug)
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq, build_map, build_query, room_link  # noqa: E402
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory, map_key  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402


def level(R_WS: np.ndarray) -> np.ndarray:
    """Rotation that removes heading from R_WS: R_lev = Rz(-yaw) R_WS (roll and pitch of the VIO estimate)."""
    yaw = math.atan2(R_WS[1, 0], R_WS[0, 0])
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R_WS


def pose_error(R, t, T_true):
    te = float(np.linalg.norm(t - T_true[:3, 3]))
    re = E.rot_angle_deg(T_true[:3, :3].T @ R)
    return te, re


def write_debug(variant: str, q, map_seq: str, qs: LandmarkSet, res, Tq: np.ndarray, seq, cfg,
                map_set: LandmarkSet | None = None, line_from: str | None = None) -> None:
    """Debug file in the common format (rules file): query in the engine's query frame, poses query -> map."""
    out = E.WORK / 'debug' / variant / f'{q.name}__{map_seq}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    T_true = q.true_T @ Tq if q.true_T is not None else None
    if T_true is not None:
        sc = np.cbrt(np.linalg.det(T_true[:3, :3]))
        true_R, true_t, true_s = T_true[:3, :3] / sc, T_true[:3, 3], sc
    else:
        true_R, true_t, true_s = np.full((3, 3), np.nan), np.full(3, np.nan), np.nan
    cam = E.camera(seq.seq, 0)
    uv = E.project(cam, np.eye(4), q.set.x)               # landmarks in the body frame -> cam0 pixels
    v = res.votes or {}
    vt = np.asarray(v.get('t', np.zeros((0, 3))))
    if len(vt) > 20000:                                    # keep the file small: all group members + a sample
        grp = np.asarray(v.get('group'))
        keep = np.flatnonzero(grp >= 0)
        rest = np.flatnonzero(grp < 0)
        keep = np.concatenate([keep, np.random.default_rng(0).choice(rest, min(len(rest), 20000), replace=False)])
    else:
        keep = np.arange(len(vt))
    line = (0.0, 0.0)
    summ = E.WORK / 'results' / f'{line_from or variant}.summary.json'
    if summ.exists():                                      # the line chosen on the tune part (decide.py)
        ln = json.loads(summ.read_text())['line']
        line = (ln['accept_count'], ln['accept_slope'])
    need = line[0] + line[1] * len(qs)
    accepted = bool(res.R is not None and res.count >= need and res.count > 0)
    vR = np.asarray(v.get('R', np.zeros((0, 3, 3))))[keep] if len(vt) else np.zeros((0, 3, 3))
    g = res.groups or {}
    extra = dict(vote_R=vR.astype(np.float32), vote_yaw=np.arctan2(vR[:, 1, 0], vR[:, 0, 0]) if len(vR) else np.zeros(0),
                 best_group=0, group_count=np.asarray(g.get('count', np.zeros(0))), vote_cell=float(cfg.vote_cell),
                 cam_K=cam['K'], T_q_cam=np.linalg.inv(Tq) @ cam['T_SC'], vote_dof=cfg.vote_dof)
    if map_set is not None:
        extra.update(map_x=map_set.x.astype(np.float32))
        if map_set.cov is not None:
            extra.update(map_cov=map_set.cov.astype(np.float32))
    est_R = res.R if res.R is not None else np.full((3, 3), np.nan)
    est_t = res.t if res.t is not None else np.full(3, np.nan)
    text = (f'{q.name} in map {map_seq}: n={len(qs)}, count={res.count}, accepted={accepted} '
            f'(line {line[0]:.1f} + {line[1]:.2f} n), '
            f'T={q.set.meta.get("T")} s, min_obs={q.set.meta.get("min_obs")}, version={q.set.meta.get("version")}, '
            f'source={q.set.meta.get("source")}, vote_dof={cfg.vote_dof}, gate={cfg.gate}')
    np.savez(out, q_x=qs.x, q_cov=qs.cov if qs.cov is not None else np.zeros((0, 3, 3)), est_R=est_R, est_t=est_t,
             est_s=res.s, accepted=accepted, accept_line=float(need), accept_line_coef=np.array(line), true_R=true_R, true_t=true_t, true_s=true_s,
             matches=res.matches if res.matches is not None else np.zeros((0, 2), int),
             vote_t=vt[keep] if len(vt) else np.zeros((0, 3)),
             vote_w=np.asarray(v.get('weight', np.ones(len(vt))))[keep] if len(vt) else np.zeros(0),
             vote_group=np.asarray(v.get('group', -np.ones(len(vt))))[keep] if len(vt) else np.zeros(0, int),
             count=res.count, n=len(qs), text=text, image=E.image_path(seq.seq, q.t_end, 0), landmark_uv=uv,
             T_query_to_body=Tq, map=map_seq, t_end=q.t_end, **extra)


def load_cfg(path: str) -> tuple[dict, dict]:
    d = tomllib.loads(Path(path).read_text())
    eng = d.get('engine', {})
    eng.setdefault('extra', {})
    return eng, d.get('sets', {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--source', default='auto')
    ap.add_argument('--version', default=None, help='final | causal (default from the config)')
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--maps', nargs='*', help='map sequences (default: all)')
    ap.add_argument('--queries', nargs='*', help='query sequences (default: all)')
    ap.add_argument('--max-queries', type=int, default=0, help='per sequence, evenly spaced; 0 = all')
    ap.add_argument('--gpu-gb', type=float, default=3.5)
    ap.add_argument('--set', nargs='*', default=[], help='engine overrides key=value (json values)')
    ap.add_argument('--sets', nargs='*', default=[], help='[sets] overrides key=value (json values)')
    ap.add_argument('--scale', type=float, nargs=2, default=None, help='V4: query scale factor range (uniform)')
    ap.add_argument('--debug', default=None, help='json {map: [query names]} for debug files')
    ap.add_argument('--line-from', default=None, help='debug: take the acceptance line from results/<name>.summary.json')
    ap.add_argument('--debug-name', default=None, help='debug: folder name under debug/ (default: the variant)')
    args = ap.parse_args()
    limit_gpu_memory(args.gpu_gb)
    eng_d, sets_d = load_cfg(args.cfg)
    for kv in args.set:
        k, v = kv.split('=', 1)
        v = json.loads(v)
        if k.startswith('extra.'):
            eng_d['extra'][k[6:]] = v
        else:
            eng_d[k] = v
    for kv in args.sets:
        k, v = kv.split('=', 1)
        sets_d[k] = json.loads(v)
    engine_decision = eng_d.get('decision', 'line') != 'line'
    if not engine_decision:          # line: accept-all run, the line is chosen on tune by decide.py
        eng_d['accept_count'], eng_d['accept_slope'] = 0.0, 0.0
    cfg = config_from_dict(eng_d)
    T = float(sets_d.get('T', 3.0))
    min_obs = int(sets_d.get('min_obs', 3))
    version = args.version or sets_d.get('version', 'final')
    stride = float(sets_d.get('stride', 2.0))
    max_sd = float(sets_d.get('max_sd', 0.3))
    map_min_obs = int(sets_d.get('map_min_obs', 3))
    min_track = int(sets_d.get('min_track', 0))
    max_range = float(sets_d.get('max_range', 0.0))
    map_T = float(sets_d.get('map_T', T))
    view_min_obs = int(sets_d.get('view_min_obs', 2))
    use_cov = bool(sets_d.get('use_cov', True))
    center = bool(sets_d.get('center', True))
    cov_scale = float(sets_d.get('cov_scale', 1.0))
    cov_floor = float(sets_d.get('cov_floor', 0.0))
    cov_mode = sets_d.get('cov_mode', 'export')          # 'export' (OKVIS covariance + floor) | 'isotropic'
    cov_sigma = float(sets_d.get('cov_sigma', 0.02))
    cov_a, cov_b, cov_k = (float(sets_d.get(k, v)) for k, v in (('cov_a', 0.005), ('cov_b', 0.01), ('cov_k', 0.56)))
    thin_radius = float(sets_d.get('thin', 0.0))
    dbg = None
    if args.debug:
        dbg = json.loads(Path(args.debug).read_text())
        dbg = {k: set(v) for k, v in dbg.items()}
    from diag import available
    seqs = args.seqs or available(args.source)
    S = {s: Seq(s, args.source) for s in seqs}
    maps = args.maps or seqs
    queries = args.queries or seqs
    rng = np.random.default_rng(0)
    # engines (map tuples cached per map and map key)
    engines = {}
    key = json.dumps(map_key(cfg), sort_keys=True)
    import hashlib
    h = hashlib.sha1((key + json.dumps(sorted((k, str(v)) for k, v in sets_d.items() if k not in ('stride', 'version'))) +
                      S[maps[0]].source).encode()).hexdigest()[:10]
    for a in maps:
        m = build_map(S[a], sets_d)
        if not use_cov:
            m.cov = None
        elif cov_mode == 'isotropic':
            m.cov = np.broadcast_to(cov_sigma ** 2 * np.eye(3), m.cov.shape).copy()
        elif cov_mode == 'range':               # isotropic sigma = k (a + b * median range of the observations)
            rr = np.nan_to_num(S[a].median_range(m.meta['rows']), nan=3.0)
            sg = cov_k * (cov_a + cov_b * rr)
            m.cov = sg[:, None, None] ** 2 * np.eye(3)
        else:
            m.cov = m.cov * cov_scale ** 2 + cov_floor ** 2 * np.eye(3)
        path = E.WORK / 'engines' / f'{S[a].source}_{a}_{h}.npz'
        t0 = time.perf_counter()
        if path.exists():
            eng = Engine.load(path, cfg)
            eng.map.meta.update(m.meta)
        else:
            eng = Engine(m, cfg)
            eng.save(path)
        engines[a] = eng
        print(f'map {a}: {len(m)} landmarks, {len(m.views)} views, {len(eng.map_tuples)} tuples, '
              f'{time.perf_counter() - t0:.1f} s', flush=True)
    rows = []
    for b in queries:
        # one query list for every row and window length (window ends of the T = list_T rule; causal: snapshot at t_end)
        ends = S[b].window_ends(float(sets_d.get('list_T', 3.0)), stride, 'final')
        if args.max_queries and len(ends) > args.max_queries:
            ends = ends[np.linspace(0, len(ends) - 1, args.max_queries).astype(int)]
        part = 'tune' if E.room(b) == 'V1' else 'report'
        for t_end in ends:
            if not S[b].has_truth(t_end):
                continue                         # no ground truth at the window end: not a query (every method)
            for a in maps:
                if a == b:
                    continue
                if dbg is not None and f'{b}@{int(t_end)}' not in dbg.get(a, set()):
                    continue                     # --debug: only the listed (query, map) pairs
                q = build_query(S[b], t_end, sets_d, S[a], version)
                if q is None or len(q.set) < int(cfg.extra.get('min_landmarks', 8)):
                    # too few landmarks: a query without an answer, kept in the list
                    rows.append(dict(query=f'{b}@{int(t_end)}', map=a, qseq=b, t_end=int(t_end), part=part,
                                     in_map=room_link(S[a], S[b]) is not None, n=0 if q is None else len(q.set),
                                     count=0, score=np.nan, votes=np.nan, has_pose=False, time_ms=0.0, s_true=1.0,
                                     est_s=1.0, tuples=0, candidates=0, te=np.nan, re=np.nan))
                    continue
                in_map = q.true_T is not None
                if cov_mode == 'isotropic':
                    cov = np.broadcast_to(cov_sigma ** 2 * np.eye(3), q.set.cov.shape).copy()
                elif cov_mode == 'range':           # ranges from the observations inside the window (causal)
                    rr = S[b].median_range(q.lm_rows, q.t_end - T * 1e9, q.t_end)
                    rr = np.where(np.isfinite(rr), rr, np.linalg.norm(q.set.x, axis=1))
                    sg = cov_k * (cov_a + cov_b * rr)
                    cov = sg[:, None, None] ** 2 * np.eye(3)
                else:
                    cov = q.set.cov * cov_scale ** 2 + cov_floor ** 2 * np.eye(3)
                x, Tq = q.set.x, np.eye(4)
                if cfg.vote_dof == 'gravity':
                    L = level(q.T_WS[:3, :3])
                    x, cov = x @ L.T, L @ cov @ L.T
                    Tq[:3, :3] = L.T                     # levelled frame -> body frame
                if center:
                    c = x.mean(0)
                    x = x - c
                    Tc = np.eye(4)
                    Tc[:3, 3] = c
                    Tq = Tq @ Tc                         # centred frame -> (levelled) frame -> body frame
                s_true = 1.0
                if args.scale:
                    s_true = float(rng.uniform(*args.scale))
                    x, cov = x * s_true, cov * s_true ** 2
                    Ts = np.eye(4)
                    Ts[:3, :3] /= s_true
                    Tq = Tq @ Ts                         # scaled frame -> unscaled
                qs = LandmarkSet(x=x, cov=cov if use_cov else None,
                                 scale_sigma=float(sets_d.get("scale_sigma", 0.0)) if args.scale else 0.0,
                                 feat=q.set.feat)
                t0 = time.perf_counter()
                res = engines[a].localize(qs)
                ms = (time.perf_counter() - t0) * 1e3
                r = dict(query=q.name, map=a, qseq=b, t_end=q.t_end, part=part, in_map=in_map, n=len(qs),
                         count=res.count, score=res.score, votes=float(res.groups['votes'][0]) if res.R is not None and 'votes' in res.groups and len(res.groups['votes']) else np.nan,
                         has_pose=res.R is not None, time_ms=ms, s_true=s_true, est_s=res.s,
                         tuples=res.stats.get('tuples', np.nan), candidates=res.stats.get('fits', np.nan),
                         count_other=res.stats.get('count_other', np.nan), accepted=bool(res.accepted))
                if res.R is not None:
                    # estimate maps the query frame (centred, levelled, scaled); back to the body frame:
                    T_est = np.eye(4)
                    T_est[:3, :3], T_est[:3, 3] = res.s * res.R, res.t
                    T_body = T_est @ E.inv(Tq) if not args.scale else T_est @ np.linalg.inv(Tq)
                    Rb = T_body[:3, :3] / np.cbrt(np.linalg.det(T_body[:3, :3]))
                    r.update(est_body=json.dumps(np.round(np.c_[Rb, T_body[:3, 3]], 6).tolist()))
                    if in_map:
                        te, re = pose_error(Rb, T_body[:3, 3], q.true_T)
                        r.update(te=te, re=re)
                    else:
                        r.update(te=np.nan, re=np.nan)
                else:
                    r.update(te=np.nan, re=np.nan)
                if dbg is not None and q.name in dbg.get(a, set()):
                    write_debug(args.debug_name or args.variant, q, a, qs, res, Tq, S[b], cfg, engines[a].map,
                                args.line_from)
                if len(res.groups.get('count', [])) > 1:
                    r['count2'] = int(res.groups['count'][1])
                rows.append(r)
        print(b, 'done', len(rows), flush=True)
    df = pd.DataFrame(rows)
    df['T'], df['min_obs'], df['version'], df['source'] = T, min_obs, version, S[seqs[0]].source
    if dbg is not None and sets_d.get('frontend', 'okvis') == 'objects':
        print('debug files written to', E.WORK / 'debug' / (args.debug_name or args.variant),
              '(object front-end: the map files of the landmark viewer are left unchanged)')
        return
    if dbg is not None:
        for a in maps:                                     # map files of the common format
            mm = engines[a].map
            np.savez(E.WORK / f'map_{a}.npz', x=mm.x, cov=mm.cov if mm.cov is not None else np.zeros((0, 3, 3)),
                     kind=np.full(len(mm.x), -1))
        info_path = E.WORK / 'demo.json'                    # keep the fields others wrote (headline, prefixes)
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        info.update(modality='visual-inertial landmarks (OKVIS2-X, 3 s window)', dataset='EuRoC MAV',
                    short_title='Visual-inertial landmarks · EuRoC', frames='query frame: body frame at the window end, '
                    'centred on the landmark centroid (and levelled in the gravity row); map frame: OKVIS world of the '
                    'map sequence')
        info_path.write_text(json.dumps(info, indent=1, ensure_ascii=False))
        print('debug files written to', E.WORK / 'debug' / args.variant)
        return
    out = E.WORK / 'raw' / f'{args.variant}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    (out.with_suffix('.json')).write_text(json.dumps(dict(cfg=eng_d, sets=sets_d, version=version, args=vars(args),
                                                          engine_decision=engine_decision),
                                                     indent=1, default=str))
    print('wrote', out)


if __name__ == '__main__':
    main()
