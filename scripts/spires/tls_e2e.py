"""Round 3 of the TLS bench: end-to-end place recognition of hand-held queries in the TLS map of their site
(docs/spires_tls_bench.md, section 12). The engine and the method configurations are those of docs/spires_e2e.md
(configs/spires/e2e.toml: upright-free quads ``v3_quat_nb_q`` and triples ``ours_gpu_tri_comb``), unchanged.

Front-ends (landmarks from the bench caches, computed from the points and the IMU only): ``objects`` (clustering,
baseline), ``ell`` (ellipsoids, line and compact classes), ``ss_tsdf@D030`` (selective scale space, round 2).
Map forms (``--form``):

  A    the detector on the whole TLS cloud (tiles of round 1); one view holds the whole site (no viewpoints)
  B    the detector on virtual scans (5 m grid, round 2): one view per virtual scan (virtual 1 s submaps for submap
       queries), merged by the map builder (0.6 m, seen in at least 2 views)
  M    reference: the mobile map of round 1 (keyframes of another development sequence, true poses; map builder)
  Ac, Bc  control: the map of form A / B of ANOTHER development site (every answer is false)

The query landmarks go to the method levelled with the IMU gravity of the query (x_level = R x_scan); the answer is
turned back (T_scan = T [R 0; 0 1]). Ground truth: read by the map builder (form M) and the evaluation only.
Found = within 2 m and 5 deg; wrong place = beyond 15 m; near = between. No ICP.

  maps     [--dets ...]                                   map work folders (WORK_ROOT/maps/spires_tls/)
  run      --split tune|val --det D --cloud scan|sub --forms A B M Ac Bc [--methods ...]
  report   --split tune|val                               tables (WORK_ROOT/demos/spires_tls/e2e/)
  mapcost  --det D --site S                               build time of the TLS maps of forms A and B, one process
  doctables                                              tables of the report, both splits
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402

MAPS = work_root() / 'maps' / 'spires_tls'
E2E = B.OUT / 'e2e'
CONFIG = REPO / 'configs' / 'spires' / 'e2e.toml'
METHODS = ('v3_quat_nb_q', 'ours_gpu_tri_comb')
DETS = ('objects', 'ell', 'ss_tsdf@D030')
OTHER = {B.CC: B.KC, B.KC: B.OQ, B.OQ: B.CC}          # control: the map of another development site
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
MERGE_RADIUS, MIN_OBS = 0.6, 2


def map_name(det: str, form: str, site: str = '', cloud: str = '', seq: str = '') -> str:
    if form == 'A':
        return f'{site}-{det}-tiles'
    if form == 'B':
        return f'{site}-{det}-v5{cloud}'
    if form == 'V':
        return f'{site}-{det}-tilesvis'
    return f'{seq}-{det}-{cloud}'


def _save_map(name: str, lm, info: dict) -> None:
    wd = MAPS / name
    if (wd / 'landmarks.npz').exists():
        return
    wd.mkdir(parents=True, exist_ok=True)
    lm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(info, landmarks=len(lm), views=int(lm.obs_kf.max()) + 1), indent=1))


# Round 5: a front-end of two landmark types in one map and one query (Landmarks.tag, merged per type as the map
# builder does for objects and corners, docs/spires_e2e.md; the matching treats both types alike: tag weight 1)
COMBOS = {'comb:curv+ss': (('ss_tsdf@D030', 0), ('edges:curv', 1))}


def _parts(det: str):
    return COMBOS.get(det, ((det, None),))


def _merged(obs: list, n_views: int):
    """Merge of the observations of every part (xyz, saliency, size, view) per part; the parts concatenated with
    their tag (None for a single part)."""
    from ellipse_recog.landmarks.map import merge
    cols = {k: [] for k in ('xyz', 's', 'size', 'nobs', 'kf', 'owner', 'tag')}
    off = 0
    for (x, sal, size, view), tag in obs:
        xyz, s_, sz, nobs, _, owner = merge(x, sal.astype(np.float64), size.astype(np.float64), {}, view,
                                            MERGE_RADIUS, MIN_OBS)
        cols['xyz'].append(xyz)
        cols['s'].append(s_)
        cols['size'].append(sz)
        cols['nobs'].append(nobs)
        cols['kf'].append(view)
        cols['owner'].append(np.where(owner >= 0, owner + off, -1))
        cols['tag'].append(np.full(len(xyz), 0 if tag is None else tag, np.int8))
        off += len(xyz)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if obs[0][1] is None:
        out['tag'] = None
    return out


def _landmark_map(m: dict, poses, det):
    from ellipse_recog.landmarks.map import LandmarkMap
    return LandmarkMap(m['xyz'], m['s'], m['size'], m['nobs'], {}, poses, det, m['kf'].astype(np.int32),
                       m['owner'].astype(np.int32), m['tag'])


def build_maps(dets) -> None:
    from ellipse_recog.landmarks.map import LandmarkMap
    d = B.items()
    T = B.truth()
    for det in dets:
        for site in (B.CC, B.KC, B.OQ):
            # form A: the tile landmarks as they are; one view with the whole site (front-ends with a tile map)
            z = B.tls_map(det, site, 'tiles', full=True) if det not in COMBOS else None
            if z is not None:
                n = len(z['xyz'])
                _save_map(map_name(det, 'A', site), LandmarkMap(
                    z['xyz'].astype(np.float64), np.abs(z['score']).astype(np.float64), z['size'].astype(np.float64),
                    np.ones(n, np.int64), {}, np.eye(4)[None], det, np.zeros(n, np.int32),
                    np.arange(n, dtype=np.int32)), dict(form='A', site=site, det=det))
            # form B: virtual scans (5 m grid), one view per virtual scan, merged by the map builder
            eyes = np.load(B.OUT / 'vscan' / f'{site}_grid5.npy')
            poses = np.tile(np.eye(4), (len(eyes), 1, 1))
            poses[:, :3, 3] = eyes
            for cloud in ('scan', 'sub'):
                obs = []
                for part, tag in _parts(det):
                    z = B.tls_map(part, site, f'v5{cloud}', full=True)
                    obs.append(((z['xyz'], np.abs(z['score']), z['size'], z['view']), tag))
                _save_map(map_name(det, 'B', site, cloud), _landmark_map(_merged(obs, len(eyes)), poses, det),
                          dict(form='B', site=site, det=det, cloud=cloud))
        # form M: the mobile maps of round 1 (keyframes with their true poses)
        for mseq in sorted(set(B.MOBILE_MAP.values())):
            kfs = d[(d['sequence'] == mseq) & (d['role'] == 'map')]['uid'].tolist()
            poses = np.stack([T[u] for u in kfs])
            for cloud in ('scan', 'sub'):
                obs = []
                for part, tag in _parts(det):
                    xs, sal, size, kf = [], [], [], []
                    for k, u in enumerate(kfs):
                        zz = B.load_lm(part, cloud, u)
                        if zz is None or not len(zz['xyz']):
                            continue
                        xs.append(zz['xyz'] @ T[u][:3, :3].T + T[u][:3, 3])
                        sal.append(np.abs(zz['score']))
                        size.append(zz['size'])
                        kf.append(np.full(len(zz['xyz']), k))
                    obs.append(((np.concatenate(xs), np.concatenate(sal), np.concatenate(size), np.concatenate(kf)),
                                tag))
                _save_map(map_name(det, 'M', cloud=cloud, seq=mseq), _landmark_map(_merged(obs, len(kfs)), poses, det),
                          dict(form='M', seq=mseq, det=det, cloud=cloud))
        print(f'maps of {det} built', flush=True)


# ---- run --------------------------------------------------------------------------------------------------------
def queries(split: str) -> pd.DataFrame:
    d = B.items()
    q = d[(d['role'] == 'query') & (d['split'] == split)].copy()
    lab = pd.read_csv(B.OUT / 'labels.csv').set_index('uid')
    q['env'] = lab.loc[q['uid'], 'env'].to_numpy()
    return q.reset_index(drop=True)


def query_input(det: str, cloud: str, uid: str):
    """Landmarks levelled with the IMU of the query and the levelling rotation (no ground truth); a combined
    front-end gives its parts with their tag."""
    from ellipse_recog.landmarks.base import Landmarks
    R = B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])
    xs, ss, zs, tags = [], [], [], []
    for part, tag in _parts(det):
        z = B.load_lm(part, cloud, uid)
        xs.append(np.asarray(z['xyz'], np.float64) @ R.T)
        ss.append(np.abs(z['score']))
        zs.append(z['size'])
        tags.append(np.full(len(z['xyz']), 0 if tag is None else tag, np.int8))
    tag = np.concatenate(tags) if det in COMBOS else None
    return Landmarks(np.concatenate(xs).astype(np.float32), np.concatenate(ss).astype(np.float32),
                     np.concatenate(zs).astype(np.float32), {}, det, 0.0, tag), R


def groups_for(form: str, Q: pd.DataFrame, det: str, cloud: str):
    """(map name, queries) pairs of a form."""
    out = []
    if form in ('A', 'B', 'V', 'Ac', 'Bc', 'Vc'):
        for site, g in Q.groupby('site'):
            ms = OTHER[site] if form.endswith('c') else site
            out.append((map_name(det, form[0], ms, cloud), g))
    else:
        for seq, g in Q.groupby('sequence'):
            if seq in B.MOBILE_MAP:
                out.append((map_name(det, 'M', cloud=cloud, seq=B.MOBILE_MAP[seq]), g))
    return out


def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        out[k] = _deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def cmd_run(a):
    import torch
    from ellipse_recog.api import Estimate, make_method
    from ellipse_recog.geometry import pose_errors
    from spires_e2e import _frame, _groups_vs_truth, _map_tuples, _stats
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    Q = queries(a.split)
    folder = E2E / a.split
    if a.limit:                                      # smoke test: a few queries per site, separate folder
        Q = Q.groupby('site').head(a.limit).reset_index(drop=True)
        folder = E2E / 'smoke'
    T = B.truth()
    qin = {u: query_input(a.det, a.cloud, u) for u in Q['uid']}
    folder.mkdir(parents=True, exist_ok=True)
    for form in a.forms:
        for name in a.methods:
            path = folder / f'{a.det}_{a.cloud}_{form}_{name}{a.tag}.jsonl'
            if path.exists() and not a.force:
                print(f'{path.name}: exists', flush=True)
                continue
            rows, maps = [], {}
            for mname, g in groups_for(form, Q, a.det, a.cloud):
                p = _deep_merge(cfg[name], json.loads(a.patch)) if a.patch else dict(cfg[name])
                m = make_method(p.pop('method'), p)
                m.name = name
                t0 = time.perf_counter()
                m.load_map(MAPS / mname)
                maps[mname] = dict(load_s=time.perf_counter() - t0, map_landmarks=int(len(m.lmap.xyz)),
                                   map_tuples=_map_tuples(m))
                provider = {}
                m.extract = lambda frame: provider[frame.uid]           # the query landmarks
                for r in g.itertuples():
                    lm, R = qin[r.uid]
                    provider[r.uid] = lm
                    status, err = 'ok', ''
                    t1 = time.perf_counter()
                    try:
                        est = m.localize(_frame(r.uid), None)
                    except Exception as e:                              # recorded per query
                        est, status, err = Estimate.none(), 'error', f'{type(e).__name__}: {e}'[-300:]
                    wall = time.perf_counter() - t1
                    Te = None
                    if est.T_map_lidar is not None:
                        L = np.eye(4)
                        L[:3, :3] = R
                        Te = np.asarray(est.T_map_lidar) @ L
                    elif status == 'ok':
                        status = 'none'
                    Tg = T[r.uid]
                    te, re = pose_errors(Te, Tg)
                    st = _stats(est.debug.get('text', ''))
                    rows.append(dict(
                        method=name, form=form, map=mname, uid=r.uid, sequence=r.sequence, site=r.site, env=r.env,
                        status=status, error=err, est=None if Te is None else [float(v) for v in Te.ravel()],
                        te=te if np.isfinite(te) else None, re=re if np.isfinite(re) else None, n=len(lm),
                        **{k: st[k] for k in ('tuples', 'candidates', 'groups', 'count') if k in st},
                        log10_nfa=float(est.debug['log10_nfa']) if 'log10_nfa' in est.debug else None,
                        count_far=int(est.debug['count_far']) if 'count_far' in est.debug else None,
                        **(_groups_vs_truth(est.debug, Tg, R) if not form.endswith('c') else {}),
                        wall_s=wall, **{f't_{k}': float(v) for k, v in est.timing.items()}))
                del m
                gc.collect()
                torch.cuda.empty_cache()
            with open(path, 'w') as f:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
            path.with_suffix('.maps.json').write_text(json.dumps(maps, indent=1))
            dd = pd.DataFrame(rows)
            c = classify(dd)
            print(f'{a.split} {a.det} {a.cloud} {form} {name}: found {(c == "found").sum()} near {(c == "near").sum()} '
                  f'wrong {(c == "wrong").sum()} of {len(dd)}; engine {1000 * dd["t_backend_s"].median():.2f} ms',
                  flush=True)


# ---- report -----------------------------------------------------------------------------------------------------
def classify(d: pd.DataFrame) -> pd.Series:
    ans = d['est'].notna()
    te, re = d['te'].astype(float), d['re'].astype(float)
    if (d['form'].astype(str).str.endswith('c')).all():
        return pd.Series(np.where(ans, 'wrong', 'none'), index=d.index)        # control: every answer is false
    found = ans & (te <= FOUND_M) & (re <= FOUND_DEG)
    wrong = ans & (te > WRONG_M)
    return pd.Series(np.select([found, ans & ~found & ~wrong, wrong], ['found', 'near', 'wrong'], 'none'),
                     index=d.index)


def misses(d: pd.DataFrame) -> tuple[int, int, int]:
    """ORACLE diagnosis of the unanswered queries: a group within 2 m of the truth on top (refused by the
    decision), a group within 2 m lower in the list, no group within 2 m (not in the list)."""
    none = classify(d) == 'none'
    top = d['top_dist'].astype(float) <= 2.0
    has = d['true_group_count'].notna()
    return int((none & top).sum()), int((none & ~top & has).sum()), int((none & ~has).sum())


def load(split, det, cloud, form, method):
    p = E2E / split / f'{det}_{cloud}_{form}_{method}.jsonl'
    if not p.exists():
        return None
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def cell(d) -> str:
    if d is None or not len(d):
        return '-'
    c = classify(d)
    return f"{(c == 'found').sum()} / {(c == 'near').sum()} / {(c == 'wrong').sum()}"


def cmd_report(a):
    out = [f'# Round 3, split {a.split}: end-to-end (found / near / wrong place; queries in brackets)', '']
    for form, title in (('A', 'form A: whole TLS cloud (tiles)'), ('B', 'form B: virtual scans, 5 m grid')):
        out += [f'## {title}', '', '| front-end | cloud | method | all | indoor | outdoor | with a mobile map: this '
                'map | with a mobile map: mobile map | control (other site): answered | misses: top refused / lower '
                '/ not in list | engine ms (median) | wall ms (median) |', '|' + '---|' * 12]
        for det in DETS:
            for cloud in ('scan', 'sub'):
                for mth in METHODS:
                    d = load(a.split, det, cloud, form, mth)
                    if d is None:
                        continue
                    m = load(a.split, det, cloud, 'M', mth)
                    ctl = load(a.split, det, cloud, form + 'c', mth)
                    withm = d[d['sequence'].isin(B.MOBILE_MAP)]
                    ms = f"{1000 * d['t_backend_s'].median():.2f}" if 't_backend_s' in d else '-'
                    out.append(
                        f"| {det} | {cloud} | {mth} | {cell(d)} ({len(d)}) | {cell(d[d['env'] == 'indoor'])} | "
                        f"{cell(d[d['env'] == 'outdoor'])} | {cell(withm)} ({len(withm)}) | {cell(m)} | "
                        f"{0 if ctl is None else int(ctl['est'].notna().sum())} of {0 if ctl is None else len(ctl)} | "
                        f"{' / '.join(map(str, misses(d)))} | {ms} | {1000 * d['wall_s'].median():.1f} |")
        out.append('')
    out += ['## Mobile map (reference), indoor / outdoor', '', '| front-end | cloud | method | indoor | outdoor | '
            'misses: top refused / lower / not in list |', '|---|---|---|---|---|---|']
    for det in DETS:
        for cloud in ('scan', 'sub'):
            for mth in METHODS:
                m = load(a.split, det, cloud, 'M', mth)
                if m is not None:
                    out.append(f"| {det} | {cloud} | {mth} | {cell(m[m['env'] == 'indoor'])} | "
                               f"{cell(m[m['env'] == 'outdoor'])} | {' / '.join(map(str, misses(m)))} |")
    out += ['', '## Error of the found answers (median m, deg)', '']
    for det in DETS:
        for cloud in ('scan', 'sub'):
            for form in ('A', 'B', 'M'):
                for mth in METHODS:
                    d = load(a.split, det, cloud, form, mth)
                    if d is not None:
                        f = classify(d) == 'found'
                        if f.any():
                            out.append(f"- {det} {cloud} {form} {mth}: {d.loc[f, 'te'].median():.2f} m, "
                                       f"{d.loc[f, 're'].median():.2f} deg ({int(f.sum())})")
    out += ['', '## TLS map cost per site (Christ Church / Keble College / Observatory Quarter)', '',
            '| front-end | form | landmarks | views | landmarks.npz (kB) | engine files, quads + triples (MB) | '
            'build time (s) |', '|---|---|---|---|---|---|---|']
    cost = pd.read_csv(E2E / 'mapcost.csv') if (E2E / 'mapcost.csv').exists() else None
    eng = work_root() / 'demos' / 'boreas' / 'engine'
    for det in DETS:
        for form, tag in (('A', 'tiles'), ('B', 'v5scan'), ('B', 'v5sub')):
            lms, views, kb, mb, bt = [], [], [], [], []
            for site in (B.CC, B.KC, B.OQ):
                name = f'{site}-{det}-{tag}'
                info = json.loads((MAPS / name / '.built').read_text())
                lms.append(f"{info['landmarks']:,}")
                views.append(str(info['views']))
                kb.append(f"{(MAPS / name / 'landmarks.npz').stat().st_size / 1e3:.0f}")
                mb.append(f"{sum(f.stat().st_size for f in eng.glob(f'spires_tls-{name}-*')) / 1e6:.1f}")
                if cost is not None:
                    c = cost[(cost['det'] == det) & (cost['site'] == site) &
                             (cost['form'] == ('A' if form == 'A' else f'B{tag[2:]}'))]
                    bt.append(f"{c['seconds'].iloc[0]:.0f}" if len(c) else '-')
            out.append(f"| {det} | {tag} | {' / '.join(lms)} | {' / '.join(views)} | {' / '.join(kb)} | "
                       f"{' / '.join(mb)} | {' / '.join(bt) if bt else '-'} |")
    txt = '\n'.join(out)
    (E2E / f'report_{a.split}.md').write_text(txt)
    print(txt)


def _decision_frame(split, det, cloud, form, mth):
    """Per query of a run and of its control: the inputs of the decision (count, count far, log10 NFA, query
    landmarks) and the class of the first hypothesis (evaluation side: horizontal distance of the top group to the
    truth; the control has no true place)."""
    d = load(split, det, cloud, form, mth)
    c = load(split, det, cloud, form + 'c', mth)
    d = d.assign(kind=np.where(d['top_dist'].astype(float) <= 2.0, 'true',
                               np.where(d['top_dist'].astype(float) > WRONG_M, 'false', 'other')))
    d.loc[d['top_dist'].isna(), 'kind'] = 'no group'
    c = c.assign(kind=np.where(c['count'].notna(), 'control', 'no group'))
    out = pd.concat([d, c], ignore_index=True)
    out['accepted'] = out['est'].notna()
    out['ratio'] = out['count'].astype(float) / np.maximum(out['count_far'].astype(float), 1)
    return out


def offline_accept(f: pd.DataFrame, rule: str, a: float, b: float = 0.0) -> pd.Series:
    """The existing decisions of the engine applied to the stored inputs (core/decision.decide_nfa; ours_vote 'line'):
    'nfa': count >= a * max(count far, 1) and log10 NFA < log10(b) (a = nfa_ratio, b = nfa_eps);
    'line': count >= a + b * n (accept_count, accept_slope)."""
    k = f['count'].astype(float)
    if rule == 'nfa':
        return (k > 0) & (k >= a * np.maximum(f['count_far'].astype(float), 1)) & \
            (f['log10_nfa'].astype(float) < np.log10(b))
    return (k > 0) & (k >= a + b * f['n'].astype(float))


SWEEP_NFA = [(3.0, 0.01), (2.5, 0.01), (2.0, 0.01), (1.5, 0.01), (3.0, 0.1), (3.0, 1.0), (2.0, 0.1), (2.0, 1.0),
             (1.5, 1.0), (1.2, 1.0)]
SWEEP_LINE = [(24.0, 0.13), (20.0, 0.13), (16.0, 0.13), (12.0, 0.13), (8.0, 0.13)]


def cmd_decision(a):
    """Item 1 of round 4: decision quantities of true and false first hypotheses; existing decision settings
    applied offline (exact for the decision, the class of the answer from the top group's horizontal distance)."""
    out = []
    rows = [('ss_tsdf@D030', 'sub', 'B', 'ours_gpu_tri_comb'), ('ss_tsdf@D030', 'sub', 'B', 'v3_quat_nb_q'),
            ('objects', 'sub', 'B', 'ours_gpu_tri_comb'), ('ell', 'sub', 'B', 'ours_gpu_tri_comb')]
    for det, cloud, form, mth in rows:
        f = _decision_frame(a.split, det, cloud, form, mth)
        out += [f'## {det} {cloud} form {form} {mth} (split {a.split})', '',
                '| first hypothesis | queries | accepted | ratio count / count far: p10 / p50 / p90 | log10 NFA: p10 / '
                'p50 / p90 | refused by: ratio only / bound only / both |', '|---|---|---|---|---|---|']
        for kind in ('true', 'other', 'false', 'control', 'no group'):
            g = f[f['kind'] == kind]
            if not len(g):
                continue
            q = lambda s: ' / '.join(f'{v:.2f}' for v in s.astype(float).quantile([0.1, 0.5, 0.9]))  # noqa: E731
            rf = g[~g['accepted']]
            r_bad = rf['ratio'] < 3.0
            b_bad = rf['log10_nfa'].astype(float) >= -2.0
            out.append(f"| {kind} | {len(g)} | {int(g['accepted'].sum())} | "
                       f"{q(g['ratio']) if g['count'].notna().any() else '-'} | "
                       f"{q(g['log10_nfa']) if g['log10_nfa'].notna().any() else '-'} | "
                       f"{int((r_bad & ~b_bad).sum())} / {int((~r_bad & b_bad).sum())} / {int((r_bad & b_bad).sum())} |")
        out += ['', '| existing setting (offline) | accepted, first hypothesis within 2 m / 2-15 m / beyond 15 m | '
                'control answers |', '|---|---|---|']
        for rule, sweep in (('nfa', SWEEP_NFA), ('line', SWEEP_LINE)):
            for x, y in sweep:
                acc = offline_accept(f, rule, x, y)
                own = f['kind'].isin(['true', 'other', 'false'])
                label = f'nfa_ratio {x:g}, nfa_eps {y:g}' if rule == 'nfa' else f'line: accept_count {x:g}, slope {y:g}'
                out.append(f"| {label} | {int((acc & (f['kind'] == 'true')).sum())} / "
                           f"{int((acc & (f['kind'] == 'other')).sum())} / {int((acc & (f['kind'] == 'false')).sum())}"
                           f" | {int((acc & (f['kind'] == 'control')).sum())} |")
                del own
        out.append('')
    txt = '\n'.join(out)
    (E2E / f'decision_{a.split}.md').write_text(txt)
    print(txt)


def visible_sets(occ, lo: np.ndarray, vox: float, eyes: np.ndarray, X: np.ndarray, end: np.ndarray,
                 max_range: float = 60.0, start: float = 0.3) -> list[np.ndarray]:
    """For every viewpoint the landmarks it sees: the segment from the viewpoint (from ``start``) to the landmark
    (up to ``end`` before it: the landmark sits on or in its object) crosses no occupied voxel of the TLS grid."""
    import torch
    dev = occ.device
    dims = torch.as_tensor(occ.shape, device=dev)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    Et = torch.as_tensor(end, dtype=torch.float32, device=dev)
    lot = torch.as_tensor(lo, dtype=torch.float32, device=dev)
    S = int(np.ceil(max_range / (vox / 2)))
    ts = torch.arange(S, device=dev, dtype=torch.float32) * (vox / 2) + start
    out = []
    for e in eyes:
        et = torch.as_tensor(e, dtype=torch.float32, device=dev)
        d = Xt - et
        L = torch.linalg.vector_norm(d, dim=1)
        cand = torch.nonzero(L < max_range).squeeze(1)
        if not len(cand):
            out.append(np.zeros(0, np.int64))
            continue
        u = d[cand] / L[cand, None]
        lim = (L[cand] - Et[cand])[:, None]
        pts = et + u[:, None, :] * ts[None, :, None]                       # (C, S, 3)
        ijk = torch.floor((pts - lot) / vox).long()
        inside = ((ijk >= 0) & (ijk < dims)).all(-1) & (ts[None, :] < lim)
        ijk = torch.where(inside[..., None], ijk, torch.zeros_like(ijk))
        hit = occ[ijk[..., 0], ijk[..., 1], ijk[..., 2]] & inside
        out.append(cand[~hit.any(1)].cpu().numpy())
    return out


def cmd_visviews(a):
    """Round 4, item 2 (lean variant): the landmarks of form A (whole TLS cloud), map views by visibility: one view
    per viewpoint of the 5 m grid = the landmarks it sees (line of sight free in a TLS occupancy grid of ``--vox``
    metres, within 60 m). No virtual scan, no detector run on views; the engine forms its tuples inside the views
    (its existing view rule)."""
    import torch
    from ellipse_recog.landmarks.map import LandmarkMap
    vox = a.vox
    rows = []
    for site in (B.CC, B.KC, B.OQ):
        t0 = time.perf_counter()
        p = B.tls_cloud(site)
        lo = p.min(0) - 1.0
        dims = np.ceil((p.max(0) + 1.0 - lo) / vox).astype(int)
        occ = torch.zeros(tuple(dims), dtype=torch.bool, device='cuda')
        ijk = torch.as_tensor(np.floor((p - lo) / vox).astype(np.int64), device='cuda')
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        torch.cuda.synchronize()
        t_occ = time.perf_counter() - t0
        eyes = np.load(B.OUT / 'vscan' / f'{site}_grid5.npy')
        for det in a.dets.split(','):
            name = map_name(det, 'V', site)
            z = B.tls_map(det, site, 'tiles', full=True)
            X = z['xyz'].astype(np.float64)
            end = np.clip(z['size'].astype(np.float64) / 2, 0.5, 2.0)
            t1 = time.perf_counter()
            sets = visible_sets(occ, lo, vox, eyes, X, end)
            torch.cuda.synchronize()
            t_vis = time.perf_counter() - t1
            obs_kf = np.concatenate([np.full(len(s), i) for i, s in enumerate(sets)]).astype(np.int32)
            owner = np.concatenate(sets).astype(np.int32)
            nobs = np.bincount(owner, minlength=len(X))
            poses = np.tile(np.eye(4), (len(eyes), 1, 1))
            poses[:, :3, 3] = eyes
            _save_map(name, LandmarkMap(X, np.abs(z['score']).astype(np.float64), z['size'].astype(np.float64),
                                        nobs, {}, poses, det, obs_kf, owner),
                      dict(form='V', site=site, det=det, vox=vox, occ_s=t_occ, vis_s=t_vis))
            rows.append(dict(site=site, det=det, landmarks=len(X), seen=int((nobs > 0).sum()),
                             per_view=float(np.median([len(s) for s in sets])), occ_s=t_occ, vis_s=t_vis,
                             occ_mb=occ.numel() / 1e6))
            print(rows[-1], flush=True)
        del occ
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(E2E / 'visviews.csv', index=False)


DETS5 = ('edges:curv', 'edges:occv', 'edges:vert', 'comb:curv+ss')
REF5 = (('ss_tsdf@D030', 'sub'), ('objects', 'sub'))


def cmd_doctables5(a):
    """Tables of round 5 (end-to-end with the near-vertical edges), from the stored result files."""
    rows = [(det, cloud) for det in DETS5 for cloud in ('scan', 'sub')] + [(d, c) for d, c in REF5]
    out = ['### TLS virtual scans (5 m grid): found / near / wrong place (queries in brackets)', '',
           '| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | '
           'control answers (tuning + validation) | engine ms |', '|' + '---|' * 11]
    for det, cloud in rows:
        for mth in METHODS:
            t, v = load('tune', det, cloud, 'B', mth), load('val', det, cloud, 'B', mth)
            if t is None or v is None:
                continue
            ct, cv = load('tune', det, cloud, 'Bc', mth), load('val', det, cloud, 'Bc', mth)
            parts = [f'{cell(x)} ({len(x)})' if i in (0, 3) else cell(x) for i, x in enumerate(
                (t, t[t['env'] == 'indoor'], t[t['env'] == 'outdoor'], v, v[v['env'] == 'indoor'],
                 v[v['env'] == 'outdoor']))]
            ms = pd.concat([t, v])['t_backend_s'].median() * 1000
            ref = ' (round 3)' if (det, cloud) in REF5 else ''
            out.append(f"| {det}{ref} | {cloud} | {mth} | {' | '.join(parts)} | "
                       f"{int(ct['est'].notna().sum() + cv['est'].notna().sum())} of {len(ct) + len(cv)} | {ms:.2f} |")
    out += ['', '### Same queries (with a mobile map: tuning 1,102, validation 928), found: TLS virtual scans / mobile '
            'map', '', '| front-end | cloud | method | tuning | validation |', '|---|---|---|---|---|']
    for det, cloud in rows:
        for mth in METHODS:
            cs = []
            for sp in ('tune', 'val'):
                b, m = load(sp, det, cloud, 'B', mth), load(sp, det, cloud, 'M', mth)
                if b is None or m is None:
                    cs.append('-')
                    continue
                b = b[b['sequence'].isin(B.MOBILE_MAP)]
                cs.append(f"{int((classify(b) == 'found').sum())} / {int((classify(m) == 'found').sum())}")
            out.append(f'| {det} | {cloud} | {mth} | {cs[0]} | {cs[1]} |')
    out += ['', '### Misses per split (TLS virtual scans; unanswered: true place on top refused / lower in the list / '
            'not in the list)', '', '| front-end | cloud | method | tuning | validation |', '|---|---|---|---|---|']
    for det, cloud in rows:
        for mth in METHODS:
            cs = []
            for sp in ('tune', 'val'):
                b = load(sp, det, cloud, 'B', mth)
                cs.append('-' if b is None else ' / '.join(map(str, misses(b))))
            out.append(f'| {det} | {cloud} | {mth} | {cs[0]} | {cs[1]} |')
    out += ['', '### Error of the found answers (TLS virtual scans, tuning + validation; median m, deg; found) and '
            'landmarks per query (median)', '', '| front-end | cloud | method | error | landmarks per query |',
            '|---|---|---|---|---|']
    for det, cloud in rows:
        for mth in METHODS:
            t, v = load('tune', det, cloud, 'B', mth), load('val', det, cloud, 'B', mth)
            if t is None or v is None:
                continue
            d = pd.concat([t, v])
            f = classify(d) == 'found'
            err = f"{d.loc[f, 'te'].median():.2f}, {d.loc[f, 're'].median():.2f} ({int(f.sum())})" if f.any() else '-'
            out.append(f"| {det} | {cloud} | {mth} | {err} | {d['n'].median():.0f} |")
    out += ['', '### Map size per site (Christ Church / Keble College / Observatory Quarter): landmarks, engine files MB',
            '', '| front-end | map | landmarks | engine files (MB) |', '|---|---|---|---|']
    eng = work_root() / 'demos' / 'boreas' / 'engine'
    for det in DETS5:
        for tag in ('v5scan', 'v5sub'):
            lms, mb = [], []
            for site in (B.CC, B.KC, B.OQ):
                name = f'{site}-{det}-{tag}'
                info = json.loads((MAPS / name / '.built').read_text())
                lms.append(f"{info['landmarks']:,}")
                mb.append(f"{sum(f.stat().st_size for f in eng.glob(f'spires_tls-{name}-*')) / 1e6:.1f}")
            out.append(f"| {det} | {tag} | {' / '.join(lms)} | {' / '.join(mb)} |")
    txt = '\n'.join(out)
    (E2E / 'doctables5.md').write_text(txt)
    print(txt)


def cmd_doctables4(a):
    """Tables of round 4 (items 1 and 2), from the stored result files."""
    out = ['### Misses of the best row per split (selective scale space, submaps, form B, triples)', '',
           '| split | queries | found | missed | on top, refused | lower in the list | not in the list |',
           '|---|---|---|---|---|---|---|']
    for sp in ('tune', 'val'):
        d = load(sp, 'ss_tsdf@D030', 'sub', 'B', 'ours_gpu_tri_comb')
        f = int((classify(d) == 'found').sum())
        m = misses(d)
        out.append(f'| {sp} | {len(d)} | {f} | {len(d) - f} | {m[0]} | {m[1]} | {m[2]} |')
    out += ['', '### Decision: reference against the existing line rule with accept_count 16 (best row)', '',
            '| split | decision | found / near / wrong place | control answers |', '|---|---|---|---|']
    for sp in ('tune', 'val'):
        for tag, lab in (('', 'nfa (reference)'), ('_line16', 'line, accept_count 16, slope 0.13')):
            d = load(sp, 'ss_tsdf@D030', 'sub', 'B', 'ours_gpu_tri_comb' + tag)
            c = load(sp, 'ss_tsdf@D030', 'sub', 'Bc', 'ours_gpu_tri_comb' + tag)
            out.append(f"| {sp} | {lab} | {cell(d)} | {int(c['est'].notna().sum())} of {len(c)} |")
    out += ['', '### Form V (whole-cloud landmarks, views by visibility) against forms A and B, submaps '
            '(found / near / wrong place)', '',
            '| front-end | method | tuning: A | V | B | validation: A | V | B | control answers of V (both splits) |',
            '|---|---|---|---|---|---|---|---|---|']
    for det in DETS:
        for mth in METHODS:
            cs = [cell(load(sp, det, 'sub', f, mth)) for sp in ('tune', 'val') for f in ('A', 'V', 'B')]
            ctl = sum(int(load(sp, det, 'sub', 'Vc', mth)['est'].notna().sum()) for sp in ('tune', 'val'))
            out.append(f"| {det} | {mth} | {' | '.join(cs)} | {ctl} of 2222 |")
    out += ['', '### Form V by environment (triples; found)', '', '| front-end | split | indoor A / V / B | '
            'outdoor A / V / B |', '|---|---|---|---|']
    for det in DETS:
        for sp in ('tune', 'val'):
            r = {f: load(sp, det, 'sub', f, 'ours_gpu_tri_comb') for f in ('A', 'V', 'B')}
            ce = lambda env: ' / '.join(str(int((classify(x[x['env'] == env]) == 'found').sum()))  # noqa: E731
                                        for x in r.values())
            out.append(f'| {det} | {sp} | {ce("indoor")} | {ce("outdoor")} |')
    vis = pd.read_csv(E2E / 'visviews.csv')
    out += ['', '### Form V build (per site; occupancy grid 0.25 m on the graphics processor)', '',
            '| site | front-end | landmarks | seen from a viewpoint | landmarks per view (median) | grid build s | '
            'visibility s | grid MB |', '|---|---|---|---|---|---|---|---|']
    for r in vis.itertuples():
        out.append(f'| {r.site} | {r.det} | {r.landmarks} | {r.seen} | {r.per_view:.0f} | {r.occ_s:.2f} | '
                   f'{r.vis_s:.2f} | {r.occ_mb:.0f} |')
    txt = '\n'.join(out)
    (E2E / 'doctables4.md').write_text(txt)
    print(txt)


def cmd_doctables(a):
    """Tables of the report (docs/spires_tls_bench.md section 12), both splits, from the stored result files."""
    out = []
    for form, title in (('A', 'Form A: the detector on the whole TLS cloud (tiles)'),
                        ('B', 'Form B: the detector on virtual scans (5 m grid)'), ('M', 'Reference: mobile map')):
        out += [f'### {title} (found / near / wrong place)', '',
                '| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | '
                'control: answered (tuning + validation) | engine ms |', '|' + '---|' * 11]
        for det in DETS:
            for cloud in ('scan', 'sub'):
                for mth in METHODS:
                    t, v = load('tune', det, cloud, form, mth), load('val', det, cloud, form, mth)
                    if t is None or v is None:
                        continue
                    if form == 'M':
                        ctl = '-'
                    else:
                        ct, cv = load('tune', det, cloud, form + 'c', mth), load('val', det, cloud, form + 'c', mth)
                        ctl = f"{int(ct['est'].notna().sum() + cv['est'].notna().sum())} of {len(ct) + len(cv)}"
                    parts = [f'{cell(x)} ({len(x)})' if i in (0, 3) else cell(x) for i, x in enumerate(
                        (t, t[t['env'] == 'indoor'], t[t['env'] == 'outdoor'], v, v[v['env'] == 'indoor'],
                         v[v['env'] == 'outdoor']))]
                    ms = pd.concat([t, v])['t_backend_s'].median() * 1000
                    out.append(f"| {det} | {cloud} | {mth} | {' | '.join(parts)} | {ctl} | {ms:.2f} |")
        out.append('')
    out += ['### Same queries (the queries with a mobile map: tuning 1,102, validation 928), found', '',
            '| front-end | cloud | method | tuning: A / B / M | validation: A / B / M |', '|---|---|---|---|---|']
    for det in DETS:
        for cloud in ('scan', 'sub'):
            for mth in METHODS:
                cells = []
                for sp in ('tune', 'val'):
                    f = []
                    for form in ('A', 'B', 'M'):
                        d = load(sp, det, cloud, form, mth)
                        d = d[d['sequence'].isin(B.MOBILE_MAP)]
                        f.append(str(int((classify(d) == 'found').sum())))
                    cells.append(' / '.join(f))
                out.append(f'| {det} | {cloud} | {mth} | {cells[0]} | {cells[1]} |')
    out += ['', '### Misses (ORACLE diagnosis, unanswered queries; tuning + validation): true place on top but '
            'refused / lower in the list / not in the list', '', '| front-end | cloud | method | form A | form B | '
            'mobile map |', '|---|---|---|---|---|---|']
    for det in DETS:
        for cloud in ('scan', 'sub'):
            for mth in METHODS:
                cs = []
                for form in ('A', 'B', 'M'):
                    d = pd.concat([load('tune', det, cloud, form, mth), load('val', det, cloud, form, mth)])
                    cs.append(' / '.join(map(str, misses(d))))
                out.append(f"| {det} | {cloud} | {mth} | {' | '.join(cs)} |")
    out += ['', '### Error of the found answers (tuning + validation; median m, deg; found)', '',
            '| front-end | cloud | method | form A | form B | mobile map |', '|---|---|---|---|---|---|']
    for det in DETS:
        for cloud in ('scan', 'sub'):
            for mth in METHODS:
                cs = []
                for form in ('A', 'B', 'M'):
                    d = pd.concat([load('tune', det, cloud, form, mth), load('val', det, cloud, form, mth)])
                    f = classify(d) == 'found'
                    cs.append(f"{d.loc[f, 'te'].median():.2f}, {d.loc[f, 're'].median():.2f} ({int(f.sum())})"
                              if f.any() else '-')
                out.append(f"| {det} | {cloud} | {mth} | {' | '.join(cs)} |")
    txt = '\n'.join(out)
    (E2E / 'doctables.md').write_text(txt)
    print(txt)


# ---- round 6: two-view agreement (A) and rolling-window vote (B) --------------------------------------------------
SEQ = E2E / 'seq'
TRI = 'ours_gpu_tri_comb'
GAPS = (2.0, 5.0, 10.0, 20.0)
WIN_L = (5.0, 10.0, 20.0, 40.0)
WIN_N = (2, 4, 8)
AGREE_TOL_M, AGREE_TOL_REL, AGREE_TOL_DEG = 2.0, 0.02, 5.0     # the declared values of the existing two-view rule


def _yaw(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rich(m, res, det, x) -> dict:
    """Round 8: the quantities that the method has for its first hypotheses (no ground truth): all groups in the
    decision order (count, votes, pairs, position, heading), the terms of the reference rule (bound without and with
    the local term, ratio, chance), and the support per view (verified landmarks of the first hypothesis in each
    view of the joined query; ``m.query_views``, else one view)."""
    from ellipse_recog.core.decision import log10_nfa
    order = np.lexsort((-res['votes'], -res['count']))
    top = int(order[0])
    n = len(x)
    views = getattr(m, 'query_views', None) or [(0, n)]
    mq = res['match_q'][res['match_pose'] == top]
    per = [int(((mq >= a) & (mq < b)).sum()) for a, b in views]
    yaw = np.degrees(np.arctan2(res['R'][:, 1, 0], res['R'][:, 0, 0]))
    H = max(int(res.get('fits', 0)), int(getattr(m, 'n_views', 0) or 0))
    p = float(det.get('chance_p', np.nan))
    return dict(counts_all=res['count'][order].tolist(), votes_all=res['votes'][order].tolist(),
                pairs_all=res['pairs'][order].tolist(), yaw_all=yaw[order].tolist(),
                view_n=[int(b - a) for a, b in views], view_count=per, n_match_top=int(len(mq)),
                chance_p=p, H=H, log10_bound=float(log10_nfa(int(res['count'][top]), n, p, H)),
                log10_local=float(det['log10_local']) if 'log10_local' in det else None,
                shift_max=int(det['shift_max']) if 'shift_max' in det else None,
                ratio_ok=bool(det.get('ratio_ok', False)), bound_ok=bool(det.get('bound_ok', False)))


def _record(m, x, uid, extra=None, rich=False):
    """Run the method's back-end and its decision on the query landmarks ``x`` (levelled); the first hypothesis
    (decision order: highest count, ties by votes) and the decision inputs (``rich``: also :func:`_rich`)."""
    t1 = time.perf_counter()
    res = m.run_backend(x)
    best, score, det = m._decide(res, x)
    dt = time.perf_counter() - t1
    rec = dict(uid=uid, n=len(x), accepted=best is not None, t_s=dt, fits=int(res.get('fits', 0)),
               groups=int(res.get('groups', 0) or 0), **(extra or {}))
    if res.get('groups'):
        order = np.lexsort((-res['votes'], -res['count']))
        top = int(order[0])
        rec.update(R=res['R'][top].tolist(), t=res['t'][top].tolist(), count=int(res['count'][top]),
                   gt_all=res['t'][order].tolist(), count_far=int(det.get('count_far', 0)) if det else None,
                   log10_nfa=float(det['log10_nfa']) if det and 'log10_nfa' in det else None)
        if best is not None and best != top:
            rec.update(R=res['R'][best].tolist(), t=res['t'][best].tolist())
        if rich:
            rec.update(_rich(m, res, det, x))
    return rec


def cmd_seqfirst(a):
    """First hypotheses of every query and view of a split (single view; form B or the control Bc)."""
    import torch
    from ellipse_recog.api import make_method
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    SEQ.mkdir(parents=True, exist_ok=True)
    out = SEQ / f'{a.split}_{a.det}_{a.cloud}_{a.forms[0]}_first.pkl'
    if out.exists() and not a.force:
        return
    Q = queries(a.split)
    V = B.views_items(a.split)
    items = pd.concat([Q[['uid', 'sequence', 'site']].assign(role='query'),
                       V[['uid', 'sequence', 'site']].assign(role='view')]).drop_duplicates('uid')
    rows = []
    for site, g in items.groupby('site'):
        ms = OTHER[site] if a.forms[0].endswith('c') else site
        p = dict(cfg[TRI])
        m = make_method(p.pop('method'), p)
        m.load_map(MAPS / map_name(a.det, 'B', ms, a.cloud))
        for r in g.itertuples():
            lm, R = query_input(a.det, a.cloud, r.uid)
            m._set_query_tag(lm)
            rows.append(_record(m, lm.xyz.astype(np.float64), r.uid, dict(role=r.role, sequence=r.sequence,
                                                                         site=r.site, Rlev=R.tolist())))
        del m
        gc.collect()
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_pickle(out)
    print(f'{out.name}: {len(rows)} items', flush=True)


def _horizon(Q, V, L: float, N: int):
    """Per query: the views of its horizon (path length L ending at the query, N views at even spacing: the query and
    the views nearest to s_q - i L / (N - 1) of the same walk, from the odometry), or None without a full horizon."""
    out = {}
    for seqname, g in Q.groupby('sequence'):
        o = B.odometry(seqname)
        v = V[V['sequence'] == seqname].sort_values('path_m')
        vp, vu = v['path_m'].to_numpy(), v['uid'].to_numpy()
        vs = v['scan'].to_numpy()
        for r in g.itertuples():
            sq = o['s'][int(r.scan)]
            if sq - L < vp[0] - B.VIEW_STEP / 2:
                out[r.uid] = None
                continue
            sel = []
            for i in range(1, N):
                j = int(np.argmin(np.abs(vp - (sq - i * L / (N - 1)))))
                sel.append((vu[j], int(vs[j])))
            out[r.uid] = (int(r.scan), sel)
    return out


def _horizon_grow(Q, V, Lmax: float, d: float):
    """Growing horizon (round 7): per query, the views at s_q - i d (i = 1, 2, ...) as far back as the walk goes and
    at most Lmax; a query at the start of a walk is the single view. Returns (scan, views, available path)."""
    out = {}
    for seqname, g in Q.groupby('sequence'):
        o = B.odometry(seqname)
        v = V[V['sequence'] == seqname].sort_values('path_m')
        vp, vu, vs = v['path_m'].to_numpy(), v['uid'].to_numpy(), v['scan'].to_numpy()
        for r in g.itertuples():
            sq = o['s'][int(r.scan)]
            avail = max(sq - vp[0], 0.0)
            k = int(np.floor((min(Lmax, avail) + B.VIEW_STEP / 2) / d))
            sel = []
            for i in range(1, k + 1):
                j = int(np.argmin(np.abs(vp - (sq - i * d))))
                sel.append((vu[j], int(vs[j])))
            out[r.uid] = (int(r.scan), sel, avail)
    return out


def cmd_seqwin(a):
    """Rolling-window vote of every query of a split for the configurations (L, N): the landmarks of the views moved by
    the walk odometry into the query frame (levelled), triples inside each view, one vote, the unchanged decision."""
    import torch
    from ellipse_recog.api import make_method
    cfg = tomllib.loads(CONFIG.read_text())['methods']
    SEQ.mkdir(parents=True, exist_ok=True)
    form = a.forms[0]
    out = SEQ / f'{a.split}_{a.det}_{a.cloud}_{form}_win{a.tag}.pkl'
    if out.exists() and not a.force:
        return
    Q = queries(a.split)
    V = B.views_items(a.split)
    if a.grow_d:                                 # growing horizon: (Lmax, d) -> horizons with the available path
        cfgs = [(float(L), float(d)) for L in a.win_l for d in a.grow_d]
        hz = {c: _horizon_grow(Q, V, *c) for c in cfgs}
    else:
        cfgs = [(float(L), int(N)) for L in a.win_l for N in a.win_n if not (a.n12_only_at and int(N) == 12
                                                                              and float(L) != a.n12_only_at)]
        hz = {c: _horizon(Q, V, *c) for c in cfgs}
    odo = {sname: B.odometry(sname) for sname in Q['sequence'].unique()}
    cache = {}

    def lm_scan(uid):                            # landmarks in the scan frame
        if uid not in cache:
            cache[uid] = B.load_lm(a.det, a.cloud, uid)['xyz'].astype(np.float64)
        return cache[uid]

    rows = []
    for site, g in Q.groupby('site'):
        ms = OTHER[site] if form.endswith('c') else site
        p = dict(cfg[TRI])
        m = make_method(p.pop('method'), p)
        m.load_map(MAPS / map_name(a.det, 'B', ms, a.cloud))
        for r in g.itertuples():
            Rq = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
            Tq = odo[r.sequence]['T'][int(r.scan)]
            for c in cfgs:
                h = hz[c][r.uid]
                base = dict(sequence=r.sequence, site=r.site, L=c[0], N=c[1], Rlev=Rq.tolist())
                if a.grow_d:
                    base.update(d=c[1], N=1 + len(h[1]), avail=h[2])
                if h is None:
                    rows.append(dict(base, uid=r.uid, horizon=False))
                    continue
                parts = [lm_scan(r.uid) @ Rq.T]
                for vu, vs in h[1]:
                    Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                    parts.append((lm_scan(vu) @ Tqv[:3, :3].T + Tqv[:3, 3]) @ Rq.T)
                ends = np.cumsum([len(x) for x in parts])
                m.query_views = [(int(e - len(x)), int(e)) for x, e in zip(parts, ends) if len(x)]
                rows.append(_record(m, np.concatenate(parts), r.uid, dict(base, horizon=True,
                                                                           views=[vu for vu, _ in h[1]]),
                                    rich=a.rich))
                m.query_views = None
        del m
        gc.collect()
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_pickle(out)
    print(f'{out.name}: {len(rows)} rows', flush=True)


def _class(rec_T, Tg):
    from ellipse_recog.geometry import pose_errors
    if rec_T is None:
        return 'none', np.nan, np.nan
    te, re = pose_errors(rec_T, Tg)
    if te <= FOUND_M and re <= FOUND_DEG:
        return 'found', te, re
    return ('wrong' if te > WRONG_M else 'near'), te, re


def _pose_scan(row):
    """The first hypothesis as a pose of the scan frame (levelled answer turned back)."""
    if not isinstance(row.get('t'), list):
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(row['R']), np.asarray(row['t'])
    L = np.eye(4)
    L[:3, :3] = np.asarray(row['Rlev'])
    return T @ L


def _motion(Ra_lev, Ta_odo, Rb_lev, Tb_odo):
    """Planar motion (phi, d) of view b in the levelled frame of view a, from the walk odometry."""
    M = np.eye(4)
    M[:3, :3] = Ra_lev
    Mb = np.eye(4)
    Mb[:3, :3] = Rb_lev
    T = M @ np.linalg.inv(Ta_odo) @ Tb_odo @ np.linalg.inv(Mb)
    return _yaw(T[:3, :3]), T[:2, 3]


def _agree(ha, hb, phi, d) -> bool:
    """Hypothesis a (x, y, yaw) moved by the motion (phi, d) of b in a's frame agrees with hypothesis b (the test of
    limits/scanpair.agree: within 2 m + 2 % of |d| and 5 deg)."""
    xa, ya, wa = ha
    xb, yb, wb = hb
    c, s_ = np.cos(wa), np.sin(wa)
    px, py = xa + c * d[0] - s_ * d[1], ya + s_ * d[0] + c * d[1]
    dw = (wa + phi - wb + np.pi) % (2 * np.pi) - np.pi
    return bool(np.hypot(px - xb, py - yb) <= AGREE_TOL_M + AGREE_TOL_REL * np.hypot(*d)
                and abs(np.degrees(dw)) <= AGREE_TOL_DEG)


def _hyp(row):
    """(x, y, yaw) of the first hypothesis of the levelled query frame, or None."""
    if not isinstance(row.get('t'), list):
        return None
    return float(row['t'][0]), float(row['t'][1]), _yaw(np.asarray(row['R']))


def twoview(split, det, cloud, form, gap, T=None):
    """Part A per query: (reference accepted, two-view answer accepted, answer pose of the scan frame)."""
    F = pd.read_pickle(SEQ / f'{split}_{det}_{cloud}_{form}_first.pkl').set_index('uid')
    Q = queries(split)
    V = B.views_items(split)
    out = []
    for seqname, g in Q.groupby('sequence'):
        o = B.odometry(seqname)
        pos = o['T'][:, :3, 3]
        v = V[V['sequence'] == seqname]
        vsc, vu = v['scan'].to_numpy(), v['uid'].to_numpy()
        for r in g.itertuples():
            q = F.loc[r.uid].to_dict()
            ref = bool(q['accepted'])
            # partner: the latest earlier view at a straight-line odometry distance of at least the gap (at most
            # gap + 5 m: a gap in the view list)
            earlier = np.flatnonzero(vsc < int(r.scan))
            dist = np.linalg.norm(pos[vsc[earlier]] - pos[int(r.scan)], axis=1)
            okp = earlier[(dist >= gap) & (dist <= gap + 5.0)]
            two = False
            if not ref and len(okp) and _hyp(q) is not None:
                pu, ps = vu[okp[-1]], int(vsc[okp[-1]])
                pr = F.loc[pu].to_dict()
                if _hyp(pr) is not None:
                    phi, d = _motion(np.asarray(pr['Rlev']), o['T'][ps], np.asarray(q['Rlev']), o['T'][int(r.scan)])
                    two = _agree(_hyp(pr), _hyp(q), phi, d)
            out.append(dict(uid=r.uid, env=r.env, ref=ref, two=two, partner=bool(len(okp)),
                            pose=_pose_scan(q) if (ref or two) else None, top=_pose_scan(q),
                            gt_all=q.get('gt_all')))
    return pd.DataFrame(out)


def _tab_counts(cls) -> str:
    c = pd.Series(cls)
    return f"{(c == 'found').sum()} / {(c == 'near').sum()} / {(c == 'wrong').sum()}"


def _miss3(df, T):
    """Corrected miss breakdown of the unanswered queries: true place first but refused / lower / not in the list."""
    a = b = c = 0
    for r in df.itertuples():
        if r.pose is not None:
            continue
        g = r.gt_all if isinstance(r.gt_all, list) else []
        d = [np.hypot(t[0] - T[r.uid][0, 3], t[1] - T[r.uid][1, 3]) for t in g]
        if d and d[0] <= 2.0:
            a += 1
        elif d and min(d) <= 2.0:
            b += 1
        else:
            c += 1
    return a, b, c


def cmd_seqreport(a):
    """Tables of round 6 (docs/spires_tls_bench.md section 15) from the stored pickles."""
    T = B.truth()
    lines = []
    for split in a.splits:
        Q = queries(split)
        env = dict(zip(Q['uid'], Q['env']))
        for det in a.dets.split(','):
            for cloud in a.clouds:
                f1 = SEQ / f'{split}_{det}_{cloud}_B_first.pkl'
                if not f1.exists():
                    continue
                lines += [f'## {split} {det} {cloud}', '', '### Part A: two-view agreement (union with the single-view '
                          'reference; found / near / wrong place)', '',
                          '| gap | all | indoor | outdoor | new answers of the two-view rule | queries with a partner | '
                          'control answers | misses: first refused / lower / not in list |', '|---|---|---|---|---|---|---|---|']
                for gap in a.gaps:
                    df = twoview(split, det, cloud, 'B', gap)
                    ctl = twoview(split, det, cloud, 'Bc', gap)
                    cls = [(_class(r.pose, T[r.uid])[0]) for r in df.itertuples()]
                    df['cls'] = cls
                    new = df[df['two']]
                    lines.append(f"| {gap:g} m | {_tab_counts(df['cls'])} | "
                                 f"{_tab_counts(df.loc[df['env'] == 'indoor', 'cls'])} | "
                                 f"{_tab_counts(df.loc[df['env'] == 'outdoor', 'cls'])} | {_tab_counts(new['cls'])} | "
                                 f"{int(df['partner'].sum())} | {int(ctl['ref'].sum() + ctl['two'].sum())} of {len(ctl)} | "
                                 f"{' / '.join(map(str, _miss3(df, T)))} |")
                f2 = SEQ / f'{split}_{det}_{cloud}_B_win.pkl'
                if not f2.exists():
                    continue
                W = pd.read_pickle(f2)
                C = pd.read_pickle(SEQ / f'{split}_{det}_{cloud}_Bc_win.pkl')
                F = pd.read_pickle(f1).set_index('uid')
                lines += ['', '### Part B: rolling-window vote (found / near / wrong place; no full horizon = not '
                          'answered)', '', '| L | N | all | indoor | outdoor | no horizon | union with the single view | '
                          'control answers | misses: first refused / lower / not in list | error of found (m, deg) | '
                          'ms per query |', '|---|---|---|---|---|---|---|---|---|---|---|']
                for (L, N), g in W.groupby(['L', 'N']):
                    cls, uni, rows = [], [], []
                    for r in g.to_dict('records'):
                        pose = _pose_scan(r) if r.get('horizon') and r.get('accepted') else None
                        c, te, re = _class(pose, T[r['uid']])
                        cls.append(c)
                        q = F.loc[r['uid']].to_dict()
                        up = _pose_scan(q) if q['accepted'] else pose
                        uni.append(_class(up, T[r['uid']])[0])
                        rows.append(dict(uid=r['uid'], pose=pose, gt_all=r.get('gt_all'), te=te, re=re, cls=c))
                    rr = pd.DataFrame(rows)
                    e = np.array([env[u] for u in g['uid']])
                    cg = C[(C['L'] == L) & (C['N'] == N)]
                    fnd = rr['cls'] == 'found'
                    err = f"{rr.loc[fnd, 'te'].median():.2f}, {rr.loc[fnd, 're'].median():.2f}" if fnd.any() else '-'
                    hz = g['horizon'].astype(bool)
                    lines.append(f"| {L:g} | {N} | {_tab_counts(cls)} | {_tab_counts(np.array(cls)[e == 'indoor'])} | "
                                 f"{_tab_counts(np.array(cls)[e == 'outdoor'])} | {int((~hz).sum())} | {_tab_counts(uni)} | "
                                 f"{int((cg['accepted'] == True).sum())} of {len(cg)} | "  # noqa: E712
                                 f"{' / '.join(map(str, _miss3(rr[hz.to_numpy()], T)))} | {err} | "
                                 f"{1000 * g.loc[hz, 't_s'].median():.1f} |")
                lines.append('')
    txt = '\n'.join(lines)
    (E2E / f'seqreport{a.tag}.md').write_text(txt)
    print(txt)


def cmd_r7report(a):
    """Round 7 tables: fixed horizons of 60 and 80 m (and the round-6 ones), the growing horizon by available path."""
    T = B.truth()
    lines = []
    for split in a.splits:
        Q = queries(split)
        env = dict(zip(Q['uid'], Q['env']))
        for det in a.dets.split(','):
            for cloud in a.clouds:
                F = SEQ / f'{split}_{det}_{cloud}_B_first.pkl'
                if not F.exists():
                    continue
                for tag, title in (('_r7fix', 'fixed horizon'), ('_r7grow', 'growing horizon')):
                    f = SEQ / f'{split}_{det}_{cloud}_B_win{tag}.pkl'
                    if not f.exists():
                        continue
                    W = pd.read_pickle(f)
                    C = pd.read_pickle(SEQ / f'{split}_{det}_{cloud}_Bc_win{tag}.pkl')
                    grow = tag == '_r7grow'
                    lines += [f'## {split} {det} {cloud}: {title}', '',
                              ('| L_max | d |' if grow else '| L | N |') + ' all | indoor | outdoor |' +
                              ('' if grow else ' no horizon |') + ' control answers | misses: first refused / lower / '
                              'not in list | error of found (m, deg) | views per query, median | ms per query, median |',
                              '|' + '---|' * (11 if not grow else 10)]
                    keys = ['L', 'd'] if grow else ['L', 'N']
                    for kv, g in W.groupby(keys):
                        rows = []
                        for r in g.to_dict('records'):
                            pose = _pose_scan(r) if r.get('horizon', True) and r.get('accepted') else None
                            c, te, re = _class(pose, T[r['uid']])
                            rows.append(dict(uid=r['uid'], pose=pose, gt_all=r.get('gt_all'), te=te, re=re, cls=c,
                                             env=env[r['uid']], avail=r.get('avail', np.nan), N=r.get('N')))
                        rr = pd.DataFrame(rows)
                        cg = C[(C[keys[0]] == kv[0]) & (C[keys[1]] == kv[1])]
                        fnd = rr['cls'] == 'found'
                        err = f"{rr.loc[fnd, 'te'].median():.2f}, {rr.loc[fnd, 're'].median():.2f}" if fnd.any() else '-'
                        hz = g['horizon'].astype(bool).to_numpy() if 'horizon' in g else np.ones(len(g), bool)
                        cells = [_tab_counts(rr['cls']), _tab_counts(rr.loc[rr['env'] == 'indoor', 'cls']),
                                 _tab_counts(rr.loc[rr['env'] == 'outdoor', 'cls'])]
                        if not grow:
                            cells.append(str(int((~hz).sum())))
                        cells += [f"{int((cg['accepted'] == True).sum())} of {len(cg)}",  # noqa: E712
                                  ' / '.join(map(str, _miss3(rr[hz], T))), err,
                                  f"{g.loc[hz, 'N'].median():.0f}", f"{1000 * g.loc[hz, 't_s'].median():.1f}"]
                        lines.append(f'| {kv[0]:g} | {kv[1]:g} | ' + ' | '.join(cells) + ' |')
                        if grow and a.bins_for and (kv[0], kv[1]) == tuple(a.bins_for):
                            edges = sorted({0.0, 10.0, 20.0, 40.0, float(kv[0])}) + [1e9]   # last bin: full horizon
                            labels = [f'{lo:g}-{hi:g} m' for lo, hi in zip(edges[:-2], edges[1:-1])] + \
                                     [f'{edges[-2]:g} m or more (full horizon)']
                            rr['bin'] = pd.cut(rr['avail'], edges, right=False, labels=labels)
                            lines += ['', f'Growing horizon L_max = {kv[0]:g} m, d = {kv[1]:g} m by the path available '
                                      'behind the query (found / near / wrong place):', '',
                                      '| path available | queries | all | indoor | outdoor |', '|---|---|---|---|---|']
                            for b, gb in rr.groupby('bin', observed=True):
                                lines.append(f"| {b} | {len(gb)} | {_tab_counts(gb['cls'])} | "
                                             f"{_tab_counts(gb.loc[gb['env'] == 'indoor', 'cls'])} | "
                                             f"{_tab_counts(gb.loc[gb['env'] == 'outdoor', 'cls'])} |")
                            lines.append('')
                    lines.append('')
    txt = '\n'.join(lines)
    (E2E / f'r7report{a.tag}.md').write_text(txt)
    print(txt)


def cmd_drift(a):
    """Odometry drift against the horizon (evaluation side): error of the walk odometry between a query and the view at
    path distance L behind it, against the truth."""
    from ellipse_recog.spires import SpiresSequence
    rows = []
    for split in ('tune', 'val'):
        Q = queries(split)
        V = B.views_items(split)
        for seqname, g in Q.groupby('sequence'):
            o = B.odometry(seqname)
            sq_ = SpiresSequence(seqname)
            v = V[V['sequence'] == seqname].sort_values('path_m')
            vp, vs = v['path_m'].to_numpy(), v['scan'].to_numpy()
            for r in g.itertuples():
                s_q = o['s'][int(r.scan)]
                for L in a.win_l:
                    if s_q - L < vp[0]:
                        continue
                    j = int(vs[np.argmin(np.abs(vp - (s_q - L)))])
                    G = sq_.gt_T_world_lidar(sq_.times[[j, int(r.scan)]])
                    if not np.isfinite(G[:, 0, 0]).all():
                        continue
                    E = np.linalg.inv(np.linalg.inv(G[1]) @ G[0]) @ (np.linalg.inv(o['T'][int(r.scan)]) @ o['T'][j])
                    rows.append(dict(split=split, env=r.env, L=L, err_m=float(np.linalg.norm(E[:3, 3])),
                                     err_deg=float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))))
    d = pd.DataFrame(rows)
    d.to_csv(E2E / 'drift.csv', index=False)
    s_ = d.groupby(['split', 'L']).agg(n=('err_m', 'size'), m_med=('err_m', 'median'),
                                        m_p90=('err_m', lambda x: x.quantile(0.9)), deg_med=('err_deg', 'median'),
                                        deg_p90=('err_deg', lambda x: x.quantile(0.9)))
    print(s_.round(3).to_string())
    (E2E / 'drift.md').write_text(s_.round(3).to_string())


# ---- cost of the TLS maps -----------------------------------------------------------------------------------------
def cmd_mapcost(a):
    """Build time of the TLS maps of one detector and site in one process (no file written): form A = the detector
    on every tile; form B = the virtual scans (graphics processor) and the detector on each, 5 m grid, both kinds."""
    from ellipse_recog.spires_tls import tiles, virtual_scan_torch, virtual_submap
    import torch
    rows = []
    p10 = B.tls_cloud(a.site)
    t0 = time.perf_counter()
    for c, idx, inner in tiles(p10, B.TILE_CORE, B.TILE_MARGIN):
        B._TLS['p'] = p10
        B._tile_job((a.det, a.site, c, idx, int(inner.sum())))
    if B.is_gpu(a.det):
        torch.cuda.synchronize()
    rows.append(dict(form='A', seconds=time.perf_counter() - t0))
    eyes = np.load(B.OUT / 'vscan' / f'{a.site}_grid5.npy')
    P = torch.as_tensor(B.tls_cloud(a.site, B.TLS_VOXEL).astype(np.float32), device='cuda')
    for kind in ('scan', 'sub'):
        t0 = time.perf_counter()
        tv = 0.0
        for e in eyes:
            t1 = time.perf_counter()
            q = virtual_scan_torch(P, e, max_range=B.VS_RANGE) if kind == 'scan' else virtual_submap(
                P, e, max_range=B.VS_RANGE)
            tv += time.perf_counter() - t1
            B.run_detector(a.det, q, np.eye(3), side='mobile')
        if B.is_gpu(a.det):
            torch.cuda.synchronize()
        rows.append(dict(form=f'B{kind}', seconds=time.perf_counter() - t0, virtual_s=tv))
    out = E2E / 'mapcost.csv'
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame([dict(r, det=a.det, site=a.site) for r in rows])
    if len(old):
        old = old[~((old['det'] == a.det) & (old['site'] == a.site))]
    pd.concat([old, new]).to_csv(out, index=False)
    print(new.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['maps', 'run', 'report', 'mapcost', 'doctables', 'decision', 'visviews',
                                    'doctables4', 'doctables5', 'seqfirst', 'seqwin', 'seqreport', 'drift',
                                    'r7report'])
    ap.add_argument('--dets', default=','.join(DETS))
    ap.add_argument('--det')
    ap.add_argument('--site')
    ap.add_argument('--cloud', default='sub')
    ap.add_argument('--split', default='tune')
    ap.add_argument('--forms', nargs='+', default=['A', 'B', 'M', 'Ac', 'Bc'])
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--vox', type=float, default=0.25)
    ap.add_argument('--patch', default='', help='JSON merged into the method configuration (existing keys only)')
    ap.add_argument('--tag', default='', help='suffix of the result files of a patched run')
    ap.add_argument('--win-l', type=float, nargs='+', default=list(WIN_L))
    ap.add_argument('--win-n', type=int, nargs='+', default=list(WIN_N))
    ap.add_argument('--gaps', type=float, nargs='+', default=list(GAPS))
    ap.add_argument('--splits', nargs='+', default=['tune'])
    ap.add_argument('--clouds', nargs='+', default=['scan', 'sub'])
    ap.add_argument('--grow-d', type=float, nargs='+', default=[], help='growing horizon: view spacing(s) d (m)')
    ap.add_argument('--n12-only-at', type=float, default=0.0, help='N = 12 only at this L')
    ap.add_argument('--rich', action='store_true', help='seqwin: also the decision quantities of round 8')
    ap.add_argument('--bins-for', type=float, nargs=2, default=None, help='r7report: (L_max, d) of the bin table')
    a = ap.parse_args()
    E2E.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'maps':
        build_maps(a.dets.split(','))
    else:
        {'run': cmd_run, 'report': cmd_report, 'mapcost': cmd_mapcost, 'doctables': cmd_doctables,
         'decision': cmd_decision, 'visviews': cmd_visviews, 'doctables4': cmd_doctables4,
         'doctables5': cmd_doctables5, 'seqfirst': cmd_seqfirst, 'seqwin': cmd_seqwin, 'seqreport': cmd_seqreport,
         'drift': cmd_drift, 'r7report': cmd_r7report}[a.cmd](a)


if __name__ == '__main__':
    main()
