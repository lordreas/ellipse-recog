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
    return f'{seq}-{det}-{cloud}'


def _save_map(name: str, lm, info: dict) -> None:
    wd = MAPS / name
    if (wd / 'landmarks.npz').exists():
        return
    wd.mkdir(parents=True, exist_ok=True)
    lm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(info, landmarks=len(lm), views=int(lm.obs_kf.max()) + 1), indent=1))


def build_maps(dets) -> None:
    from ellipse_recog.landmarks.map import LandmarkMap, merge
    d = B.items()
    T = B.truth()
    for det in dets:
        for site in (B.CC, B.KC, B.OQ):
            # form A: the tile landmarks as they are; one view with the whole site
            z = B.tls_map(det, site, 'tiles', full=True)
            n = len(z['xyz'])
            _save_map(map_name(det, 'A', site), LandmarkMap(
                z['xyz'].astype(np.float64), np.abs(z['score']).astype(np.float64), z['size'].astype(np.float64),
                np.ones(n, np.int64), {}, np.eye(4)[None], det, np.zeros(n, np.int32), np.arange(n, dtype=np.int32)),
                dict(form='A', site=site, det=det))
            # form B: virtual scans (5 m grid), one view per virtual scan, merged by the map builder
            eyes = np.load(B.OUT / 'vscan' / f'{site}_grid5.npy')
            for cloud in ('scan', 'sub'):
                z = B.tls_map(det, site, f'v5{cloud}', full=True)
                xyz, s, size, nobs, _, owner = merge(z['xyz'], np.abs(z['score']).astype(np.float64),
                                                     z['size'].astype(np.float64), {}, z['view'], MERGE_RADIUS, MIN_OBS)
                poses = np.tile(np.eye(4), (len(eyes), 1, 1))
                poses[:, :3, 3] = eyes
                _save_map(map_name(det, 'B', site, cloud), LandmarkMap(
                    xyz, s, size, nobs, {}, poses, det, z['view'].astype(np.int32), owner.astype(np.int32)),
                    dict(form='B', site=site, det=det, cloud=cloud))
        # form M: the mobile maps of round 1 (keyframes with their true poses)
        for mseq in sorted(set(B.MOBILE_MAP.values())):
            kfs = d[(d['sequence'] == mseq) & (d['role'] == 'map')]['uid'].tolist()
            for cloud in ('scan', 'sub'):
                xs, sal, size, kf, poses = [], [], [], [], []
                for k, u in enumerate(kfs):
                    zz = B.load_lm(det, cloud, u)
                    poses.append(T[u])
                    if zz is None or not len(zz['xyz']):
                        continue
                    xs.append(zz['xyz'] @ T[u][:3, :3].T + T[u][:3, 3])
                    sal.append(np.abs(zz['score']))
                    size.append(zz['size'])
                    kf.append(np.full(len(zz['xyz']), k))
                obs_kf = np.concatenate(kf)
                xyz, s, sz, nobs, _, owner = merge(np.concatenate(xs), np.concatenate(sal).astype(np.float64),
                                                   np.concatenate(size).astype(np.float64), {}, obs_kf, MERGE_RADIUS,
                                                   MIN_OBS)
                _save_map(map_name(det, 'M', cloud=cloud, seq=mseq), LandmarkMap(
                    xyz, s, sz, nobs, {}, np.stack(poses), det, obs_kf.astype(np.int32), owner.astype(np.int32)),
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
    """Landmarks levelled with the IMU of the query and the levelling rotation (no ground truth)."""
    from ellipse_recog.landmarks.base import Landmarks
    z = B.load_lm(det, cloud, uid)
    R = B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])
    x = (np.asarray(z['xyz'], np.float64) @ R.T).astype(np.float32)
    return Landmarks(x, np.abs(z['score']).astype(np.float32), z['size'].astype(np.float32), {}, det), R


def groups_for(form: str, Q: pd.DataFrame, det: str, cloud: str):
    """(map name, queries) pairs of a form."""
    out = []
    if form in ('A', 'B', 'Ac', 'Bc'):
        for site, g in Q.groupby('site'):
            ms = OTHER[site] if form.endswith('c') else site
            out.append((map_name(det, form[0], ms, cloud), g))
    else:
        for seq, g in Q.groupby('sequence'):
            if seq in B.MOBILE_MAP:
                out.append((map_name(det, 'M', cloud=cloud, seq=B.MOBILE_MAP[seq]), g))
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
            path = folder / f'{a.det}_{a.cloud}_{form}_{name}.jsonl'
            if path.exists() and not a.force:
                print(f'{path.name}: exists', flush=True)
                continue
            rows, maps = [], {}
            for mname, g in groups_for(form, Q, a.det, a.cloud):
                p = dict(cfg[name])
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
    ap.add_argument('cmd', choices=['maps', 'run', 'report', 'mapcost', 'doctables'])
    ap.add_argument('--dets', default=','.join(DETS))
    ap.add_argument('--det')
    ap.add_argument('--site')
    ap.add_argument('--cloud', default='sub')
    ap.add_argument('--split', default='tune')
    ap.add_argument('--forms', nargs='+', default=['A', 'B', 'M', 'Ac', 'Bc'])
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    E2E.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'maps':
        build_maps(a.dets.split(','))
    else:
        {'run': cmd_run, 'report': cmd_report, 'mapcost': cmd_mapcost, 'doctables': cmd_doctables}[a.cmd](a)


if __name__ == '__main__':
    main()
