"""Tables of docs/corners_check.md (2026-11-20): today's objects against objects plus three-plane corners on Glen
Shields test and on the freeway, triples ``ours_gpu_tri_comb`` and upright-free quads ``v3_quat_nb_q``.

Classes (user's decision of 2026-11-18): found = answered within 2 m and 5 deg; wrong place = answered beyond 15 m;
near = the other answers; refused = no answer. The truth is read here (evaluation) only.

    env -u PYTHONPATH uv run python scripts/study/corners_check.py stopcheck \
        configs/boreas/corners_check_gs.toml:v3_quat_nb_q ...
    env -u PYTHONPATH uv run python scripts/study/corners_check.py identity NEW_RUN:METHOD=OLD_RUN:METHOD ...
    env -u PYTHONPATH uv run python scripts/study/corners_check.py table gs        (or fw)
    env -u PYTHONPATH uv run python scripts/study/corners_check.py corners gs      (or fw): corner statistics
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/study/corners_check.py bytes gs                                    (or fw): map on the GPU, MB per km
Output: data/work/demos/corners_check/ (markdown tables and the per-query files ``per_query_<data>.csv``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402

OUT = work_root() / 'demos' / 'corners_check'

# cells: (method family, landmarks) -> run:method. Objects alone: the stored reference runs (reproduced, see
# ``identity``); objects plus corners: the runs of this study.
DATA = {
    'gs': dict(name='Glen Shields test', config='configs/boreas/corners_check_gs.toml', split='test',
               sets=['A', 'B', 'B2', 'C', 'D', 'E'], notin=['E'],
               cells={'tri objects': 'scale-k-gs-test-tri_comb-nr:ours_gpu_tri_comb',
                      'tri corners': 'corner-gs-test-corners:tri_corners_w1',
                      'quad objects': 'scale-v-gs-test-nbq:v3_quat_nb_q',
                      'quad corners': 'corner-gs-test-corners:v3nbq_corners_w1',
                      'quad objects seed 1': 'corner-gs-test-seed1:v3_quat_nb_q_seed1',
                      'quad objects seed 2': 'corner-gs-test-seed2:v3_quat_nb_q_seed2'},
               time={'tri objects': 'corner-gs-test-ref:ours_gpu_tri_comb',
                     'tri corners': 'corner-gs-test-corners:tri_corners_w1',
                     'quad objects': 'corner-gs-test-ref:v3_quat_nb_q',
                     'quad corners': 'corner-gs-test-corners:v3nbq_corners_w1',
                     'quad objects seed 1': 'corner-gs-test-seed1:v3_quat_nb_q_seed1',
                     'quad objects seed 2': 'corner-gs-test-seed2:v3_quat_nb_q_seed2'}),
    'fw': dict(name='Freeway', config='configs/boreas/corners_fw.toml', split='all',
               sets=['FA', 'FB', 'FC', 'FE', 'FN'], notin=[],
               cells={'tri objects': 'scale-k-fw-tri-comb:ours_gpu_tri_comb',
                      'tri corners': 'corner-fw-tri-corners:tri_corners_w1',
                      'quad objects': 'scale-v-fw-nbq:v3_quat_nb_q',
                      'quad corners': 'corner-fw-quad-corners:v3nbq_corners_w1'},
               time={'tri objects': 'corner-fw-tri-ref:ours_gpu_tri_comb',
                     'tri corners': 'corner-fw-tri-corners:tri_corners_w1',
                     'quad objects': 'corner-fw-quad-ref:v3_quat_nb_q',
                     'quad corners': 'corner-fw-quad-corners:v3nbq_corners_w1'}),
}
PAIRS = [('tri objects', 'tri corners'), ('quad objects', 'quad corners'), ('quad objects', 'quad objects seed 1'),
         ('quad objects', 'quad objects seed 2'), ('quad objects seed 1', 'quad objects seed 2')]
EDGES = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 1e9]
LABELS = ['0-5', '5-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '50-60', '60-70', '70-80',
          '80-100', '100-150', '> 150']


def load(spec: str) -> pd.DataFrame:
    run, method = spec.split(':')
    d = pd.read_parquet(work_root() / 'runs' / run / 'results.parquet')
    d = d[d['method'] == method].copy()
    if d.empty:
        raise SystemExit(f'{spec}: no rows')
    ans = d['est'].notna()
    te, re = d['te'].astype(float), d['re'].astype(float)
    found = ans & (te <= 2.0) & (re <= 5.0)
    wrong = ans & (te > 15.0)
    d['cls'] = np.select([found, wrong, ans], ['found', 'wrong', 'near'], 'refused')
    return d.set_index('uid')


def done(spec: str) -> bool:
    """The run of ``run:method`` has its results file."""
    return (work_root() / 'runs' / spec.split(':')[0] / 'results.parquet').exists()


def debug_value(spec: str, uids, key: str) -> np.ndarray:
    """A ``key=value`` number of the debug text of each query (``debug/<method>/<uid>.npz`` of the run); NaN if
    absent."""
    run, method = spec.split(':')
    out = np.full(len(uids), np.nan)
    for i, u in enumerate(uids):
        p = work_root() / 'runs' / run / 'debug' / method / f'{u}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        for tok in str(z['text']).split() if 'text' in z.files else []:
            if tok.startswith(key + '='):
                try:
                    out[i] = float(tok.split('=', 1)[1])
                except ValueError:
                    pass
    return out


def write(name: str, txt: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(txt)
    print(txt)


# ---- identity of the code without the option ---------------------------------------------------------------
def cmd_identity(a):
    lines = ['| New run: method | Stored run: method | Queries | Same status | Found new / stored | Largest pose '
             'difference of answers |', '|---|---|---|---|---|---|']
    for pair in a.args:
        new, old = pair.split('=')
        n, o = load(new), load(old)
        common = n.index.intersection(o.index)
        same = int((n.loc[common, 'cls'] == o.loc[common, 'cls']).sum())
        both = [u for u in common if n.at[u, 'est'] is not None and o.at[u, 'est'] is not None]
        dmax = max((float(np.abs(np.asarray(n.at[u, 'est']) - np.asarray(o.at[u, 'est'])).max()) for u in both),
                   default=0.0)
        lines.append(f"| {new} | {old} | {len(common)} of {len(o)} | {same} | {int((n['cls'] == 'found').sum())} / "
                     f"{int((o['cls'] == 'found').sum())} | {dmax:.1e} |")
    write(a.out or 'identity.md', '\n'.join(lines) + '\n')


def cmd_stopcheck(a):
    """The stop list of the current code (seed option absent) against the selected tuples of the stored engine cache:
    the same rows (the cache was written by the code before the option)."""
    from ellipse_recog.api import make_method
    from ellipse_recog.core.tuples import select_map_tuples
    from ellipse_recog.core.types import EngineConfig
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    from ellipse_recog.methods.ours_engine import engine_cache_path
    lines = ['| Config: method | Map tuples before the stop list | Kept (stored cache) | Kept (current code) | '
             'K (tuples per cell) | Same tuples, same order |', '|---|---|---|---|---|---|']
    for spec in a.args:
        cfgp, _, name = spec.partition(':')
        cfg = RunConfig.load(REPO / cfgp)
        p = dict(cfg.methods[name])
        m = make_method(p.pop('method'), p)
        m.name = name
        wd = map_workdir(m, cfg.map_split, work_root())
        ecfg = m.ecfg if m.triple else EngineConfig()
        sel = m._map_select()
        fp = engine_cache_path(wd, ecfg)
        if fp.exists():
            full = np.load(fp, allow_pickle=False)
        else:                                       # the rule of build_engine: map tuples of the views
            from ellipse_recog.core.tuples import map_tuples
            from ellipse_recog.landmarks.map import LandmarkMap
            from ellipse_recog.methods.ours_engine import boreas_views
            lm = LandmarkMap.load(wd / 'landmarks.npz')
            t, h = map_tuples(np.asarray(lm.xyz, np.float64), boreas_views(lm), ecfg)
            full = dict(tuples=t, hashes=h)
        stored = np.load(engine_cache_path(wd, ecfg, sel), allow_pickle=False)
        rows, info = select_map_tuples(full['tuples'], full['hashes'], sel, ecfg.hash_radius)
        same = (np.array_equal(full['tuples'][rows], stored['tuples'])
                and np.array_equal(full['hashes'][rows], stored['hashes']))
        lines.append(f"| {spec} | {len(full['tuples']):,} | {len(stored['tuples']):,} | {len(rows):,} | "
                     f"{info.get('limit')} | {'yes' if same else 'NO'} |")
    write(a.out or 'stopcheck.md', '\n'.join(lines) + '\n')


# ---- corner statistics -----------------------------------------------------------------------------------------
def frames(key: str):
    from ellipse_recog.boreas import splits
    from ellipse_recog.eval.runner import RunConfig, select_queries
    d = DATA[key]
    cfg = RunConfig.load(REPO / d['config'])
    cfg.split = d['split']
    return cfg, splits.load_map(cfg.map_split), select_queries(cfg)


def corner_counts(cfg, df) -> pd.DataFrame:
    from ellipse_recog.boreas.sequence import frame_uid
    from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, make_extractor
    ex = CachedExtractor(make_extractor('objects_corners', **cfg.methods['tri_corners_w1']['landmark_params']))
    rows = []
    for s, t in zip(df['sequence'], df['lidar_stamp']):
        uid = frame_uid(str(s), int(t))
        p = ex.path(uid)
        if not p.exists():
            rows.append(dict(uid=uid, corners=np.nan, objects=np.nan))
            continue
        lm = Landmarks.load(p)
        nc = int((lm.tag == 1).sum())
        rows.append(dict(uid=uid, corners=nc, objects=len(lm.xyz) - nc))
    return pd.DataFrame(rows).set_index('uid')


def map_info(cfg, method: str) -> dict:
    from ellipse_recog.api import make_method
    from ellipse_recog.eval.runner import map_workdir
    from ellipse_recog.landmarks.map import LandmarkMap
    p = dict(cfg.methods[method])
    m = make_method(p.pop('method'), p)
    m.name = method
    wd = map_workdir(m, cfg.map_split, work_root())
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    km = float(np.linalg.norm(np.diff(lm.keyframes[:, :3, 3], axis=0), axis=1).sum()) / 1000
    tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag)
    return dict(folder=wd.name, km=km, landmarks=len(lm.xyz), objects=int((tag == 0).sum()),
                corners=int((tag == 1).sum()), keyframes=len(lm.keyframes), xyz_objects=lm.xyz[tag == 0])


def cmd_corners(a):
    key = a.args[0]
    d = DATA[key]
    cfg, mdf, q = frames(key)
    cm = corner_counts(cfg, mdf)
    cq = corner_counts(cfg, q)
    q = q.set_index('uid')
    cq = cq.join(q[['set']])
    mo, mc = map_info(cfg, 'ours_gpu_tri_comb'), map_info(cfg, 'tri_corners_w1')
    xo, xc = mo.pop('xyz_objects'), mc.pop('xyz_objects')
    same = xo.shape == xc.shape and np.array_equal(xo, xc)
    lines = [f"# Corners, {d['name']}", '',
             f"Object part of the corner map equal to the objects-only map (same rows, bit by bit): "
             f"{'yes' if same else 'NO'}.", '',
             f"Map: {mc['keyframes']:,} keyframes, {mc['km']:.2f} km of map drive (sum of the keyframe steps); "
             f"merged map objects alone {mo['landmarks']:,} (folder {mo['folder']}); objects plus corners "
             f"{mc['landmarks']:,} = "
             f"{mc['objects']:,} objects + {mc['corners']:,} corners (folder {mc['folder']}).", '',
             '| Frames | Scans | Missing in the cache | Corners per scan: mean / median / p90 / largest | Scans with >= 1 '
             'corner | Objects per scan (median) |', '|---|---|---|---|---|---|']

    def row(label, c):
        ok = c['corners'].notna()
        v = c.loc[ok, 'corners']
        lines.append(f"| {label} | {len(c):,} | {int((~ok).sum())} | {v.mean():.2f} / {v.median():.0f} / "
                     f"{v.quantile(0.9):.0f} / {v.max():.0f} | {int((v > 0).sum()):,} "
                     f"({100 * (v > 0).mean():.1f}%) | "
                     f"{c.loc[ok, 'objects'].median():.0f} |")
    row('map keyframes', cm)
    row('queries, all', cq)
    for s in d['sets']:
        row(f'queries {s}', cq[cq['set'] == s])
    lines += ['', f"Map corners per km: {mc['corners'] / mc['km']:.1f} (merged); keyframe corners per km before the "
              f"merge: {cm['corners'].sum() / mc['km']:.1f}; map objects per km: {mo['landmarks'] / mo['km']:.1f}.", '']
    OUT.mkdir(parents=True, exist_ok=True)
    cm.to_csv(OUT / f'corners_map_{key}.csv')
    cq.to_csv(OUT / f'corners_queries_{key}.csv')
    json.dump(dict(objects=mo, corners=mc), open(OUT / f'map_{key}.json', 'w'), indent=1)
    write(f'corners_{key}.md', '\n'.join(lines))


# ---- result tables -----------------------------------------------------------------------------------------------
def cmd_table(a):
    key = a.args[0]
    d = DATA[key]
    cells = {k: v for k, v in d['cells'].items() if done(v)}
    res = {k: load(v) for k, v in cells.items()}
    ref = next(iter(res.values()))
    qcsv = pd.read_csv(work_root() / 'runs' / cells['tri objects'].split(':')[0] / 'queries.csv').set_index('uid')
    cq = OUT / f'corners_queries_{key}.csv'
    per = qcsv[['sequence', 'lidar_stamp', 'set', 'near_map_m']].copy()
    if cq.exists():
        per = per.join(pd.read_csv(cq).set_index('uid')[['corners', 'objects']])
    for k, r in res.items():
        tag = k.replace(' ', '_')
        per[f'cls_{tag}'] = r['cls'].reindex(per.index)
        per[f'te_{tag}'] = r['te'].reindex(per.index)
        per[f're_{tag}'] = r['re'].reindex(per.index)
    per.to_csv(OUT / f'per_query_{key}.csv')
    lines = [f"# {d['name']}: objects alone against objects plus corners", '',
             'Cells: ' + '; '.join(f'{k} = `{v}`' for k, v in cells.items()) + '.', '',
             '## Counts per query set (found / near / wrong place / refused)', '',
             '| Cell | ' + ' | '.join(f'{s} ({int((ref["set"] == s).sum())})' for s in d['sets']) +
             ' | ' + ('In map' if d['notin'] else 'All sets') + ': found / near / wrong / refused |',
             '|' + '---|' * (len(d['sets']) + 2)]
    for k, r in res.items():
        cs = []
        for s in d['sets']:
            c = r.loc[r['set'] == s, 'cls'].value_counts()
            cs.append(f"{c.get('found', 0)} / {c.get('near', 0)} / {c.get('wrong', 0)} / {c.get('refused', 0)}")
        inm = r[~r['set'].isin(d['notin'])]['cls'].value_counts()
        lines.append(f"| {k} | " + ' | '.join(cs) + f" | {inm.get('found', 0)} / {inm.get('near', 0)} / "
                     f"{inm.get('wrong', 0)} / {inm.get('refused', 0)} |")
    tcells = {k: v for k, v in d['time'].items() if done(v)}
    if tcells:
        lines += ['', '## Engine time and working memory, runs of this study (same day, shared GPU lock, machine '
                  'under load)', '', '| Cell | Run: method | Engine ms median / p90 / largest | Working GPU memory '
                  'median / largest, MB | Candidates (median) |', '|---|---|---|---|---|']
        for k, v in tcells.items():
            r = load(v)
            t = 1000 * r['t_backend_s'].astype(float)
            wm = (r['t_gpu_peak_mb'] - r['t_gpu_resident_mb']).astype(float)
            cand = debug_value(v, r.index, 'candidates')
            lines.append(f"| {k} | `{v}` | {t.median():.2f} / {t.quantile(0.9):.2f} / {t.max():.1f} | "
                         f"{wm.median():.1f} / {wm.max():.1f} | {np.nanmedian(cand):,.0f} |")
    if d['notin']:
        lines += ['', 'Answers to the not-in-map queries (' + ', '.join(d['notin']) + '): ' + '; '.join(
            f"{k} {int((r['set'].isin(d['notin']) & (r['cls'] != 'refused')).sum())}" for k, r in res.items()) + '.']
    lines += ['', '## Gained and lost (found in one cell and not in the other), per set', '',
              '| Pair | ' + ' | '.join(d['sets']) + ' | All: gained / lost / net | Other status changes |',
              '|' + '---|' * (len(d['sets']) + 3)]
    for x, y in PAIRS:
        if x not in res or y not in res:
            continue
        rx, ry = res[x], res[y].reindex(res[x].index)
        fx, fy = rx['cls'] == 'found', ry['cls'] == 'found'
        cs = []
        for s in d['sets']:
            m = rx['set'] == s
            cs.append(f"+{int((m & fy & ~fx).sum())} / -{int((m & fx & ~fy).sum())}")
        g, lo = int((fy & ~fx).sum()), int((fx & ~fy).sum())
        ch = rx['cls'] != ry['cls']
        other = (rx.loc[ch & ~(fx ^ fy), 'cls'] + '>' + ry.loc[ch & ~(fx ^ fy), 'cls']).value_counts()
        moves = (rx.loc[fx ^ fy, 'cls'] + '>' + ry.loc[fx ^ fy, 'cls']).value_counts()
        lines.append(f"| {x} -> {y} | " + ' | '.join(cs) + f" | +{g} / -{lo} / {g - lo:+d} | "
                     + ', '.join(f'{i} {v}' for i, v in moves.items())
                     + ('; ' + ', '.join(f'{i} {v}' for i, v in other.items()) if len(other) else '') + ' |')
    if 'corners' in per:
        lines += ['', '## Gained and lost queries against their corners', '',
                  '| Pair | Gained: corners per query (median, min-max) | Lost: corners (median, min-max) | Changed '
                  'queries with 0 corners |', '|---|---|---|---|']
        for x, y in PAIRS[:2]:
            if x not in res or y not in res:
                continue
            fx = per[f"cls_{x.replace(' ', '_')}"] == 'found'
            fy = per[f"cls_{y.replace(' ', '_')}"] == 'found'
            g, lo = per.loc[fy & ~fx, 'corners'], per.loc[fx & ~fy, 'corners']
            ch = per[f"cls_{x.replace(' ', '_')}"] != per[f"cls_{y.replace(' ', '_')}"]

            def rng(v):
                return f'{v.median():.0f} ({v.min():.0f}-{v.max():.0f})' if len(v) else '-'
            lines.append(f"| {x} -> {y} | {rng(g)} | {rng(lo)} | {int((ch & (per['corners'] == 0)).sum())} of "
                         f"{int(ch.sum())} |")
    if key == 'fw':
        lines += ['', '## Found per band of the distance to the map drive (nearest map keyframe), FC and all sets', '']
        per['band'] = pd.cut(per['near_map_m'], EDGES, labels=LABELS, right=False)
        for scope, mask in (('FC', per['set'] == 'FC'), ('all sets', per['set'].notna())):
            lines += [f'**{scope}**', '', '| Band, m | Queries | ' + ' | '.join(
                f'{c}' for c in res) + ' | tri gained / lost | quad gained / lost |', '|' + '---|' * (len(res) + 4)]
            for b in LABELS:
                mb = mask & (per['band'] == b)
                n = int(mb.sum())
                if not n:
                    continue
                cs = [f"{int((mb & (per[f'cls_{c.replace(chr(32), chr(95))}'] == 'found')).sum())}" for c in res]
                gl = []
                for x, y in PAIRS[:2]:
                    if x in res and y in res:
                        fx = per[f"cls_{x.replace(' ', '_')}"] == 'found'
                        fy = per[f"cls_{y.replace(' ', '_')}"] == 'found'
                        gl.append(f'+{int((mb & fy & ~fx).sum())} / -{int((mb & fx & ~fy).sum())}')
                    else:
                        gl.append('-')
                lines.append(f'| {b} | {n} | ' + ' | '.join(cs) + ' | ' + ' | '.join(gl) + ' |')
            lines.append('')
    write(f'table_{key}.md', '\n'.join(lines) + '\n')


# ---- map bytes on the GPU ------------------------------------------------------------------------------------------
def cmd_bytes(a):
    key = a.args[0]
    cfg = DATA[key]['config']
    rows = []
    for name in ('ours_gpu_tri_comb', 'tri_corners_w1', 'v3_quat_nb_q', 'v3nbq_corners_w1'):
        p = subprocess.run([sys.executable, str(REPO / 'scripts/study/quad_map_bytes.py'), '--child', f'{cfg}:{name}'],
                           capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith('RESULT ')]
        if not line:
            print(p.stdout[-2000:], p.stderr[-4000:])
            continue
        r = json.loads(line[0][7:])
        r.pop('arrays')
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'map_bytes_{key}.csv', index=False)
    lines = ['| Method | Map tuples | Map objects | km | Map on the GPU, MB | MB per km |', '|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['variant']} | {r['tuples']:,} | {r['objects']:,} | {r['km']:.2f} | "
                     f"{r['gpu_bytes'] / 2 ** 20:.1f} | {r['mb_per_km']:.2f} |")
    write(f'map_bytes_{key}.md', '\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['identity', 'stopcheck', 'table', 'corners', 'bytes'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--out')
    a = ap.parse_args()
    {'identity': cmd_identity, 'stopcheck': cmd_stopcheck, 'table': cmd_table, 'corners': cmd_corners,
     'bytes': cmd_bytes}[a.cmd](a)


if __name__ == '__main__':
    main()
