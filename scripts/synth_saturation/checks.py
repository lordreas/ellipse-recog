"""Checks of the saturation study (docs/synth_saturation.md section "Checks"); results to OUT/checks/.

  checks.py identity --R 9 [--tag check]     check 2: streamed table and answers against the stock path
  checks.py zero --R 9 [--tag main]           check 1: zero noise on the smallest map
  checks.py zplane [--tag main]               check 3: z = 0 inputs (map descriptors, answers, vote z)
  checks.py control [--tag main]              check 5: score distribution of the control answers per map
  checks.py forms --R R [--tag main --tag2 x8] table forms f32 and x8: equal answers on one map
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import world as W  # noqa: E402

FIELDS = ('est', 'score', 'lead', 'pick', 'scores', 'best_votes', 'best_count', 'n_groups', 'tuples', 'probes',
          'candidates', 'fits', 'groups', 'g_t', 'g_votes', 'g_count', 'oracle_votes', 'oracle_rank')


def rows(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text().splitlines()]


def cmd_identity(a):
    out = dict(R=a.R)
    la, lb = C.layout_file(C.map_dir(a.R)), C.layout_file(C.map_dir(a.R, 'stock'))
    za, zb = np.load(la), np.load(lb)
    keys = ('mtup', 'orig', 'substart', 'cstart', 'ukeys', 'lo', 'bits', 'M', 'M_full', 'quota', 'quota_mode', 'dim')
    out['layout_equal'] = {k: bool(np.array_equal(za[k], zb[k])) for k in keys}
    out['layout_entries'] = int(za['M'])
    out['levels'] = {}
    da, db = C.OUT / 'runs' / a.tag / f's{a.R:03d}', C.OUT / 'runs' / a.tag / f'stock{a.R:03d}'
    for f in sorted(da.glob('*.jsonl')):
        if not (db / f.name).exists():
            continue
        ra, rb = rows(f), rows(db / f.name)
        diff = [(x['q'], k) for x, y in zip(ra, rb) for k in FIELDS if x.get(k) != y.get(k)]
        out['levels'][f.stem] = dict(queries=len(ra), equal=len(ra) == len(rb) and not diff, first=diff[:5])
    out['all_equal'] = all(out['layout_equal'].values()) and all(v['equal'] for v in out['levels'].values())
    C.write_json(C.OUT / 'checks' / f'identity_R{a.R}.json', out)
    print(json.dumps(out))


def compare_dirs(da: Path, db: Path) -> dict:
    """Every per-query file present in both run folders: rows with any field of FIELDS different."""
    out = {}
    for f in sorted(da.glob('*.jsonl')):
        if not (db / f.name).exists():
            continue
        ra, rb = rows(f), rows(db / f.name)
        diff = [x['q'] for x, y in zip(ra, rb) if any(x.get(k) != y.get(k) for k in FIELDS)]
        out[f.stem] = dict(queries=len(ra), equal=len(ra) == len(rb) and not diff, differ=len(diff), first=diff[:5])
    return out


def cmd_forms(a):
    """Table forms f32 and x8 on one map: every answer, score, pick, group votes and counts equal (all levels and the
    control queries that both runs hold)."""
    lv = compare_dirs(C.OUT / 'runs' / a.tag / f's{a.R:03d}', C.OUT / 'runs' / a.tag2 / f's{a.R:03d}')
    out = dict(world=C.WORLD, R=a.R, runs=[a.tag, a.tag2], levels=lv, files=len(lv),
               queries=sum(v['queries'] for v in lv.values()), differ=sum(v['differ'] for v in lv.values()))
    out['all_equal'] = bool(lv) and out['differ'] == 0 and all(v['equal'] for v in lv.values())
    C.write_json(C.OUT / 'checks' / f'forms_R{a.R}.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'levels'}))


def cmd_zero(a):
    r = rows(C.OUT / 'runs' / a.tag / f's{a.R:03d}' / 's0000.jsonl')
    te = np.array([x['te'] if x['te'] is not None else np.inf for x in r])
    re = np.array([x['re'] if x['re'] is not None else np.inf for x in r])
    found = (te <= 2.0) & (re <= 5.0)
    ov, tu = np.array([x['oracle_votes'] for x in r]), np.array([x.get('tuples', 0) for x in r])
    out = dict(R=a.R, queries=len(r), found=int(found.sum()), te_max_m=float(te[found].max()),
               te_below_1cm=int((te < 0.01).sum()), re_max_deg=float(re[found].max()),
               query_triples_median=float(np.median(tu)), oracle_votes_median=float(np.median(ov)),
               oracle_votes_over_triples_median=float(np.median(ov / np.maximum(tu, 1))),
               oracle_votes_min=int(ov.min()), oracle_rank_max=int(max(x['oracle_rank'] for x in r)),
               not_found=[dict(q=x['q'], te=x['te'], re=x['re'], score=x['score']) for x, f in zip(r, found) if not f])
    out.update(query_triples_in_map(a.R))
    C.write_json(C.OUT / 'checks' / f'zero_R{a.R}.json', out)
    print(json.dumps(out))


def query_triples_in_map(R: int) -> dict:
    """Oracle diagnosis of check 1: the query triples of the query rule (core.tuples.query_pool: the map rule on the
    query landmarks, largest span first, at most query_cap) at zero noise, found among the map triples before and after
    the selection (ids by position through the true pose)."""
    from scipy.spatial import cKDTree
    from ellipse_recog.core.tuples import map_tuples, query_pool
    from ellipse_recog.methods.ours_engine import engine_cache_path  # noqa: F401
    ecfg, _ = C.ecfg_sel()
    xm = np.load(C.map_dir(R) / 'landmarks.npz')['xyz']
    full, _ = map_tuples(xm, None, ecfg)
    sel = np.load(C.cache_path(C.map_dir(R, 'stock')))['tuples'] if C.cache_path(C.map_dir(R, 'stock')).exists() else None
    B = np.int64(len(xm))
    key = lambda t: (lambda s: (s[:, 0] * B + s[:, 1]) * B + s[:, 2])(np.sort(np.asarray(t, np.int64), axis=1))  # noqa
    kf = np.sort(key(full))
    ks = np.sort(key(sel)) if sel is not None else None
    tree = cKDTree(xm[:, :2])
    Q = np.load(C.WOUT / 'world' / 'queries_map.npz')
    share_full, share_sel, n_tri = [], [], []
    for k in range(len(Q['yaw'])):
        x = W.query_landmarks(Q, k, 0.0)
        T = W.truth(Q, k)
        d, ids = tree.query((x @ T[:3, :3].T + T[:3, 3])[:, :2])
        assert d.max() < 1e-6
        qp = query_pool(x, ecfg)
        qk = key(ids[qp])
        n_tri.append(len(qp))
        share_full.append(np.isin(qk, kf).mean())
        if ks is not None:
            share_sel.append(np.isin(qk, ks).mean())
    return dict(query_pool_median=float(np.median(n_tri)), query_triples_in_map_median=float(np.median(share_full)),
                query_triples_in_selected_median=float(np.median(share_sel)) if share_sel else None)


def cmd_zplane(a):
    """Check 3. Plane world: z = 0 inputs (map descriptors, answers, vote z). World with heights: no NaN, and the dz
    entries of the map descriptors are the height differences of their landmarks (build.json z_dz_mismatch, counted in
    selection pass 1 over every map triple)."""
    if C.WORLD != 'plane':
        return zheights(a)
    out = dict(maps={})
    for d in sorted((C.OUT / 'runs' / a.tag).glob('s[0-9]*')):
        R = int(d.name[1:])
        b = json.loads((C.map_dir(R).parent / 'build.json').read_text()) if (C.map_dir(R).parent / 'build.json').exists() \
            else {}
        nan = zest = zv = n = 0
        for f in d.glob('*.jsonl'):
            for x in rows(f):
                n += 1
                nan += bool(x['nan'])
                if x['est'] is not None:
                    zest = max(zest, abs(x['est'][11]))
                if x.get('vote_z_max') is not None:
                    zv = max(zv, x['vote_z_max'])
        out['maps'][R] = dict(answers=n, nan_answers=nan, est_z_abs_max=zest, group_z_abs_max=zv,
                              map_descriptor_dz_nonzero=b.get('z_dz_nonzero'), map_descriptor_nan=b.get('z_nan'),
                              map_landmark_z_nonzero=b.get('z_x_nonzero'))
    Q = np.load(C.WOUT / 'world' / 'queries_map.npz')
    out['query_z_nonzero'] = int(np.count_nonzero(Q['x'][:, 2]))
    out['query_nan'] = int(np.count_nonzero(~np.isfinite(Q['x'])) + np.count_nonzero(~np.isfinite(Q['e'])))
    C.write_json(C.OUT / 'checks' / 'zplane.json', out)
    print(json.dumps(out))


def zheights(a):
    out = dict(world=C.WORLD, maps={})
    for d in sorted((C.OUT / 'runs' / a.tag).glob('s[0-9]*')):
        R = int(d.name[1:])
        bf = C.map_dir(R).parent / 'build.json'
        b = json.loads(bf.read_text()) if bf.exists() else {}
        nan = n = 0
        zmin, zmax = np.inf, -np.inf
        for f in d.glob('*.jsonl'):
            for x in rows(f):
                n += 1
                nan += bool(x['nan'])
                if x['est'] is not None:
                    zmin, zmax = min(zmin, x['est'][11]), max(zmax, x['est'][11])
        out['maps'][R] = dict(answers=n, nan_answers=nan, est_z_min=zmin, est_z_max=zmax,
                              map_triples=b.get('map_triples'), map_descriptor_nan=b.get('z_nan'),
                              map_descriptor_dz_mismatch=b.get('z_dz_mismatch'),
                              map_descriptor_dz_nonzero=b.get('z_dz_nonzero'), map_landmark_z_nonzero=b.get('z_x_nonzero'))
    for kind in ('map', 'control'):
        Q = np.load(C.WOUT / 'world' / f'queries_{kind}.npz')
        out[f'query_{kind}_nan'] = int(np.count_nonzero(~np.isfinite(Q['x'])) + np.count_nonzero(~np.isfinite(Q['e'])))
        out[f'query_{kind}_z_min'], out[f'query_{kind}_z_max'] = float(Q['x'][:, 2].min()), float(Q['x'][:, 2].max())
        out[f'query_{kind}_noise_axes'] = int(Q['e'].shape[1])
    out['all_ok'] = bool(all(v['nan_answers'] == 0 and v['map_descriptor_nan'] == 0 and
                             v['map_descriptor_dz_mismatch'] == 0 for v in out['maps'].values())
                         and out['query_map_nan'] == 0 and out['query_control_nan'] == 0)
    C.write_json(C.OUT / 'checks' / 'zheights.json', out)
    print(json.dumps(out))


def cmd_control(a):
    out = {}
    for d in sorted((C.OUT / 'runs' / a.tag).glob('s[0-9]*')):
        f = d / 'control.jsonl'
        if not f.exists():
            continue
        s = np.array([x['score'] if x['score'] is not None else -np.inf for x in rows(f)])
        s = s[np.isfinite(s)]
        out[int(d.name[1:])] = dict(answers=len(s), max=float(s.max()), q99=float(np.quantile(s, .99)),
                                    q90=float(np.quantile(s, .9)), median=float(np.median(s)), min=float(s.min()),
                                    hist=np.histogram(s, bins=np.arange(-5, 41, 1.0))[0].tolist())
    C.write_json(C.OUT / 'checks' / 'control_scores.json', out)
    print(json.dumps({k: {kk: v[kk] for kk in ('answers', 'max', 'q99', 'median')} for k, v in out.items()}))


def cmd_repeat(a):
    """The pilot runs against the main runs at the levels both hold (same maps, same queries): equal answers."""
    out = {}
    for d in sorted((C.OUT / 'runs' / 'pilot').glob('s[0-9]*')):
        m = C.OUT / 'runs' / 'main' / d.name
        for f in sorted(d.glob('*.jsonl')):
            if (m / f.name).exists():
                ra, rb = rows(f), rows(m / f.name)
                diff = [x['q'] for x, y in zip(ra, rb) if any(x.get(k) != y.get(k) for k in FIELDS)]
                out[f'{d.name}/{f.stem}'] = dict(queries=len(ra), differ=len(diff))
    res = dict(levels=len(out), queries=sum(v['queries'] for v in out.values()),
               differ=sum(v['differ'] for v in out.values()), per_level=out)
    C.write_json(C.OUT / 'checks' / 'repeat_pilot_main.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_level'}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['identity', 'zero', 'zplane', 'control', 'repeat', 'forms'])
    ap.add_argument('--R', type=int, default=W.R_LIST[0])
    ap.add_argument('--tag', default='main')
    ap.add_argument('--tag2', default='x8')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
