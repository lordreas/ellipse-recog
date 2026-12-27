"""Tables of the HeLiPR held-out test (docs/proof/heldout_protocol.md, version 1, section 7), from the rows that
scripts/proof/heldout_chain.sh writes, and the truth. Evaluation only: reads the ground truth; no method is run.

  heldout_eval.py plan                        the list of every expected row file (methods x parts own / control /
                                              other, with the frames of each) -> helipr_xs/expected_rows.json;
                                              written by the chain before any method runs
  heldout_eval.py gate [--set S] [--runs DIR] refuses (exit 2) if any planned row file of any method is missing,
                                              empty, short (frames against the plan), holds frames outside the plan or
                                              error rows; nothing is scored, no answer is read
  heldout_eval.py all                         HeLiPR Town01 -> Town02 (after every row is written; protocol 8): runs
                                              the gate first and refuses on any fault, on a dirty frozen tree, on a
                                              SHA-256 mismatch of docs/proof/heldout_frozen.sha256, without the
                                              session-check truth or the truth-mode record. Writes new files only,
                                              named by commit and time (never overwrites): docs/proof/
                                              heldout_result_<commit>_<time>.md, helipr_xs/eval/result_<commit>_<time>
                                              .json, rows_*; their SHA-256 appended to helipr_xs/eval/results.sha256
  heldout_eval.py all --set sejong [--odo A|stored]
                                              the same code on the stored MulRan Sejong01 -> Sejong02 rows (check of
                                              the evaluator against the stored numbers of the documents) ->
                                              data/work/demos/proof/heldout_eval_sejong/

Only the inputs differ between the two sets (SETS below). HeLiPR: the rows of xs.py and of the baseline runners under
helipr_xs/runs (own Town02 queries on the Town01 map, control Town02 queries on the MulRan DCC01 map, other-place
control: every 10th MulRan DCC02 query on the Town01 map); ours carries lm_obj, ours_ufa runs with repair A.
Sejong: the stored rows under mulran_xs/runs; ours single scan takes lm_obj from the stored re-run
(final_f/q/sejong_ours_uf.jsonl, as ff_table.car_set), ours accumulated with --odo A takes the engine outputs of the
stored repair-A run (final_f/q/sejong_ours_ufa_all_odoA*.jsonl, as ff_table.odoa_sejong).

Every rule is imported, not copied:
  pose errors, positives          lidar_benchmarks/xs_eval.score_rows
  decision of ours (S, G; F)      lidar_benchmarks/map_null.decide_rows (modes and minimum views of final_f/ff.MODE_OF)
  baseline thresholds             the Sejong rule (protocol 6.2): mulran_xs/thresholds.json, accept if score > value
  forms (a) / (b) / (c), R100     imlpr/eval.forms (map_null.test_table, u_test_eval.r100)
  recall at 100 / 99.9 / 99 %     paper_tables/tables.r_at_precision (also with near counted as false)
  classes, Clopper-Pearson        paper_tables/tables.classes, cp_upper
  corrected truth                 proof/truth_score (rot_deg, cls; its score() run on these rows as a check)
  block bootstrap, verdicts       proof/intervals_and_negatives (weights, interval, verdict_ci, verdict_2pct, SEED, B,
                                  CELL; place = 50 m cell of the true position in the area of the query sequence)
  fall-off bands, labels          proof/falloff_f (BANDS, band, labels)
  direction                       the Road Trip rule (farm_check/rt.eval_row): heading of the truth against the heading
                                  of the nearest map keyframe (2 m keyframes, horizontal distance), same if < 90 deg
Points the protocol leaves open are marked OPEN in the code and listed in the result file (section "Open points").
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ('scripts/lidar_benchmarks', 'scripts/kitti_baselines', 'scripts/baseline_scale', 'src'):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
import data as Dm  # noqa: E402
import map_null as MN  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402


def _mod(name, rel):
    """Import a script by path under its own name (several scripts share a file name: tables.py, rows.py, eval.py)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


PT = _mod('pt_tables', 'scripts/paper_tables/tables.py')
IE = _mod('imlpr_eval', 'scripts/imlpr/eval.py')
IN = _mod('intervals_and_negatives', 'scripts/proof/intervals_and_negatives.py')
TS = _mod('truth_score', 'scripts/proof/truth_score.py')
FO = _mod('falloff_f', 'scripts/proof/falloff_f.py')
FF = _mod('ff', 'scripts/final_f/ff.py')

DEM = ROOT / 'data' / 'work' / 'demos'
THRESHOLDS = Dm.OUT / 'mulran_xs' / 'thresholds.json'          # the Sejong rule: MulRan across-session values
FQ = DEM / 'final_f' / 'q'
OURS = {   # row -> (raw method, two-test or F); mode and minimum views of ff.MODE_OF
    'ours_uf': ('ours_uf', False), 'ours_uf3': ('ours_uf', True),
    'ours_ufa': ('ours_ufa', False), 'ours_ufa3': ('ours_ufa', True)}
BASES = ('bevplace', 'bevplace_same', 'egonn', 'egonn_same', 'imlpr', 'unilgl', 'unilgl_j10', 'sc', 'sc_same', 'std',
         'btc', 'segmap_native', 'segmap_same', 'segmap_j10', 'mapclosures_native', 'mapclosures_same')
NAME = {'ours_uf': 'Ours, single scan, two tests', 'ours_uf3': 'Ours, single scan, with F',
        'ours_ufa': 'Ours, accumulated (repair A), two tests', 'ours_ufa3': 'Ours, accumulated (repair A), with F',
        'bevplace': 'BEVPlace++', 'bevplace_same': 'BEVPlace++, same data', 'egonn': 'EgoNN',
        'egonn_same': 'EgoNN, same data', 'imlpr': 'ImLPR', 'unilgl': 'UniLGL', 'unilgl_j10': 'UniLGL, 10 scans',
        'sc': 'Scan Context', 'sc_same': 'Scan Context, same data', 'std': 'STD', 'btc': 'BTC',
        'segmap_native': 'SegMap native', 'segmap_same': 'SegMap, same data', 'segmap_j10': 'SegMap, 10 scans',
        'mapclosures_native': 'MapClosures native', 'mapclosures_same': 'MapClosures, same data'}
OUT_OF_MAP = {'single': 50.0, 'accumulated': 120.0}             # protocol 3 (car rule; numbers.md 1.8)
# OPEN (protocol 7 names R100 per row, but no sweep score for the F rows): the F row is swept with the two-test score
# min(S, G) on the queries that F accepts; a query refused by F has no score (never answers at any threshold).
SETS = {
    'helipr': dict(data='helipr', map='Town01', q='Town02', other='DCC02', other_tag='_ctlTown01',
                   ctl_data='mulran', ctl_key='ours_u_DCC01', set_index=6,      # OPEN: generator key of the bootstrap
                   out=Dm.OUT / 'helipr_xs' / 'eval', md=ROOT / 'docs' / 'proof' / 'heldout_result.md',
                   truth=Dm.OUT / 'helipr_xs' / 'truth_fix' / 'truth' / 'Town02.parquet',
                   out_of_map_json=Dm.OUT / 'helipr_xs' / 'out_of_map.json',
                   loader=Dm.OUT / 'helipr_xs' / 'loader_check', record=Dm.OUT / 'helipr_xs' / 'run_record.txt',
                   map_dir=Dm.OUT / 'helipr_xs' / 'maps' / 'ours_u' / 'ours_u_Town01'),
    'sejong': dict(data='mulran', map='Sejong01', q='Sejong02', other='DCC02', other_tag='_ctlSejong01',
                   ctl_data='mulran', ctl_key='ours_u_DCC01', set_index=IN.SETS.index('sejong'),
                   out=DEM / 'proof' / 'heldout_eval_sejong', md=None,
                   truth=TS.T9 / 'truth' / 'Sejong02.parquet', out_of_map_json=None, loader=None, record=None,
                   map_dir=Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / 'ours_u_Sejong01'),
}


FROZEN_LIST = ROOT / 'scripts' / 'proof' / 'heldout_frozen_paths.txt'      # the chain's frozen paths (one place)
FROZEN_SHA = ROOT / 'docs' / 'proof' / 'heldout_frozen.sha256'            # files the run depends on, not in git
RUNS_OVERRIDE = {}                                                      # gate test: another runs folder


def runs_root(S):
    return RUNS_OVERRIDE.get('root') or X.out_root(S['data'])


def parts_of(S):
    """(part, sequence, kind, tag) of every row file of a method."""
    return (('own', S['q'], 'own', ''), ('control', S['q'], 'control', ''), ('other', S['other'], 'own', S['other_tag']))


def expected_rows(S):
    """Expected frames per part (the query rules of xs.py: one per 1 m; control every 10th; other place every 10th),
    the same for every method; from positions only (no label)."""
    D = Dm.dataset(S['data'])
    own = np.asarray(D.sampled(S['q']), int)
    other = np.asarray(D.sampled(S['other']), int)[::10]
    fr = {'own': own.tolist(), 'control': own[::10].tolist(), 'other': other.tolist()}
    return dict(set=S['data'], map=S['map'], q=S['q'], other=S['other'], other_tag=S['other_tag'],
                methods=list(('ours_uf', 'ours_ufa') + BASES), frames=fr, counts={k: len(v) for k, v in fr.items()})


def plan_file(S):
    return Dm.OUT / 'helipr_xs' / 'expected_rows.json' if S is SETS['helipr'] else S['out'] / 'expected_rows.json'


def error_rows(df):
    n = 0
    if 'status' in df:
        n += int(df['status'].astype(str).str.startswith('error').sum())
    if 'error' in df:
        e = df['error']
        n += int((e.notna() & (e.astype(str).str.len() > 0) & ~df.get('status', pd.Series('', index=df.index))
                  .astype(str).str.startswith('error')).sum())
    return n


def gate(S, plan=None):
    """Every planned row file of every method: present, not empty, exactly the planned frames, no error row. Returns
    the list of faults (empty: pass) and a per-file table; reads frame numbers and status fields only."""
    want = expected_rows(S)
    if plan is not None and (plan['frames'] != want['frames'] or plan['methods'] != want['methods']):
        return ['the stored plan differs from the plan computed now'], []
    root = runs_root(S)
    faults, table = [], []
    for m in want['methods']:
        for part, seq, kind, tag in parts_of(S):
            exp = want['frames'][part]
            name = f'{m}/{seq}_{kind}{tag}'
            try:
                df = read_part(root, m, seq, kind, tag)
            except FileNotFoundError as e:
                faults.append(f'{name}: {e}')
                table.append(dict(file=name, status='chunks incomplete'))
                continue
            except (ValueError, json.JSONDecodeError) as e:
                faults.append(f'{name}: unreadable ({e})')
                table.append(dict(file=name, status='unreadable'))
                continue
            if df is None:
                fs = list((root / 'runs' / m).glob(f'{seq}_{kind}{tag}*.jsonl')) if (root / 'runs' / m).exists() else []
                st = 'empty' if fs else 'missing'
                faults.append(f'{name}: {st}')
                table.append(dict(file=name, status=st, rows=0, expected=len(exp)))
                continue
            got = df['frame'].astype(int).to_numpy() if 'frame' in df else np.zeros(0, int)
            dup = int(len(got) - len(np.unique(got)))
            miss = int(len(set(exp) - set(got.tolist())))
            extra = int(len(set(got.tolist()) - set(exp)))
            err = error_rows(df)
            st = 'ok'
            if miss or extra or dup or err:
                st = f'missing {miss}, extra {extra}, repeated {dup}, error rows {err}'
                faults.append(f'{name}: {st} ({len(got)} rows, {len(exp)} planned)')
            table.append(dict(file=name, status=st, rows=int(len(got)), expected=len(exp)))
    return faults, table


def frozen_paths():
    return [ln.split('#')[0].strip() for ln in FROZEN_LIST.read_text().splitlines() if ln.split('#')[0].strip()]


def git_state():
    import subprocess
    run_ = lambda *c: subprocess.run(['git', '-C', str(ROOT), *c], capture_output=True, text=True, check=True).stdout  # noqa: E731
    paths = frozen_paths()
    dirty = run_('status', '--porcelain', '--', *paths).strip()
    return run_('rev-parse', 'HEAD').strip(), dirty


def frozen_sha_faults():
    import hashlib
    bad = []
    for ln in FROZEN_SHA.read_text().splitlines():
        if not ln.strip() or ln.startswith('#'):
            continue
        h, f = ln.split(None, 1)
        f = f.strip().lstrip('*')
        try:
            if hashlib.sha256(Path(f).read_bytes()).hexdigest() != h:
                bad.append(f'{f}: SHA-256 differs')
        except OSError as e:
            bad.append(f'{f}: {e}')
    return bad


def cmd_plan(a):
    S = SETS[a.set]
    f = plan_file(S)
    want = expected_rows(S)
    if f.exists():
        old = json.loads(f.read_text())
        if old['frames'] != want['frames'] or old['methods'] != want['methods']:
            raise SystemExit(f'{f} exists and differs from the plan computed now')
        print(f, 'exists, equal')
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(want) + '\n')
    print(f, json.dumps(want['counts']), len(want['methods']), 'methods')


def cmd_gate(a):
    S = SETS[a.set]
    if a.runs:
        RUNS_OVERRIDE['root'] = Path(a.runs)
    f = plan_file(S)
    plan = json.loads(f.read_text()) if f.exists() else None
    if S is SETS['helipr'] and plan is None:
        print(f'REFUSED: no plan {f} (heldout_eval.py plan runs before any method)', flush=True)
        raise SystemExit(2)
    faults, table = gate(S, plan)
    for r in table:
        print(f"{r['file']}: {r['status']}" + (f" ({r.get('rows')} of {r.get('expected')})" if 'rows' in r else ''))
    if faults:
        print(f'REFUSED: {len(faults)} faults', flush=True)
        for x in faults:
            print('  ' + x)
        raise SystemExit(2)
    print('gate passed:', len(table), 'row files', flush=True)


# ---- rows ------------------------------------------------------------------------------------------------------------
def read_part(root, m, seq, kind, tag=''):
    """Raw rows of one run file: <seq>_<kind><tag>.jsonl, else its chunks _c<i>of<n> (all n must exist)."""
    base = root / 'runs' / m
    f = base / f'{seq}_{kind}{tag}.jsonl'
    if f.exists():
        files = [f]
    else:
        files = sorted(base.glob(f'{seq}_{kind}{tag}_c*of*.jsonl'))
        if not files:
            return None
        n = int(files[0].stem.rsplit('of', 1)[1])
        want = {f'{seq}_{kind}{tag}_c{i}of{n}.jsonl' for i in range(n)}
        if {x.name for x in files} != want:
            raise FileNotFoundError(f'{base}: chunks of {seq}_{kind}{tag} incomplete ({len(files)} of {n})')
    rows = [json.loads(x) for g in files for x in g.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows) if rows else None


def sejong_inputs(m, part, df, odo):
    """Sejong check only: the stored re-runs that carry what the stored rows lack (see the module text)."""
    if m == 'ours_uf':
        q = [json.loads(x) for x in (FQ / 'sejong_ours_uf.jsonl').read_text().splitlines() if x.strip()]
        obj = {}
        for r in q:
            obj.setdefault((str(r['seq']), int(r['frame']), bool(r['own'])), r.get('lm_obj'))
        own = part == 'own'
        df['lm_obj'] = [obj.get((str(s), int(f), own)) for s, f in zip(df['seq'], df['frame'])]
    elif m == 'ours_ufa' and odo == 'A':
        q = [json.loads(x) for f in sorted(FQ.glob('sejong_ours_ufa_all_odoA*.jsonl')) for x in f.read_text().splitlines()
             if x.strip()]
        if any(r['odo'] != 'A' for r in q):
            raise ValueError('rows with another odometry in the A files')
        new = {}
        for r in q:
            new.setdefault((str(r['seq']), int(r['frame']), bool(r['own'])), r)
        own = part == 'own'
        keys = [(str(s), int(f), own) for s, f in zip(df['seq'], df['frame'])]
        hit = np.array([k in new for k in keys], bool)
        for c in ('est', 'lm_score', 'lm_pick', 'lm_margin', 'lm_obj'):
            df[c] = [new[k].get(c) if h else None for k, h in zip(keys, hit)]
        df.attrs['not_run'] = int((~hit).sum())          # not run with repair A: refused (as final_design_f.md 8)
    elif m == 'ours_ufa':
        q = [json.loads(x) for x in (FQ / 'sejong_ours_ufa.jsonl').read_text().splitlines() if x.strip()]
        obj = {}
        for r in q:
            obj.setdefault((str(r['seq']), int(r['frame']), bool(r['own'])), r.get('lm_obj'))
        own = part == 'own'
        df['lm_obj'] = [obj.get((str(s), int(f), own)) for s, f in zip(df['seq'], df['frame'])]
    return df


def method_rows(S, m, odo):
    """Scored rows of one raw method: parts own / control / other with te, re, est, acc, sc (ours: s, g and the
    decision is made later per row kind). None if the method has no own rows."""
    D = Dm.dataset(S['data'])
    root = runs_root(S)
    parts = []
    for part, seq, kind, tag in parts_of(S):
        df = read_part(root, m, seq, kind, tag)
        if df is None:
            if part == 'own':
                return None
            continue
        if S is SETS['sejong'] and m in ('ours_uf', 'ours_ufa'):
            df = sejong_inputs(m, part, df, odo)
        if m == 'ours_ufa' and S is SETS['helipr'] and 'odo' in df and (df['odo'] != 'A').any():
            raise ValueError('HeLiPR accumulated rows not run with repair A')
        d = XE.score_rows(D, df)
        d['part'] = part
        d['own'] = part == 'own'
        if m in ('ours_uf', 'ours_ufa'):
            d['mdata'] = S['ctl_data'] if part == 'control' else S['data']
            d['mkey'] = S['ctl_key'] if part == 'control' else f"ours_u_{S['map']}"
        else:
            thr = json.loads(THRESHOLDS.read_text())[m]['threshold']          # Sejong rule (protocol 6.2)
            d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > thr)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d['seq'] = d['seq'].astype(str)
    d['frame'] = d['frame'].astype(int)
    d['R'] = 5.0
    d['pos'] = d['own'] & d.get('pos5', pd.Series(False, index=d.index)).fillna(False).astype(bool)
    d['est'] = [None if e is None or (isinstance(e, float) and np.isnan(e)) else list(np.asarray(e, float).ravel())
                for e in d['est']]
    return d


def decide_ours(d, row):
    """The decision of a row of ours on the scored rows: map_null.decide_rows per map data set, mode / minimum views
    of ff.MODE_OF (single: final 20 / f3; accumulated: final_accrw 100 / f3_accrw)."""
    meth, third = OURS[row]
    mode, mv, fmode = FF.MODE_OF[meth]
    d = d.copy()
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    out = []
    try:
        MN.set_mode(fmode if third else mode)
        for data, g in d.groupby('mdata', sort=False):
            out.append(MN.decide_rows(g.copy(), data, mv, third))
    finally:
        MN.set_mode('')
    r = pd.concat(out).sort_index()
    if third:
        r['sc'] = np.where(r['acc'].to_numpy(bool), r['sc'].to_numpy(float), -np.inf)      # OPEN, see R100 note above
    return r


def add_geometry(S, d):
    """Distances and direction of the own queries from the stored truth: dmin (nearest map entry, 1 m, as
    overlap.py / the fall-off of falloff_f), d_kf (nearest 2 m map keyframe, out-of-map rule of protocol 3),
    direction (Road Trip rule), place cell (intervals_and_negatives), true x, y."""
    from scipy.spatial import cKDTree
    D = Dm.dataset(S['data'])
    PM = D.poses(S['map'])
    ent = D.sampled(S['map'])
    kf = Dm.keyframes(PM, np.arange(D.n(S['map'])), 2.0)
    own = d['own'].to_numpy(bool)
    P = D.poses(S['q'])
    q = P[d.loc[own, 'frame'].to_numpy(int)]
    for c in ('dmin', 'd_kf', 'x', 'y'):
        d[c] = np.nan
    d['direction'] = None
    d['cell'] = None
    d.loc[own, 'dmin'] = cKDTree(PM[ent, :3, 3]).query(q[:, :3, 3])[0]
    d.loc[own, 'd_kf'] = cKDTree(PM[kf, :3, 3]).query(q[:, :3, 3])[0]
    _, k = cKDTree(PM[kf, :2, 3]).query(q[:, :2, 3])
    yaw = lambda T: np.arctan2(T[..., 1, 0], T[..., 0, 0])           # noqa: E731
    dy = np.degrees(np.abs((yaw(q) - yaw(PM[kf][k]) + np.pi) % (2 * np.pi) - np.pi))
    d.loc[own, 'direction'] = np.where(dy < 90.0, 'same', 'opposite')
    d.loc[own, 'x'], d.loc[own, 'y'] = q[:, 0, 3], q[:, 1, 3]
    area = S['q'].rstrip('0123456789')                                    # MulRan / HeLiPR: one area per place
    cx = pd.Series(np.floor(q[:, 0, 3] / IN.CELL).astype(int)).astype(str)
    cy = pd.Series(np.floor(q[:, 1, 3] / IN.CELL).astype(int)).astype(str)
    d.loc[own, 'cell'] = (area + '_' + cx + '_' + cy).to_numpy()
    return d


def corrected(d, T):
    """The same rows against the corrected truth: own answered queries with status ok take te / re against W
    (truth_score.rot_deg, the rule of truth_score.score); every other row keeps the stored truth."""
    if T is None:
        return None
    t = T.set_index('frame')
    ok = set(t.index[t['status'] == 'ok'])
    d = d.copy()
    te, re_ = d['te'].to_numpy(float).copy(), d['re'].to_numpy(float).copy()
    has = np.zeros(len(d), bool)
    for i, (own, fr, e) in enumerate(zip(d['own'], d['frame'], d['est'])):
        if own and e is not None and fr in ok:
            W = np.asarray(t.at[fr, 'W']).reshape(4, 4)
            E = np.asarray(e, float).reshape(4, 4)
            te[i] = np.linalg.norm(E[:3, 3] - W[:3, 3])
            re_[i] = TS.rot_deg(W[:3, :3].T @ E[:3, :3])
            has[i] = True
    d['te'], d['re'], d['has_co'] = te, re_, has
    return d


def all_rows(S, odo):
    raw = {}
    for m in ('ours_uf', 'ours_ufa') + BASES:
        try:
            r = method_rows(S, m, odo)
        except FileNotFoundError as e:
            print(m, 'incomplete:', e, flush=True)
            r = None
        if r is not None:
            raw[m] = r
    R = {}
    for row, (meth, _) in OURS.items():
        if meth in raw:
            R[row] = decide_ours(raw[meth], row)
    for b in BASES:
        if b in raw:
            R[b] = raw[b]
    missing = [m for m in tuple(OURS) + BASES if m not in R]
    keep = ['part', 'own', 'seq', 'frame', 'te', 're', 'est', 'acc', 'sc', 'pos', 'R', 'wall_s', 'S', 'G', 'O', 'F']
    for k in R:
        R[k] = add_geometry(S, R[k][[c for c in keep if c in R[k]]].reset_index(drop=True))
    return R, missing


# ---- tables ----------------------------------------------------------------------------------------------------------
def main_counts(d, near_false_rates=True):
    own, found, near, wrong, ctl = PT.classes(d)
    acc = d['acc'].to_numpy(bool)
    part = d['part'].to_numpy()
    ctl1, ctl2 = ctl & (part == 'control'), ctl & (part == 'other')
    f = IE.forms(d)
    r = dict(queries=int(own.sum()), found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()),
             refused=int((own & ~acc).sum()),
             control=int(ctl1.sum()), control_queries=int((part == 'control').sum()),
             other=int(ctl2.sum()), other_queries=int((part == 'other').sum()))
    r['false'] = r['wrong'] + r['control'] + r['other']
    r['false_near'] = r['false'] + r['near']
    for line, lim in OUT_OF_MAP.items():
        om = own & (d['d_kf'].to_numpy(float) > lim)
        r[f'out_{line}'] = dict(queries=int(om.sum()), answers=int((om & acc).sum()),
                                found=int((om & found).sum()), near=int((om & near).sum()), wrong=int((om & wrong).sum()))
    r['form_a'], r['form_b'], r['form_c'] = f['a'], f['b'], f['c']
    r['r100_a'], r['r100_b'], r['r100_c'] = f['r100_a'], f['r100_b'], f['r100_c']
    r['rp'] = {str(k): v for k, v in PT.r_at_precision(d).items()}
    r['rp_near'] = {str(k): v for k, v in PT.r_at_precision(d, near_false=True).items()}
    n_all, ans = len(d), int(acc.sum())
    r['cp'] = dict(n=n_all, answers=ans, k=r['false'], uq=PT.cp_upper(r['false'], n_all),
                   ua=PT.cp_upper(r['false'], ans), k_near=r['false_near'],
                   uq_near=PT.cp_upper(r['false_near'], n_all), ua_near=PT.cp_upper(r['false_near'], ans))
    rev = own & (d['dmin'].to_numpy(float) <= 5.0)
    r['revisit'] = dict(n=int(rev.sum()), found=int((found & rev).sum()))
    fe = PT.pose_err(d)
    r['pose_error'] = fe
    return r


def by_direction(d):
    out = {}
    for dr in ('same', 'opposite'):
        sel = (~d['own'].to_numpy(bool)) | (d['direction'].to_numpy() == dr)
        g = d[sel].reset_index(drop=True)
        own, found, near, wrong, _ = PT.classes(g)
        acc = g['acc'].to_numpy(bool)
        rev = own & (g['dmin'].to_numpy(float) <= 5.0)
        out[dr] = dict(queries=int(own.sum()), found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()),
                       refused=int((own & ~acc).sum()), revisit=int(rev.sum()), revisit_found=int((found & rev).sum()))
    return out


def falloff(d):
    own = d['own'].to_numpy(bool)
    g = d[own]
    lab = FO.labels(g['te'].to_numpy(float), g['re'].to_numpy(float), g['acc'].to_numpy(bool))
    bd = FO.band(g['dmin'].to_numpy(float))
    out = {}
    for dr in ('all', 'same', 'opposite'):
        sel = np.ones(len(g), bool) if dr == 'all' else (g['direction'].to_numpy() == dr)
        out[dr] = {b: {k: int(((lab == k) & (bd == b) & sel).sum()) for k in ('found', 'near', 'wrong', 'refused')}
                   for _, _, b in FO.BANDS}
    return out


def found_mask(d):
    return d['acc'].to_numpy(bool) & (d['te'].to_numpy(float) <= 2.0) & (d['re'].to_numpy(float) <= 5.0)


def intervals(S, R, keys):
    """Block bootstrap by places (intervals_and_negatives: weights / interval / verdicts, its seed and resamples);
    found counts of every row and paired differences ours - baseline on the baseline's queries; total and per
    direction."""
    plc = pd.factorize(keys['cell'])[0]
    idx = {(q, f): i for i, (q, f) in enumerate(zip(keys['seq'], keys['frame']))}
    W = IN.weights(int(plc.max()) + 1, (S['set_index'], 1))               # place blocks: key (set, 1) as a3car
    dirs = keys['direction'].to_numpy()
    res = dict(seed=IN.SEED, B=IN.B, cell=IN.CELL, places=int(plc.max()) + 1, key=[S['set_index'], 1], rows={},
               pairs=[])
    F = {}
    for m, d in R.items():
        o = d[d['own']]
        ii = np.array([idx[(q, f)] for q, f in zip(o['seq'], o['frame'])])
        v = found_mask(o)
        F[m] = (o[['seq', 'frame']].assign(found=v), ii)
        res['rows'][m] = {dr: dict(n=int(sel.sum()), found=int((v & sel).sum()),
                                   place=IN.interval(W, plc[ii], v & sel))
                          for dr, sel in (('all', np.ones(len(o), bool)), ('same', dirs[ii] == 'same'),
                                          ('opposite', dirs[ii] == 'opposite'))}
    for b in BASES:
        if b not in F:
            continue
        db, ii = F[b]
        for m in OURS:
            if m not in F:
                continue
            do = db[['seq', 'frame']].merge(F[m][0], on=['seq', 'frame'], how='left', validate='1:1')
            fo = do['found'].fillna(False).to_numpy(bool)
            fb = db['found'].to_numpy(bool)
            for dr, sel in (('all', np.ones(len(db), bool)), ('same', dirs[ii] == 'same'),
                            ('opposite', dirs[ii] == 'opposite')):
                dv = (fo & sel).astype(float) - (fb & sel).astype(float)
                lo, hi = IN.interval(W, plc[ii], dv)
                diff, n = int(dv.sum()), int(sel.sum())
                res['pairs'].append(dict(base=b, ours=m, direction=dr, n=n, ours_found=int((fo & sel).sum()),
                                         base_found=int((fb & sel).sum()), diff=diff, place=[lo, hi],
                                         v2=IN.verdict_2pct(diff, n), v_place=IN.verdict_ci(lo, hi)))
    return res


def car_bounds():
    """The bounds the protocol fixes (section 7, last item): the upper 95 % ends of the car lines of
    intervals_and_negatives a5 (control, outside the map; single and accumulated) and the range of the found share of
    the six car sets (two tests: paper_tables/tables.json; with F: final_f car.json; repair A: final_f odoa.json)."""
    a5 = {r['line']: r for r in json.loads((DEM / 'proof' / 'intervals_neg' / 'a5.json').read_text())['lines']}
    pt = json.loads((DEM / 'paper_tables' / 'tables.json').read_text())['counts']
    car = json.loads((DEM / 'final_f' / 'tables' / 'car.json').read_text())
    odo = json.loads((DEM / 'final_f' / 'tables' / 'odoa.json').read_text())
    lines = {'single': {'control': a5['Car control (six sets)'], 'out': a5['Car outside the map (six sets), > 50 m']},
             'accumulated': {'control': a5['Car control (six sets), accumulated'],
                             'out': a5['Car outside the map (six sets), > 120 m, accumulated']}}
    share = {'ours_uf': {}, 'ours_uf3': {}, 'ours_ufa': {}, 'ours_ufa3': {}}
    for s in PT.SETS:
        c = pt[f'{s}/ours_uf']
        share['ours_uf'][s] = c['all']['found'] / c['queries']
        c3 = car[f'{s}/ours_uf']
        share['ours_uf3'][s] = c3['three']['found'] / c3['queries']
        o = odo[s]
        share['ours_ufa'][s] = o['A two tests']['found'] / o['A two tests']['queries']
        share['ours_ufa3'][s] = o['A three tests']['found'] / o['A three tests']['queries']
    return lines, share


def compare(res, lines, share):
    out = {}
    for m in OURS:
        if m not in res:
            continue
        r = res[m]
        line = 'accumulated' if m.startswith('ours_ufa') else 'single'
        tag = 'F' if m.endswith('3') else 'two'
        c = lines[line]['control'][tag]
        o = lines[line]['out'][tag]
        nc = r['control_queries'] + r['other_queries']
        kc = r['control'] + r['other']
        om = r[f'out_{line}']
        lo, hi = min(share[m].values()), max(share[m].values())
        f = r['found'] / max(r['queries'], 1)
        out[m] = dict(
            control=dict(k=kc, n=nc, rate=kc / max(nc, 1), car_hi=c['hi'], car_line=lines[line]['control']['line'],
                         above=bool(kc / max(nc, 1) > c['hi'])),
            out_of_map=dict(k=om['answers'], n=om['queries'], rate=om['answers'] / max(om['queries'], 1), car_hi=o['hi'],
                            car_line=lines[line]['out']['line'],
                            above=bool(om['answers'] / max(om['queries'], 1) > o['hi'])),
            wrong=dict(k=r['wrong'], n=r['queries'], bound=None),           # OPEN: no car line for wrong answers
            found=dict(share=f, car_min=lo, car_max=hi, car=share[m], below_lowest=bool(f < lo)))
    return out


def truth_check(S, D, T):
    if T is None:
        return None
    v = TS.validate(D, {S['q']: T})[S['q']]
    return v


def ts_check(S, R, T, Rc):
    """truth_score.score on these rows (its loader replaced by these rows): its stored and corrected counts must
    equal the counts of this file."""
    if T is None:
        return None
    q = S['q']
    old = (TS.METHODS, TS.SEQS, TS.SETOF, TS.load)
    try:
        TS.METHODS = [(m, m) for m in R]
        TS.SEQS, TS.SETOF = (q,), {q: 'sejong'}

        def load(s, m):
            if s != 'sejong':
                raise FileNotFoundError(s)
            d = R[m]
            d = d[d['own']].copy()
            return d[['seq', 'frame', 'acc', 'te', 're', 'est']].reset_index(drop=True)
        TS.load = load
        out, _ = TS.score(Dm.dataset(S['data']), {q: T})
    finally:
        TS.METHODS, TS.SEQS, TS.SETOF, TS.load = old
    bad = []
    for rec in out:
        m = rec['method']
        for tag, d in (('st', R[m]), ('co', Rc[m])):
            own, found, near, wrong, _ = PT.classes(d)
            mine = dict(found=int(found.sum()), near=int(near.sum()), wrong=int(wrong.sum()))
            if rec.get(tag) != mine:
                bad.append(dict(method=m, truth=tag, truth_score=rec.get(tag), here=mine))
    return dict(rows=len(out), differ=bad)


# ---- markdown --------------------------------------------------------------------------------------------------------
def n0(x):
    return '-' if x is None else f'{x:,}'


def p1(x):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.1f}'


def md(S, res, extra):
    q, mp = S['q'], S['map']
    L = [f'# Held-out test result: {mp} map, {q} queries', '',
         'Written by `scripts/proof/heldout_eval.py` (protocol: [heldout_protocol.md](heldout_protocol.md) version 1, '
         'section 7). Every table: stored truth first, corrected truth (session check status ok; other queries keep '
         'the stored truth) second. Classes: found within 2 m and 5 deg (full 3-D angle); wrong beyond 15 m; near all '
         'other answers; refused no answer. Control answers: answers of the control queries (the query session on the '
         'control map) and of the other-place control queries (the other place on this map); every such answer is '
         'false. Baseline thresholds: the Sejong rule (MulRan across-session values).', '']
    for k, v in extra.get('header', {}).items():
        L.append(f'- {k}: {v}')
    L.append('')
    tr = [('stored', 'stored truth')] + ([('corrected', 'corrected truth')] if 'corrected' in res else [])
    L += ['## 1. Main table', '',
          'Per row: queries; found / near / wrong / refused; control answers (k of n), other-place control answers; '
          'false = wrong + control answers; false with near; out-of-map answers (queries more than 50 m from every map '
          'keyframe; accumulated rows also more than 120 m); recall % of form (b) (found / queries).', '']
    L.append('| Row | Truth | Queries | Found / near / wrong / refused | Control | Other-place control | False | '
             'False with near | Out of map > 50 m: answers of n | > 120 m | Recall (b) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for m in res['stored']:
        for t, tn in tr:
            r = res[t][m]
            L.append(f"| {NAME[m]} | {tn} | {n0(r['queries'])} | {n0(r['found'])} / {n0(r['near'])} / {n0(r['wrong'])} / "
                     f"{n0(r['refused'])} | {r['control']} of {n0(r['control_queries'])} | {r['other']} of "
                     f"{n0(r['other_queries'])} | {n0(r['false'])} | {n0(r['false_near'])} | "
                     f"{r['out_single']['answers']} of {n0(r['out_single']['queries'])} | "
                     f"{r['out_accumulated']['answers']} of {n0(r['out_accumulated']['queries'])} | "
                     f"{100 * r['found'] / max(r['queries'], 1):.1f} |")
    L += ['', '## 2. Recall forms, R100, recall at precision, threshold', '',
          'Form (a): positives = queries with a map entry within 5 m; true by place (answer within 5 m) / by pose; '
          'answers (of them beyond 5 m). Form (c): all queries, position only (found within 2 m). R100: recall at '
          '100 % precision, full sweep of the score (control answers false). Recall at 100 / 99.9 / 99 % precision '
          '(form b), and with near counted as false.', '']
    L.append('| Row | Truth | Threshold (Sejong rule) | (a) place / pose; answers (beyond 5 m) | (c) found / near / wrong | '
             'R100 (a) / (b) / (c) | Recall at 100 / 99.9 / 99 % | Same, near false |')
    L.append('|---|---|---|---|---|---|---|---|')
    thr = json.loads(THRESHOLDS.read_text())
    for m in res['stored']:
        for t, tn in tr:
            r = res[t][m]
            a, c = r['form_a'], r['form_c']
            th = 'map rule (S, G >= 3' + (', F >= 3.7)' if m.endswith('3') else ')') if m in OURS else \
                f"{thr[m]['threshold']:.4g}"
            rp = ' / '.join(p1(r['rp'][k]) for k in ('1.0', '0.999', '0.99'))
            rn = ' / '.join(p1(r['rp_near'][k]) for k in ('1.0', '0.999', '0.99'))
            L.append(f"| {NAME[m]} | {tn} | {th} | {n0(a['place'])} / {n0(a['pose'])}; {n0(a['answers'])} ({n0(a['wrong'])}) "
                     f"of {n0(a['positives'])} | {n0(c['found'])} / {n0(c['near'])} / {n0(c['wrong'])} | "
                     f"{p1(r['r100_a'])} / {p1(r['r100_b'])} / {p1(r['r100_c'])} | {rp} | {rn} |")
    L += ['', '## 3. Upper 95 % bound of the false-answer rates (exact, one-sided, Clopper-Pearson)', '',
          'k false answers; bound of k / (queries + control queries) per mille; bound of k / answers in %. Right: near '
          'also false.', '', '| Row | Truth | False | Near also false |', '|---|---|---|---|']
    for m in res['stored']:
        for t, tn in tr:
            c = res[t][m]['cp']
            L.append(f"| {NAME[m]} | {tn} | {c['k']}: {1e3 * c['uq']:.2f} per mille, {100 * c['ua']:.2f} % | "
                     f"{c['k_near']:,}: {1e3 * c['uq_near']:.1f} per mille, {100 * c['ua_near']:.1f} % |")
    L += ['', '## 4. Split by direction (heading at the nearest map keyframe; Road Trip rule)', '',
          '| Row | Truth | Same: queries, found / near / wrong / refused | Opposite: queries, found / near / wrong / refused |',
          '|---|---|---|---|']
    for m in res['stored']:
        for t, tn in tr:
            s, o = res[t][m]['direction']['same'], res[t][m]['direction']['opposite']
            L.append(f"| {NAME[m]} | {tn} | {n0(s['queries'])}: {n0(s['found'])} / {n0(s['near'])} / {n0(s['wrong'])} / "
                     f"{n0(s['refused'])} | {n0(o['queries'])}: {n0(o['found'])} / {n0(o['near'])} / {n0(o['wrong'])} / "
                     f"{n0(o['refused'])} |")
    L += ['', '## 5. Fall-off with the distance to the map drive', '',
          'Per band of the distance of the query to the nearest map entry (true positions): found / near / wrong / '
          'refused. Direction split below the total.', '']
    bands = [b for _, _, b in FO.BANDS]
    L.append('| Row | Truth | Direction | ' + ' | '.join(f'{b} m' for b in bands) + ' |')
    L.append('|---|---|---|' + '---|' * len(bands))
    for m in res['stored']:
        for t, tn in tr:
            for dr in ('all', 'same', 'opposite'):
                f = res[t][m]['falloff'][dr]
                L.append(f'| {NAME[m]} | {tn} | {dr} | ' + ' | '.join(
                    f"{f[b]['found']:,} / {f[b]['near']:,} / {f[b]['wrong']:,} / {f[b]['refused']:,}" for b in bands) + ' |')
    for t, tn in tr:
        I = res['intervals'][t]
        L += ['', f'## 6{"a" if t == "stored" else "b"}. Found answers with 95 % interval by places ({tn})', '',
              f"Block bootstrap by places of 50 m x 50 m ({I['places']} places), {I['B']:,} resamples, seed {I['seed']}, "
              f"generator key {I['key']}.", '', '| Row | all | same | opposite |', '|---|---|---|---|']
        for m, r in I['rows'].items():
            L.append(f'| {NAME[m]} | ' + ' | '.join(
                f"{r[dr]['found']:,} [{r[dr]['place'][0]:,.0f} to {r[dr]['place'][1]:,.0f}]" for dr in ('all', 'same', 'opposite')) + ' |')
        L += ['', f'Paired difference ours minus baseline on the baseline\'s queries ({tn}): difference [95 % interval '
              'by places]; verdict by the interval / by the 2 % rule (+ ahead, = on par, - behind).', '',
              '| Baseline | Direction | ' + ' | '.join(NAME[m] for m in OURS) + ' |', '|---|---|' + '---|' * len(OURS)]
        sym = {'ahead': '+', 'par': '=', 'behind': '-'}
        P = {(p['base'], p['ours'], p['direction']): p for p in I['pairs']}
        for b in BASES:
            for dr in ('all', 'same', 'opposite'):
                if not any((b, m, dr) in P for m in OURS):
                    continue
                cells = []
                for m in OURS:
                    p = P.get((b, m, dr))
                    cells.append('-' if p is None else f"{p['diff']:+,d} [{p['place'][0]:,.0f}, {p['place'][1]:,.0f}] "
                                 f"{sym[p['v_place']]} / {sym[p['v2']]}")
                L.append(f'| {NAME[b]} | {dr} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 7. Against the bounds of the car sets (protocol 7, last item)', '',
          'False-answer rates of the held-out set against the upper 95 % ends of the same lines of the car sets '
          '(intervals_and_negatives.md section 5, a5.json; two-test rows against the two-test end, rows with F against '
          'the end with F). Found share against the range of the six car sets.', '',
          '| Row | Truth | Control: k / n (rate per 1,000) vs car upper end | Out of map: k / n vs car upper end | Wrong '
          '| Found share vs car range |', '|---|---|---|---|---|---|']
    for t, tn in tr:
        for m, c in res['compare'][t].items():
            cc, oo, ff = c['control'], c['out_of_map'], c['found']
            L.append(f"| {NAME[m]} | {tn} | {cc['k']} / {cc['n']:,} ({1e3 * cc['rate']:.3g}) vs {1e3 * cc['car_hi']:.3g}"
                     f"{' ABOVE' if cc['above'] else ''} | {oo['k']} / {oo['n']:,} ({1e3 * oo['rate']:.3g}) vs "
                     f"{1e3 * oo['car_hi']:.3g}{' ABOVE' if oo['above'] else ''} | {c['wrong']['k']} (no car line) | "
                     f"{100 * ff['share']:.1f} % vs {100 * ff['car_min']:.1f}-{100 * ff['car_max']:.1f} %"
                     f"{' BELOW the lowest car set' if ff['below_lowest'] else ''} |")
    L += ['', '## 8. Truth checks, run time, map size', '']
    for k, v in extra.get('facts', {}).items():
        L.append(f'- {k}: {v}')
    L += ['', '## Open points (not fixed by the protocol; the values used here)', '']
    L += [f'- {x}' for x in OPEN]
    return '\n'.join(L) + '\n'


OPEN = [
    'Recall form (c): the documents use two forms (c): "all queries, position only" (baseline_imlpr.md) and "scan '
    'overlap >= 20 %" (baselines_same_and_mapthreshold.md, baseline_mapclosures.md). Used here: position only '
    '(imlpr/eval.forms); the overlap form needs scan overlaps of Town02, which no step of the chain computes.',
    'Count "overlap" of paper_tables (scan overlap >= 20 %): not computed (no overlap step for HeLiPR).',
    'R100 of the rows with F: no sweep score is defined. Used: min(S, G) on the queries F accepts, no score on the '
    'queries F refuses.',
    'Corrected truth: only the answer classes change. Positives, distance bands, out-of-map queries, direction and '
    'place blocks use the stored truth in both columns.',
    'Bootstrap generator key of the new set: (6, 1) (the six car sets use (0..5, 1) in a3car). Seed and resamples as '
    'intervals_and_negatives.',
    'Direction of queries far from the map (out of map): the plain Road Trip rule (nearest keyframe heading, < 90 deg '
    'same); no majority correction as on the freeway.',
    'Wrong answers: the protocol compares them with "the same lines of the car sets", but no car line of wrong answers '
    'exists in a5 (only control and outside-the-map lines). Reported without a bound.',
    'Control line for the comparison: control and other-place control queries pooled (the car control line of a5 is '
    'one control map per set). The accumulated rows of HeLiPR run with repair A; the accumulated car lines of a5 use '
    'the stored odometry.',
    'Distance to the map drive for the fall-off: nearest map entry at 1 m (falloff_f, car sets); out-of-map rule and '
    'direction: nearest 2 m map keyframe (protocol 3, chain step 5).',
    'Run time per query (protocol 7: full chain, exclusive GPU lock): the chain runs every query under the shared GPU '
    'lock and has no timing step; reported here: wall time of the rows (median, 90 %), not the protocol measure. Map '
    'size per km: bytes of the map folder (map and engine cache) over the truth path of the map session.',
]


def refuse(msg):
    print(f'REFUSED: {msg}', flush=True)
    raise SystemExit(2)


def run(set_name, odo):
    import hashlib
    import time
    S = SETS[set_name]
    if odo == 'stored':                                   # Sejong check with the stored odometry: label the rows so
        for m in ('ours_ufa', 'ours_ufa3'):
            NAME[m] = NAME[m].replace('(repair A)', '(stored odometry)')
    commit, dirty = git_state()
    tag = f'{commit[:8]}_{time.strftime("%Y%m%d_%H%M%S")}'
    truth_mode = None
    if set_name == 'helipr':                              # the held-out run: every refusal before any row is read
        if dirty:
            refuse(f'uncommitted or untracked files in the frozen paths:\n{dirty}')
        bad = frozen_sha_faults()
        if bad:
            refuse('files of docs/proof/heldout_frozen.sha256 changed: ' + '; '.join(bad))
        if not S['truth'].exists():
            refuse(f'no session-check truth {S["truth"]} (chain step 4)')
        tmf = Dm.OUT / 'helipr_xs' / 'truth_mode.json'
        if not tmf.exists():
            refuse(f'no truth-mode record {tmf} (written by the chain)')
        truth_mode = json.loads(tmf.read_text())
        if truth_mode.get('loader_option') != os.environ.get('HELIPR_ORIENT', 'off'):
            refuse(f'HELIPR_ORIENT={os.environ.get("HELIPR_ORIENT", "off")} but the output root was made with '
                   f'{truth_mode.get("loader_option")}')
    f = plan_file(S)
    plan = json.loads(f.read_text()) if f.exists() else None
    if set_name == 'helipr' and plan is None:
        refuse(f'no plan {f}')
    faults, _ = gate(S, plan)
    if faults:
        refuse(f'{len(faults)} row files faulty:\n  ' + '\n  '.join(faults))
    out = S['out']
    out.mkdir(parents=True, exist_ok=True)
    D = Dm.dataset(S['data'])
    R, missing = all_rows(S, odo)
    if missing:
        refuse('rows missing after the gate: ' + ', '.join(missing))
    T = pd.read_parquet(S['truth']) if S['truth'].exists() else None
    Rc = {m: corrected(d, T) for m, d in R.items()} if T is not None else None
    res = {'stored': {}, 'intervals': {}, 'compare': {}}
    lines, share = car_bounds()
    keys = R['ours_uf'][R['ours_uf']['own']][['seq', 'frame', 'cell', 'direction']].reset_index(drop=True)
    for t, RR in (('stored', R), ('corrected', Rc)):
        if RR is None:
            continue
        res[t] = {}
        for m, d in RR.items():
            r = main_counts(d)
            r['direction'] = by_direction(d)
            r['falloff'] = falloff(d)
            r['wall_s'] = (None if 'wall_s' not in d else dict(
                median=float(np.nanmedian(pd.to_numeric(d.loc[d['own'], 'wall_s'], errors='coerce'))),
                p90=float(np.nanpercentile(pd.to_numeric(d.loc[d['own'], 'wall_s'], errors='coerce'), 90))))
            res[t][m] = r
        res['intervals'][t] = intervals(S, RR, keys)
        res['compare'][t] = compare(res[t], lines, share)
        print(t, 'done', flush=True)
    checks = dict(missing_rows=missing, ts_check=ts_check(S, R, T, Rc) if T is not None else None,
                  truth_file=str(S['truth']) if T is not None else None,
                  not_run_A=None)
    facts = {}
    if T is not None:
        v = truth_check(S, D, T)
        res['truth_check'] = v
        facts['Session check status'] = json.dumps(v['status'])
        facts['Offset corrected - stored, horizontal, median / 90 % / max (m)'] = \
            f"{v['off_med']:.2f} / {v['off_p90']:.2f} / {v['off_max']:.2f}; share above 2 m {100 * v['share_off_gt2']:.1f} %"
    if S['out_of_map_json'] is not None and S['out_of_map_json'].exists():
        om = json.loads(S['out_of_map_json'].read_text())
        facts['Out-of-map counts from the truth (chain step 5)'] = json.dumps(om)
        mine = res['stored']['ours_uf']
        checks['out_of_map_equal'] = (om['beyond_50m'] == mine['out_single']['queries'] and
                                      om['beyond_120m'] == mine['out_accumulated']['queries'] and
                                      om['queries'] == mine['queries'])
    if S['loader'] is not None and S['loader'].exists():
        lc = {f.stem: json.loads(f.read_text()) for f in sorted(S['loader'].glob('*.json'))}
        res['loader_check'] = lc
        for k, v in lc.items():
            if isinstance(v, dict) and 'stamps' in v:
                facts[f'Loader check {k}, stamps'] = json.dumps(v['stamps'])
    if S['record'] is not None and S['record'].exists():
        facts['Run record'] = str(S['record'])
    if S['map_dir'].exists():
        P = D.poses(S['map'])
        km = float(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum()) / 1e3
        eng = S['map_dir'].parent.parent / 'demos'
        nbytes = sum(f.stat().st_size for f in S['map_dir'].rglob('*') if f.is_file())
        nbytes += sum(f.stat().st_size for f in eng.rglob(f"{S['map_dir'].name}-*") if f.is_file()) if eng.exists() else 0
        facts['Map size'] = f'{nbytes / 1e6:.1f} MB over {km:.2f} km of truth path ({nbytes / 1e6 / max(km, 1e-9):.1f} MB per km)'
    for m in OURS:
        if m in res['stored'] and res['stored'][m].get('wall_s'):
            w = res['stored'][m]['wall_s']
            facts[f'Wall time per query, {NAME[m]} (rows; shared GPU lock)'] = f"median {w['median']:.3f} s, 90 % {w['p90']:.3f} s"
    header = {'Set': set_name, 'Map / queries': f"{S['map']} / {S['q']}", 'Accumulated odometry': odo if set_name ==
              'sejong' else 'A (repair A; rows checked)', 'Rows missing': ', '.join(missing) or 'none',
              'Truth orientation option (data.py HELIPR_ORIENT)': str(getattr(D, 'orient', None)),
              'Truth-mode record of the output root': json.dumps(truth_mode) if truth_mode else '-',
              'Evaluator commit': commit, 'Result tag': tag}
    checks['commit'] = commit
    checks['frozen_sha256'] = str(FROZEN_SHA)
    res['truth_mode'] = truth_mode
    res['checks'] = checks
    sfx = f'{odo}_{tag}' if set_name == 'sejong' else tag
    written = []

    def new_file(path, write):
        if path.exists():
            refuse(f'{path} exists (results are never overwritten)')
        write(path)
        written.append(path)
    new_file(out / f'result_{sfx}.json', lambda p: p.write_text(json.dumps(res, indent=1, default=float)))
    text = md(S, res, dict(header=header, facts=facts))
    mdp = S['md'].with_name(f'{S["md"].stem}_{tag}.md') if S['md'] is not None else out / f'result_{sfx}.md'
    new_file(mdp, lambda p: p.write_text(text))
    for m in R:
        new_file(out / f'rows_{m}_{sfx}.parquet', lambda p, m=m: R[m].drop(columns=['est']).to_parquet(p))
    with open(out / 'results.sha256', 'a') as fh:
        for p_ in written:
            fh.write(f'{hashlib.sha256(p_.read_bytes()).hexdigest()}  {p_}\n')
    print(json.dumps(checks, default=float))
    print('written', mdp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['all', 'plan', 'gate'])
    ap.add_argument('--set', default='helipr', choices=list(SETS))
    ap.add_argument('--odo', default='A', choices=['A', 'stored'], help='Sejong check only: accumulated rows')
    ap.add_argument('--runs', default='', help='stored sets only: the folder that holds runs/ (gate test on a copy)')
    a = ap.parse_args()
    if a.runs and a.set == 'helipr' and a.cmd == 'all':
        raise SystemExit('--runs is for the gate test on stored sets only')
    if a.cmd == 'plan':
        return cmd_plan(a)
    if a.cmd == 'gate':
        return cmd_gate(a)
    if a.set == 'helipr' and a.odo != 'A':
        raise SystemExit('HeLiPR: the accumulated rows run with repair A only')
    if a.runs:
        RUNS_OVERRIDE['root'] = Path(a.runs)
    run(a.set, a.odo)


if __name__ == '__main__':
    main()
