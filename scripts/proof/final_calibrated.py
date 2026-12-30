"""Numbers of the final design with the calibrated third test (docs/proof/final_calibrated.md), from stored rows only.

  final_calibrated.py ours      our rows (car sets, Road Trip, forests): new design (S, G, Fc >= 3) beside the old
                                design (S, G >= 3, F >= 3.7); binary scoring; checks against the stored rows
  final_calibrated.py base      binary recount of every stored baseline row on the six car sets
  final_calibrated.py tables    markdown tables from the two JSON files

Scoring (user decision 2026-12-29): an answer is a true positive (TP) if its pose is within 2 m and 5 deg of the truth;
every other answer is a false positive (FP); "wrong place" = FP with a position error above 15 m. Answers to control
queries (map of another place) and to out-of-map queries (Road Trip city route, more than 200 m from the map drive)
are FP at a wrong place. Truth: the corrected truth of docs/proof/truth_corrected.md for MulRan DCC02, Riverside02 and
Sejong02 where the registration passed (status ok), else the stored truth; the stored-truth counts are kept beside.

No query and no method runs here. The map statistics of the third test are fitted from the stored view files (map-only
files of modes f3 / f3_accr, the audit's Road Trip view files, final_f/rt_stats, the forest map-only files). Caches of
the view statistics go to OUT (T9), never to the main checkout. Evaluation side only (reads the ground truth).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('src', 'scripts/lidar_benchmarks', 'scripts/kitti_baselines', 'scripts/baseline_scale', 'scripts/paper_tables',
          'scripts/final_f', 'scripts/unilgl', 'scripts/mapclosures', 'scripts/baselines_same'):
    sys.path.insert(0, str(ROOT / p))
from ellipse_recog.core import map_statistics as MS  # noqa: E402

MAIN = Path('/home/leonard/git/ellipse-recog')
DEMOS = MAIN / 'data' / 'work' / 'demos'
FF = DEMOS / 'final_f'
AUDOBJ = DEMOS / 'fp_audit' / 'obj'
PROWS = DEMOS / 'paper_tables' / 'rows'
FOREST = DEMOS / 'f_forests_scale' / 'forest'
FOREST_META = DEMOS / 'baseline_scale' / 'forest_final'
TRUTH = Path('/media/leonard/T9/ellipse-recog/truth_fix/truth')
OUT = Path('/media/leonard/T9/ellipse-recog/final_calibrated')
L3 = -np.log10(MS.EPS)
LEVEL_F_HANDSET = 3.7          # old design (2026-12-24 to 2026-12-29), only to reproduce the stored rows beside
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
NAMES = {'kgl': 'KITTI global localisation', 'klc': 'KITTI loop closure', 'mlc': 'MulRan loop closure',
         'mxs': 'MulRan across sessions', 'nclt': 'NCLT', 'sejong': 'MulRan Sejong'}
DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran'}
CORR_SEQS = ('DCC02', 'Riverside02', 'Sejong02')
RT_NAME = {'rt_short': 'short road', 'rt_glen': 'city route', 'rt_l1204': 'loop 2024-12-04', 'rt_farm': 'farm',
           'rt_freeway': 'freeway', 'rt_l0718': 'loop 2025-07-18', 'rt_l0806': 'loop 2025-08-06'}
RT_DEV = ('rt_short', 'rt_glen')
BASELINES = [('bevplace', 'BEVPlace++'), ('egonn', 'EgoNN'), ('imlpr', 'ImLPR'), ('unilgl', 'UniLGL'),
             ('unilgl_j10', 'UniLGL, 10 scans'), ('sc', 'Scan Context'), ('std', 'STD'), ('btc', 'BTC'),
             ('segmap_native', 'SegMap native'), ('segmap_same', 'SegMap, same scans'),
             ('segmap_j10', 'SegMap, 10 scans'), ('mapclosures_native', 'MapClosures native'),
             ('mapclosures_same', 'MapClosures, same scans'), ('bevplace_same', 'BEVPlace++, same scans'),
             ('egonn_same', 'EgoNN, same scans'), ('sc_same', 'Scan Context, same scans')]
STD_SEJONG_THR = 0.8289        # docs/proof/truth_corrected.md, docs/baselines_extra.md 2 (map in 5 shards)


# ---- map statistics with the tail of F --------------------------------------------------------------------------------
def mn():
    """map_null with its caches redirected to OUT (the map-only files are read from the main checkout)."""
    import map_null as MN
    if not getattr(MN, '_fc_patched', False):
        main_out = MN.OUT
        MN.srcdir = lambda name=None: main_out / f"src_{MN.WINDOW_MODES.get(MN.MODE['name'] if name is None else name, MN.MODE['name'] if name is None else name)}"
        MN.OUT = OUT / 'map_null_cache'
        MN._fc_patched = True
    return MN


_TAILS: dict = {}


def tails_from_views(v):
    ok = np.isfinite(v['best'])
    b, l, o = v['best'][ok], v['lead'][ok], v['obj'][ok]
    return dict(V=int(ok.sum()), tb=MS.tail_model(b), tl=MS.tail_model(l),
                to=MS.object_tail(dict(best=b, obj=o)) if np.isfinite(o).any() else None)


def car_tails(data, mode, key):
    ck = (data, mode, key)
    if ck not in _TAILS:
        MN = mn()
        MN.set_mode(mode)
        if MN.src(data, key) is None:
            _TAILS[ck] = None
        else:
            _TAILS[ck] = tails_from_views(MN.bg(data, key))
        MN.set_mode('')
    return _TAILS[ck]


def fc_of(F, t):
    return -np.log10(MS.tail_p(np.asarray(F, float), t['to']['f']))


# ---- truth --------------------------------------------------------------------------------------------------------------
_T: dict = {}


def corrected(seq):
    if seq not in _T:
        t = pd.read_parquet(TRUTH / f'{seq}.parquet')
        t = t[t['status'] == 'ok']
        _T[seq] = {int(f): np.asarray(w, float).reshape(4, 4) for f, w in zip(t['frame'], t['W'])}
    return _T[seq]


def corr_errors(seq, frame, est):
    """Position and rotation error of an answer against the corrected truth; (nan, nan) without one."""
    if seq not in CORR_SEQS or est is None:
        return np.nan, np.nan
    W = corrected(seq).get(int(frame))
    if W is None:
        return np.nan, np.nan
    E = np.asarray(json.loads(est) if isinstance(est, str) else est, float).reshape(4, 4)
    te = float(np.linalg.norm(E[:3, 3] - W[:3, 3]))
    re = float(np.degrees(np.arccos(np.clip((np.trace(W[:3, :3].T @ E[:3, :3]) - 1) / 2, -1, 1))))
    return te, re


def with_corrected(d):
    """te_c, re_c: corrected truth where it exists (own queries of DCC02, Riverside02, Sejong02), else the stored
    truth; has_c marks the queries with a corrected truth."""
    te_c, re_c = d['te'].to_numpy(float).copy(), d['re'].to_numpy(float).copy()
    has = np.zeros(len(d), bool)
    seqs = d['seq'].astype(str).to_numpy()
    own = d['own'].to_numpy(bool)
    for i in np.flatnonzero(own & np.isin(seqs, CORR_SEQS)):
        fr = int(d['frame'].iat[i])
        if fr in corrected(seqs[i]):
            has[i] = True
            if d['acc_any'].iat[i]:
                t, r = corr_errors(seqs[i], fr, d['est'].iat[i])
                if np.isfinite(t):
                    te_c[i], re_c[i] = t, r
                else:                                    # answered without a stored pose: counted, stored truth
                    has[i] = False
                    d.attrs['no_pose'] = d.attrs.get('no_pose', 0) + 1
    d['te_c'], d['re_c'], d['has_c'] = te_c, re_c, has
    return d


def binary(acc, own, te, re, out=None):
    """queries, TP, FP, wrong place, no answer among the own queries; control queries and answers."""
    acc, own = np.asarray(acc, bool), np.asarray(own, bool)
    te, re = np.asarray(te, float), np.asarray(re, float)
    out = np.zeros(len(acc), bool) if out is None else np.asarray(out, bool)
    tp = acc & own & ~out & (te <= 2) & (re <= 5)
    fp = acc & own & ~tp
    wp = fp & (out | ~(te <= 15))
    return dict(queries=int(own.sum()), tp=int(tp.sum()), fp=int(fp.sum()), wrong_place=int(wp.sum()),
                no_answer=int((own & ~acc).sum()), out_of_map_answers=int((acc & own & out).sum()),
                control_queries=int((~own).sum()), control_answers=int((acc & ~own).sum()))


def classic(acc, own, te, re):
    """found / near / wrong / control answers (the stored tables' form), for the checks."""
    acc, own = np.asarray(acc, bool), np.asarray(own, bool)
    te, re = np.asarray(te, float), np.asarray(re, float)
    f = acc & own & (te <= 2) & (re <= 5)
    w = acc & own & (te > 15)
    return dict(found=int(f.sum()), near=int((acc & own & ~f & ~w).sum()), wrong=int(w.sum()),
                control=int((acc & ~own).sum()))


# ---- ours, car sets ---------------------------------------------------------------------------------------------------
def ours_single(bench):
    """ours_uf3 rows: two-test answer `acc`, F of the third test, map key; decisions new (Fc >= 3) and old (F >= 3.7)."""
    d = pd.read_parquet(FF / 'rows' / f'{bench}_ours_uf3.parquet').reset_index(drop=True)
    d['seq'] = d['seq'].astype(str)
    acc = d['acc'].to_numpy(bool)
    Fc = np.full(len(d), np.nan)
    chk = dict(answered_two=int(acc.sum()), max_abs_S=0.0, max_abs_F=0.0, no_statistic=0)
    for key, idx in d[acc].groupby('mkey').groups.items():
        ii = d.index.get_indexer(idx)
        t = car_tails(DATA[bench], 'f3', key)
        if t is None or t['to'] is None:
            chk['no_statistic'] += len(ii)
            continue
        S, G, O, F, fc, ans = MS.decide_f(d['s'].to_numpy(float)[ii], d['g'].to_numpy(float)[ii],
                                          d['o'].to_numpy(float)[ii], t['tb'], t['tl'], t['to'])
        chk['max_abs_S'] = max(chk['max_abs_S'], float(np.max(np.abs(S - d['S3'].to_numpy(float)[ii]))))
        chk['max_abs_F'] = max(chk['max_abs_F'], float(np.max(np.abs(F - d['F'].to_numpy(float)[ii]))))
        Fc[ii] = fc
    S3, G3, F = d['S3'].to_numpy(float), d['G3'].to_numpy(float), d['F'].to_numpy(float)
    two = acc & (S3 >= L3) & (G3 >= L3)
    d['acc_new'] = two & (np.nan_to_num(Fc, nan=-np.inf) >= L3)
    d['acc_old'] = two & (F >= LEVEL_F_HANDSET)
    d['Fc'] = Fc
    chk['old_equals_stored_acc3'] = bool(np.array_equal(d['acc_old'].to_numpy(bool), d['acc3'].to_numpy(bool)))
    # answer pose for the corrected truth: the paper_tables rows of ours_uf (same engine output; te checked equal)
    if bench in ('mxs', 'sejong'):
        p = pd.read_parquet(PROWS / f'{bench}_ours_uf.parquet')[['own', 'seq', 'frame', 'te', 'est']]
        p['seq'] = p['seq'].astype(str)
        p = p.rename(columns={'te': 'te_p'})
        n = len(d)
        d = d.merge(p, on=['own', 'seq', 'frame'], how='left', validate='1:1')
        assert len(d) == n
        a = d['acc'].to_numpy(bool)
        chk['te_equal_paper_rows'] = bool(np.allclose(d['te'][a], d['te_p'][a], atol=1e-6, equal_nan=True))
    else:
        d['est'] = None
    return d, chk


def ours_acc_a(bench):
    """ours_ufa3_odoA rows (accumulated query, repair A): two tests from the stored S, G; F stored; Fc from the
    accumulated map statistics (mode f3_accrw, window exclusion)."""
    d = pd.read_parquet(FF / 'rows' / f'{bench}_ours_ufa3_odoA.parquet').reset_index(drop=True)
    d['seq'] = d['seq'].astype(str)
    S, G, F = (d[c].to_numpy(float) for c in ('S', 'G', 'F'))
    two = (S >= L3) & (G >= L3)
    Fc = np.full(len(d), np.nan)
    chk = dict(answered_two=int(two.sum()), no_statistic=0, no_object_count=int((two & ~np.isfinite(F)).sum()))
    for key, idx in d[two].groupby('mkey').groups.items():
        ii = d.index.get_indexer(idx)
        t = car_tails(DATA[bench], 'f3_accrw', key)
        if t is None or t['to'] is None or t['V'] < MS.MIN_VIEWS_ACC:
            chk['no_statistic'] += len(ii)
            continue
        Sre = -np.log10(MS.tail_p(d['s'].to_numpy(float)[ii], t['tb']))
        chk['max_abs_S'] = max(chk.get('max_abs_S', 0.0), float(np.max(np.abs(Sre - S[ii]))))
        Fc[ii] = fc_of(F[ii], t)
    d['acc_new'] = two & (np.nan_to_num(Fc, nan=-np.inf) >= L3)
    d['acc_old'] = two & (np.nan_to_num(F, nan=-np.inf) >= LEVEL_F_HANDSET)
    d['acc_two'] = two
    d['Fc'] = Fc
    chk['old_equals_stored_acc'] = bool(np.array_equal(d['acc_old'].to_numpy(bool), d['acc'].to_numpy(bool)))
    if bench in ('mxs', 'sejong'):
        rows = []
        for f in sorted((FF / 'q').glob(f'{bench}_ours_ufa_all_odoA*.jsonl')):
            for x in f.read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    rows.append(dict(seq=str(r['seq']), frame=int(r['frame']), own=bool(r['own']), est=r.get('est')))
        q = pd.DataFrame(rows).drop_duplicates(['seq', 'frame', 'own'])
        n = len(d)
        d = d.merge(q, on=['own', 'seq', 'frame'], how='left', validate='1:1')
        assert len(d) == n
        a = d['acc_two'].to_numpy(bool)
        chk['answered_without_pose'] = int((a & d['est'].isna()).sum())
    else:
        d['est'] = None
    return d, chk


def union(d1, d2):
    """Single scan first; the accumulated query (repair A) only where the single scan gives no answer."""
    k = ['own', 'seq', 'frame']
    a = d1[k + ['te', 're', 'est', 'acc_new', 'acc_old']].merge(
        d2[k + ['te', 're', 'est', 'acc_new', 'acc_old']], on=k, how='outer', suffixes=('_1', '_2'), validate='1:1')
    out = {}
    for v in ('new', 'old'):
        a1 = a[f'acc_{v}_1'].fillna(False).to_numpy(bool)
        a2 = a[f'acc_{v}_2'].fillna(False).to_numpy(bool)
        use2 = ~a1 & a2
        out[v] = pd.DataFrame(dict(own=a['own'].to_numpy(bool), seq=a['seq'], frame=a['frame'],
                                   te=np.where(use2, a['te_2'], a['te_1']), re=np.where(use2, a['re_2'], a['re_1']),
                                   est=np.where(use2, a['est_2'], a['est_1']), acc=a1 | a2))
    return out, dict(rows_single=len(d1), rows_acc=len(d2), rows_union=len(a))


CORR_SETS = ('mxs', 'sejong')   # the corrected truth registers query scans to the MAP SESSION of the across-session
#                                 sets; Riverside02 is also a loop-closure sequence of MulRan loop closure (map = its
#                                 own earlier part), where the stored truth is used, as for every set but these two


def score_rows(d, acc_col, bench):
    d = d.copy()
    d['acc_any'] = d[acc_col].to_numpy(bool)
    if bench in CORR_SETS:
        d = with_corrected(d)
    else:
        d['te_c'], d['re_c'], d['has_c'] = d['te'].to_numpy(float), d['re'].to_numpy(float), np.zeros(len(d), bool)
    acc, own = d['acc_any'].to_numpy(bool), d['own'].to_numpy(bool)
    return dict(stored=binary(acc, own, d['te'], d['re']), corrected=binary(acc, own, d['te_c'], d['re_c']),
                classic_stored=classic(acc, own, d['te'], d['re']),
                corrected_queries=int((own & d['has_c'].to_numpy(bool)).sum()), no_pose=int(d.attrs.get('no_pose', 0)),
                answers_without_corrected=int((bench in CORR_SETS) * (acc & own & np.isin(d['seq'].astype(str), CORR_SEQS)
                                               & ~d['has_c'].to_numpy(bool)).sum()))


def cmd_ours():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(car={}, rt={}, forest={}, checks={})
    for b in SETS:
        d1, c1 = ours_single(b)
        d2, c2 = ours_acc_a(b)
        u, cu = union(d1, d2)
        res['checks'][f'{b}/single'] = c1
        res['checks'][f'{b}/accA'] = c2
        res['checks'][f'{b}/union'] = cu
        r = {}
        for name, d, col in (('single', d1, 'acc_new'), ('single_old', d1, 'acc_old'), ('single_two', d1, 'acc'),
                             ('accA', d2, 'acc_new'), ('accA_old', d2, 'acc_old'), ('accA_two', d2, 'acc_two')):
            r[name] = score_rows(d, col, b)
        for v in ('new', 'old'):
            r['union' if v == 'new' else 'union_old'] = score_rows(u[v], 'acc', b)
        res['car'][b] = r
        print(b, json.dumps({k: (v['corrected'], v['classic_stored']) for k, v in r.items()}), json.dumps(c1),
              json.dumps(c2), flush=True)
        removed = d1[d1['acc'] & ~d1['acc_new'] & (d1['te'] > 15)]
        res['checks'][f'{b}/single_false_removed_by_Fc'] = len(removed)
        for nm, d, col in (('single', d1, 'acc_new'), ('accA', d2, 'acc_new')):
            w = d[d[col] & (~d['own'] | ~((d['te'] <= 2) & (d['re'] <= 5)))]
            res['checks'][f'{b}/{nm}_fp_list'] = [dict(seq=x.seq, frame=int(x.frame), own=bool(x.own), te=float(x.te),
                                                       re=float(x.re), F=float(x.F), Fc=float(x.Fc)) for x in
                                                  w.itertuples() if not (x.own and x.seq in CORR_SEQS)][:50]
    res['rt'] = rt_all(res['checks'])
    res['forest'] = forests(res['checks'])
    (OUT / 'ours.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['checks'], default=float)[:4000])


# ---- ours, Road Trip --------------------------------------------------------------------------------------------------
def rt_single_rows(checks):
    """Every Road Trip single-scan row of the audit's frames (ff_table.rt_single, which decides with the map tail of
    F from fp_audit/obj/<key>_views.npz); old design beside."""
    import ff_table as FT
    x = FT.rt_single().reset_index(drop=True)
    two = x['acc'].to_numpy(bool) & (x['S3'].to_numpy(float) >= L3) & (x['G3'].to_numpy(float) >= L3)
    x['acc_new'] = x['acc3'].to_numpy(bool)
    x['acc_old'] = two & (x['F'].to_numpy(float) >= LEVEL_F_HANDSET)
    st = pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet')
    y = x[~x['set'].str.startswith('rt_farm_control')]
    checks['rt_single'] = dict(rows=len(y), stored_rows=len(st), max_abs_S=float(x['check_S'].max()),
                               no_object_count=int((x['acc'] & x['o'].isna()).sum()),
                               old_equals_stored_acc3=bool(len(y) == len(st) and np.array_equal(
                                   y['acc_old'].to_numpy(bool), st['acc3'].to_numpy(bool))),
                               two_equals_stored=bool(np.array_equal(y['acc'].to_numpy(bool), st['acc'].to_numpy(bool))))
    return x


def rt_acc_rows(checks):
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet').reset_index(drop=True)
    two = a['accept2'].to_numpy(bool)
    Fc = np.full(len(a), np.nan)
    mx = 0.0
    for key, idx in a[two].groupby('map').groups.items():
        ii = a.index.get_indexer(idx)
        v = MS.view_statistics(np.load(FF / 'rt_stats' / f'{key}_f3_accrw.npz'), window=True)
        t = tails_from_views(v)
        S, G, O, F, fc, ans = MS.decide_f(a['s'].to_numpy(float)[ii], a['g'].to_numpy(float)[ii],
                                          a['o'].to_numpy(float)[ii], t['tb'], t['tl'], t['to'])
        mx = max(mx, float(np.max(np.abs(S - a['S'].to_numpy(float)[ii]))),
                 float(np.max(np.abs(F - a['F'].to_numpy(float)[ii]))))
        Fc[ii] = fc
    a['Fc'] = Fc
    a['acc_new'] = two & (np.nan_to_num(Fc, nan=-np.inf) >= L3)
    a['acc_old'] = two & (a['F'].to_numpy(float) >= LEVEL_F_HANDSET)
    checks['rt_acc'] = dict(rows=len(a), max_abs_S_F=mx, old_equals_stored_accept3=bool(
        np.array_equal(a['acc_old'].to_numpy(bool), a['accept3'].to_numpy(bool))))
    return a


def rt_all(checks):
    x = rt_single_rows(checks)
    a = rt_acc_rows(checks)
    res = {}
    s = x[~x['set'].str.startswith('rt_farm_control')].copy()
    s = s.sort_values(['set', 'seq', 'frame'], kind='stable').reset_index(drop=True)
    a = a.sort_values(['set', 'seq', 'i'], kind='stable').reset_index(drop=True)
    assert len(s) == len(a) and (s['seq'].to_numpy() == a['seq'].to_numpy()).all()
    checks['rt_union_d_map_equal'] = bool(np.allclose(s['d_map'], a['d_map']))
    for st in RT_NAME:
        for dr in ('same', 'opposite'):
            k = ((s['set'] == st) & (s['direction'] == dr)).to_numpy()
            if not k.any():
                continue
            out = (s['d_map'].to_numpy(float) > 200)[k] if st == 'rt_glen' else None
            own = np.ones(int(k.sum()), bool)
            cell = {}
            for v in ('new', 'old'):
                a1, a2 = s[f'acc_{v}'].to_numpy(bool)[k], a[f'acc_{v}'].to_numpy(bool)[k]
                te1, re1 = s['te'].to_numpy(float)[k], s['re'].to_numpy(float)[k]
                te2, re2 = a['te'].to_numpy(float)[k], a['re'].to_numpy(float)[k]
                use2 = ~a1 & a2
                sfx = '' if v == 'new' else '_old'
                cell['single' + sfx] = binary(a1, own, te1, re1, out)
                cell['accA' + sfx] = binary(a2, own, te2, re2, out)
                cell['union' + sfx] = binary(a1 | a2, own, np.where(use2, te2, te1), np.where(use2, re2, re1), out)
            cell['dev'] = st in RT_DEV
            res[f'{st}/{dr}'] = cell
    c = x[x['set'].str.startswith('rt_farm_control')]
    if len(c):
        own = np.zeros(len(c), bool)
        res['farm_control/single'] = dict(single=binary(c['acc_new'], own, c['te'], c['re']),
                                          single_old=binary(c['acc_old'], own, c['te'], c['re']))
    return res


# ---- ours, forests ----------------------------------------------------------------------------------------------------
def forests(checks):
    groups = {'Wild-Places Venman, 11 test pairs': [p for p in sorted(FOREST.glob('wp_*.jsonl')) if p.stem != 'wp_q04_m03'],
              'DigiForests, 5 test sessions': [p for p in sorted(FOREST.glob('df_*.jsonl')) if p.stem != 'df_c1_2023-10'],
              'Venman development q04_m03': [FOREST / 'wp_q04_m03.jsonl'],
              'DigiForests development C1 2023-10': [FOREST / 'df_c1_2023-10.jsonl']}
    res = {}
    for name, files in groups.items():
        acc = {'new': [], 'old': [], 'two': []}
        te, re = [], []
        for f in files:
            meta = json.loads((FOREST_META / f'{f.stem}.meta.json').read_text())
            v = MS.view_statistics(np.load(FOREST / 'mapstep' / f'{meta["map"]}.npz'))
            t = tails_from_views(v)
            rows = [json.loads(x) for x in f.read_text().splitlines()]
            s = np.array([r.get('s', -np.inf) for r in rows], float)
            g = np.array([r.get('g', -np.inf) for r in rows], float)
            o = np.array([np.nan if r.get('o') is None else r['o'] for r in rows], float)
            est = np.isfinite(s)
            if t['V'] >= MS.MIN_VIEWS:
                S, G, O, F, Fc, ans = MS.decide_f(s, g, np.where(est, o, 0.0), t['tb'], t['tl'], t['to'])
                two = est & (S >= L3) & (G >= L3)
            else:
                F = np.zeros(len(rows))
                ans = two = np.zeros(len(rows), bool)
            acc['new'].append(est & ans)
            acc['old'].append(two & (F >= LEVEL_F_HANDSET))
            acc['two'].append(two)
            te.append([r.get('te', np.nan) for r in rows])
            re.append([r.get('re', np.nan) for r in rows])
        te, re = np.concatenate(te).astype(float), np.concatenate(re).astype(float)
        own = np.ones(len(te), bool)
        res[name] = {k: binary(np.concatenate(v), own, te, re) for k, v in acc.items()}
        res[name]['classic_two'] = classic(np.concatenate(acc['two']), own, te, re)
    checks['forest_two_classic'] = {k: v['classic_two'] for k, v in res.items()}
    return res


# ---- baselines --------------------------------------------------------------------------------------------------------
def baseline_frame(bench, m):
    """Stored rows of a baseline at its stored operating threshold: paper_tables rows where they exist (STD on Sejong
    with its shard threshold as truth_score.py), else the reader of the stored tables (eval_unilgl.frame with the
    method added to the stage-1 list, as eval_mc.py / eval_same.py)."""
    f = PROWS / f'{bench}_{m}.parquet'
    if f.exists():
        return pd.read_parquet(f), 'paper_tables rows'
    if bench == 'sejong':                     # rows.load keeps the answer pose (sejong_eval.frame drops it)
        import rows as R
        d = R.load('sejong', m)
        if m == 'std':
            d['acc'] = d['acc'].to_numpy(bool) & (d['sc'].to_numpy(float) > STD_SEJONG_THR)
            return d, 'rows.load, shard threshold 0.8289'
        return d, 'rows.load (sejong)'
    import eval_unilgl as EU
    import u_test_eval as UT
    if m not in UT.BASE:
        UT.BASE = tuple(UT.BASE) + (m,)
    d = EU.frame(bench, m)
    return d, 'eval_unilgl.frame'


def cmd_base():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for m, name in BASELINES:
        for b in SETS:
            try:
                d, src = baseline_frame(b, m)
            except Exception as e:                       # noqa: BLE001  (a row that is not stored)
                res[f'{b}/{m}'] = dict(missing=f'{type(e).__name__}: {str(e)[:200]}')
                print(b, m, 'missing', res[f'{b}/{m}'], flush=True)
                continue
            if d is None or not len(d) or not d['own'].any():
                res[f'{b}/{m}'] = dict(missing='no rows')
                print(b, m, 'no rows', flush=True)
                continue
            d = d.reset_index(drop=True).copy()
            d['seq'] = d['seq'].astype(str)
            d['acc'] = d['acc'].fillna(False).astype(bool)
            if 'est' not in d:
                d['est'] = None
            r = score_rows(d, 'acc', b)
            r['source'] = src
            res[f'{b}/{m}'] = r
            print(b, m, json.dumps(r['corrected']), json.dumps(r['classic_stored']), flush=True)
    (OUT / 'base.json').write_text(json.dumps(res, indent=1, default=float))


# ---- Road Trip baselines (single scan, stored runs; rtb_eval.py) -----------------------------------------------------
def cmd_rtbase():
    """Binary recount of the stored single-scan Road Trip baselines at the development threshold (row A of
    docs/boreas_rt_baselines.md: the only row with a threshold fixed before the routes were read)."""
    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas' / 'rt_baselines'))
    sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
    import rtb_eval as E
    f = E.load()
    t = E.thresholds(f)
    res = {}
    for m in E.EVAL:
        thr = t[(m, 'A')]
        have = f[f'{m}_have'].to_numpy(bool)
        acc = have & (f[f'{m}_score'].to_numpy(float) > thr)
        raw = f[f'{m}_raw'].to_numpy(object)
        for key, g in f.groupby('key'):
            for dr in ('same', 'opposite'):
                k = ((f['key'] == key) & (f['direction'] == dr) & have).to_numpy()
                if not k.any():
                    continue
                # farm drives on the freeway map: only the queries more than 200 m from the freeway map are control
                # queries (5,447 of 5,755); the others lie on the road that the farm and freeway routes share and
                # are scored like every own query (correction of 2026-12-30: before, every answer of these drives
                # was counted as an FP at a wrong place)
                far = key in ('rt_glen_map', 'rt_farm_control_full')
                out = (f['d_map'].to_numpy(float) > 200)[k] if far else np.zeros(int(k.sum()), bool)
                a = acc[k]
                tp = a & (raw[k] == 'found') & ~out
                fp = a & ~tp
                wp = fp & ((raw[k] == 'wrong') | out)
                res[f'{m}/{key}/{dr}'] = dict(threshold=thr, queries=int(k.sum()), tp=int(tp.sum()), fp=int(fp.sum()),
                                              wrong_place=int(wp.sum()), no_answer=int((~a).sum()),
                                              found=int((a & (raw[k] == 'found')).sum()),
                                              near=int((a & (raw[k] == 'near')).sum()),
                                              wrong=int((a & (raw[k] == 'wrong')).sum()))
    (OUT / 'rtbase.json').write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)


# ---- tables -----------------------------------------------------------------------------------------------------------
def _n(x):
    return f'{x:,}'


def _cell(c):
    return (f"{_n(c['tp'])} | {_n(c['fp'])} | {_n(c['wrong_place'])} | {_n(c['no_answer'])} | "
            f"{_n(c['control_answers'])} of {_n(c['control_queries'])}")


def _sum(cs):
    keys = ('queries', 'tp', 'fp', 'wrong_place', 'no_answer', 'control_queries', 'control_answers',
            'out_of_map_answers')
    return {k: sum(c.get(k, 0) for c in cs) for k in keys}


OURS_ROWS = [('single', 'Ours, single scan'), ('accA', 'Ours, accumulated query (repair A)'),
             ('union', 'Ours, union (single scan first)'), ('single_old', 'Old design (F >= 3.7), single scan'),
             ('accA_old', 'Old design, accumulated query (repair A)'), ('union_old', 'Old design, union')]


def cmd_tables():
    o = json.loads((OUT / 'ours.json').read_text())
    b = json.loads((OUT / 'base.json').read_text())
    # queries of the accumulated rows that were not run with repair A (KITTI loop closure 1,000, MulRan loop closure
    # 2,202: frames before the first block map, no map and no answer; docs/final_design_f.md section 8): no answer
    for s in SETS:
        for k in ('accA', 'accA_old'):
            for t in ('corrected', 'stored'):
                c, n = o['car'][s][k][t], o['car'][s]['single'][t]['queries']
                c['no_answer'] += n - c['queries']
                c['queries'] = n
    L = []
    hdr = '| Row | queries | TP | FP | of which wrong place | no answer | control answers |'
    sep = '|---|---|---|---|---|---|---|'
    for truth in ('corrected', 'stored'):
        L += [f'### Six car sets, total ({truth} truth)', '', hdr, sep]
        for k, nm in OURS_ROWS:
            c = _sum([o['car'][s][k][truth] for s in SETS])
            L.append(f"| {nm} | {_n(c['queries'])} | {_cell(c)} |")
        for m, nm in BASELINES:
            cs = [b[f'{s}/{m}'][truth] for s in SETS if 'missing' not in b.get(f'{s}/{m}', {'missing': 1})]
            miss = [s for s in SETS if 'missing' in b.get(f'{s}/{m}', {'missing': 1})]
            c = _sum(cs)
            L.append(f"| {nm}{' (missing: ' + ', '.join(miss) + ')' if miss else ''} | {_n(c['queries'])} | {_cell(c)} |")
        L.append('')
    for s in SETS:
        L += [f'### {NAMES[s]} (corrected truth where it exists)', '', hdr, sep]
        for k, nm in OURS_ROWS:
            c = o['car'][s][k]['corrected']
            L.append(f"| {nm} | {_n(c['queries'])} | {_cell(c)} |")
        for m, nm in BASELINES:
            r = b.get(f'{s}/{m}')
            if r is None or 'missing' in r:
                L.append(f'| {nm} | not stored | | | | | |')
                continue
            c = r['corrected']
            L.append(f"| {nm} | {_n(c['queries'])} | {_cell(c)} |")
        L.append('')
    L += ['### Road Trip, per route and direction', '',
          '| Route | Direction | queries | single scan: TP / FP / wrong place | accumulated (A) | union | '
          'old design single | old accumulated | old union |', '|---|---|---|---|---|---|---|---|---|']
    for k, c in o['rt'].items():
        if k.startswith('farm_control'):
            continue
        st, dr = k.split('/')
        f = lambda x: f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['wrong_place'])}"   # noqa: E731
        L.append(f"| {RT_NAME[st]}{' (dev)' if c['dev'] else ''} | {dr} | {_n(c['single']['queries'])} | "
                 f"{f(c['single'])} | {f(c['accA'])} | {f(c['union'])} | {f(c['single_old'])} | {f(c['accA_old'])} | "
                 f"{f(c['union_old'])} |")
    if 'farm_control/single' in o['rt']:
        c = o['rt']['farm_control/single']
        L.append(f"| farm drives on the freeway map (control) | all | {_n(c['single']['control_queries'])} | "
                 f"control answers {c['single']['control_answers']} | | | {c['single_old']['control_answers']} | | |")
    L += ['', '### Forests', '', '| Set | queries | new: TP / FP / wrong place / no answer | old (F >= 3.7) | two tests |',
          '|---|---|---|---|---|']
    for k, c in o['forest'].items():
        f = lambda x: f"{_n(x['tp'])} / {_n(x['fp'])} / {_n(x['wrong_place'])} / {_n(x['no_answer'])}"  # noqa: E731
        L.append(f"| {k} | {_n(c['new']['queries'])} | {f(c['new'])} | {f(c['old'])} | {f(c['two'])} |")
    if (OUT / 'rtbase.json').exists():
        r = json.loads((OUT / 'rtbase.json').read_text())
        L += ['', '### Road Trip baselines, single scan, development threshold (row A)', '',
              '| Method | Route | Direction | queries | TP | FP | of which wrong place | no answer |',
              '|---|---|---|---|---|---|---|---|']
        nm = {'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context', 'btc': 'BTC'}
        rk = {'rt_short_map': 'short road', 'rt_glen_map': 'city route', 'rt_l1204_map': 'loop 2024-12-04',
              'rt_farm_map': 'farm', 'rt_freeway_map': 'freeway', 'rt_l0718_map': 'loop 2025-07-18',
              'rt_l0806_map': 'loop 2025-08-06', 'rt_farm_control_full': 'farm drives on the freeway map (control and shared road)'}
        for k, c in r.items():
            m, key, dr = k.split('/')
            L.append(f"| {nm[m]} | {rk.get(key, key)} | {dr} | {_n(c['queries'])} | {_n(c['tp'])} | {_n(c['fp'])} | "
                     f"{_n(c['wrong_place'])} | {_n(c['no_answer'])} |")
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    {'ours': cmd_ours, 'base': cmd_base, 'rtbase': cmd_rtbase, 'tables': cmd_tables}[sys.argv[1]]()
