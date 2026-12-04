"""Precision-recall figures of the stored per-query results (docs/benchmark_plots.md). Reads ground truth; runs no
method. One figure per benchmark, one trace per method, a marker at the frozen operating point.

Definitions (the evaluation scripts named in the document): answered = score at or above the sweep value; a true
positive is an answer (ours: the first hypothesis) within the place distance of the truth; precision = true positives /
answers; recall = true positives / positives. Ours: score = count / max(count far, 1) where log10 NFA < -2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

S = Path(__file__).resolve().parents[1]
for p in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    sys.path.insert(0, str(S / p))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402
import kitti as K  # noqa: E402
import eval_kitti as EK  # noqa: E402

FIG = Dm.OUT / 'figures'
COL = {'ours': 'black', 'ours_scanner': 'dimgray', 'bevplace': 'tab:blue', 'egonn': 'tab:orange', 'sc': 'tab:green',
       'std': 'tab:red', 'btc': 'tab:purple', 'kiss_cpp': 'tab:brown'}
LAB = {'ours': 'ours', 'ours_scanner': 'ours, scanner values', 'bevplace': 'BEVPlace++', 'egonn': 'EgoNN',
       'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC', 'kiss_cpp': 'KISS-Matcher'}
NOTES = []


def curve(s, ok, n_pos):
    """Sweep of the score; ties form one step (the step of lc_eval.pr / eval_kitti.pr / evaluate.pr_curve)."""
    f = np.isfinite(s)
    s, ok = s[f], ok[f]
    if not len(s) or n_pos == 0:
        return np.zeros(0), np.zeros(0)
    o = np.argsort(-s, kind='stable')
    s, ok = s[o], ok[o]
    tp, fp = np.cumsum(ok), np.cumsum(~ok)
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[last], fp[last]
    return tp / n_pos, tp / np.maximum(tp + fp, 1)


def op(acc, ok, n_pos):
    n = int(acc.sum())
    tp = int((acc & ok).sum())
    return tp / n_pos, (tp / n if n else np.nan), n


def trace(ax, key, rec, prec, opr, opp, ls='-'):
    ours = key.startswith('ours')
    lw = 2.6 if ours else 1.3
    z = 10 if ours else 2
    ls = '--' if key == 'ours_scanner' else ls
    if len(rec):
        ax.plot(np.r_[0, rec], np.r_[prec[0], prec], color=COL[key.split('@')[0].replace('_ft', '')], lw=lw, ls=ls,
                zorder=z, label=LAB.get(key, key))
        lab = None
    else:
        lab = LAB.get(key, key)
    if np.isfinite(opp):
        ax.plot([opr], [opp], marker='o' if ls == '-' else 's', ms=8 if ours else 6, mfc='white' if not len(rec) else
                COL[key.split('@')[0].replace('_ft', '')], mec=COL[key.split('@')[0].replace('_ft', '')], mew=1.5,
                ls='none', zorder=z + 1, label=lab)


def finish(ax, fig, title, name):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.set_title(title)
    h, lab = ax.get_legend_handles_labels()
    order = [i for i in range(len(lab)) if not lab[i].startswith('ours')] + \
            [i for i in range(len(lab)) if lab[i].startswith('ours')]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc='lower left', fontsize=8)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', FIG / name)


def order(ms):
    return [m for m in ms if not m.startswith('ours')] + [m for m in ms if m.startswith('ours')]

# ---- two definitions per benchmark ------------------------------------------------------------------------------------
# place: true positive = the answer (ours: the first hypothesis) within the place distance; the curve of the scripts.
# pose:  true positive = the answer pose within 2 m and 5 deg ("found" of the tables); only rows with a pose.
# Both: recall over the positives of the benchmark; a right answer to a query without a positive is not counted.
ROWS = []


class Bench:
    def __init__(self, title, name, place_m=5):
        self.title, self.name, self.place_m = title, name, place_m
        self.fp, self.ap = plt.subplots(figsize=(5.5, 5))
        self.fq, self.aq = plt.subplots(figsize=(5.5, 5))

    def add(self, key, s, ok_place, ok_pose, pos, has_pose, acc, n_pos, found_table, ls='-'):
        """s: swept score (nan = not answered); acc: answered at the frozen operating point."""
        s = np.asarray(s, float)
        for mode, ok, ax in (('place', ok_place, self.ap), ('pose', ok_pose, self.aq)):
            ok = np.asarray(ok, bool)
            keep = ~(ok & ~pos)
            if mode == 'pose':
                keep = keep & has_pose
            rec, prec = curve(s[keep], ok[keep], n_pos)
            r, p, n = op(acc & keep, ok, n_pos)
            trace(ax, key, rec, prec, r, p, ls)
            ROWS.append((self.name if mode == 'place' else self.name + '_pose', LAB.get(key, key), n_pos,
                         int((acc & keep & ok).sum()), n, found_table))

    def finish(self):
        finish(self.ap, self.fp, f'{self.title}, place within {self.place_m} m', self.name)
        finish(self.aq, self.fq, f'{self.title}, pose within 2 m and 5 deg', self.name + '_pose')


def pose_ok(d):
    return ((d['te'] <= 2.0) & (d['re'] <= 5.0)).to_numpy(bool)


def common_rows(d, m, thr, ok, pos):
    t = thr[m]['threshold']
    ours = m.startswith('ours')
    acc = d['acc'].to_numpy(bool) & (True if t is None else (d['sc'] > t).to_numpy())
    s = np.where(d['acc'].to_numpy() | ours, d['sc'].to_numpy(float), np.nan)
    return dict(s=s, ok_place=ok, ok_pose=pose_ok(d), pos=pos, has_pose=d['est'].notna().to_numpy(bool),
                acc=acc, n_pos=int(pos.sum()), found_table=int((acc & pose_ok(d)).sum()))


# ---- stage 1 KITTI (scripts/kitti_baselines/eval_kitti.py) ------------------------------------------------------------
def kitti_stage1():
    thr = json.loads(EK.THR.read_text())
    B = Bench('KITTI global localisation', 'pr_kitti_stage1')
    for m in order(list(EK.METHODS)):
        ds = [EK.load(m, s, 'own') for s in K.TEST]
        ds = [EK.score_rows(d) for d in ds if d is not None]
        if not ds:
            continue
        d = pd.concat(ds, ignore_index=True)
        ok = (d['top_ok'] if m == 'ours' else d['te'] <= EK.POS_M).to_numpy(bool)
        B.add(m, **common_rows(d, m, thr, ok, d['pos'].to_numpy(bool)))
    B.finish()


# ---- stage 2 loop closure (lc_eval.py) --------------------------------------------------------------------------------
def loop_closure(data, title, name):
    D = Dm.dataset(data)
    root = L.out_root(data)
    thr = json.loads(LE.thr_file(root).read_text())
    B = Bench(title, name, 3 if data == 'mulran' else 5)
    for m in order(list(LE.METHODS)):
        ds = [LE.load(root, m, s, 'lc', 'main') for s in LE.test_seqs(D)]
        ds = [LE.score_rows(D, d) for d in ds if d is not None]
        if not ds:
            continue
        d = pd.concat(ds, ignore_index=True)
        B.add(m, **common_rows(d, m, thr, d['top_ok'].to_numpy(bool), d['pos'].to_numpy(bool)))
    B.finish()


# ---- stage 2 multi-session (xs_eval.py rows; the curve definition of stage 1) -----------------------------------------
def multi_session(data, title, name, methods):
    D = Dm.dataset(data)
    root = X.out_root(data)
    thr = json.loads(XE.thr_file(root).read_text())
    B = Bench(title, name)
    for m in order(methods):
        ds = [XE.load(root, m, s, 'own') for _, s in XE.test_pairs(D)]
        ds = [XE.score_rows(D, d) for d in ds if d is not None]
        if not ds:
            continue
        d = pd.concat(ds, ignore_index=True)
        P = {s: D.poses(s) for s in d['seq'].unique()}
        if m.startswith('ours'):
            ok = np.array([isinstance(r.top_t, list) and
                           np.linalg.norm(np.asarray(r.top_t) - P[r.seq][r.frame][:3, 3]) <= 5.0
                           for r in d.itertuples()], bool)
        else:
            ok = (d['te'] <= 5.0).to_numpy(bool)
        B.add(m, **common_rows(d, m, thr, ok, d['pos5'].to_numpy(bool)))
    B.finish()


# ---- Oxford Spires (scripts/spires_baselines/evaluate.py, eval_fair.py) ----------------------------------------------
SP_ROWS = ('sc', 'bevplace', 'bevplace_ft', 'egonn', 'egonn_ft', 'std@s3', 'btc@g03', 'kiss_cpp')
SP_DEV = ('christ-church', 'keble-college', 'observatory-quarter')


def sp_label(m):
    import evaluate as E
    return E.name(m).replace(' (C++, stored map features)', '').replace(' [s3]', '').replace(' [g03]', '')


def spires(split):
    import common as C
    import evaluate as E
    thr = json.loads(E.THR.read_text())
    rows = lambda p: pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])  # noqa: E731
    B = Bench('Oxford Spires validation' if split == 'val' else 'Oxford Spires unseen site',
              'pr_spires_val' if split == 'val' else 'pr_spires_fair')
    for m in SP_ROWS:
        t = thr[f'{m}_sub']['threshold']
        if split == 'val':
            own, ctl = E.score_rows(E.load('val', m, 'sub', 'own')), [E.score_rows(E.load('val', m, 'sub', 'control'))]
        else:
            own = E.score_rows(rows(C.RUNS / 'fair' / f'{m}_sub_own_vs_{C.FAIR_SITE}.jsonl'))
            ctl = [E.score_rows(rows(C.RUNS / 'fair' / f'{m}_sub_own_vs_{s}.jsonl')) for s in SP_DEV]
        n_c = sum(len(d) for d in ctl)
        s = np.r_[np.where(own['has'], own['score'], np.nan),
                  *[np.where(d['has'], d['score'], np.nan) for d in ctl]].astype(float)
        okp = np.r_[(own['te'] <= E.PLACE_M).to_numpy(), np.zeros(n_c, bool)]
        okq = np.r_[pose_ok(own), np.zeros(n_c, bool)]
        acc = np.r_[*[(d['has'] & (d['score'] > t)).to_numpy(bool) for d in (own, *ctl)]]
        has = np.r_[*[d['has'].to_numpy(bool) for d in (own, *ctl)]]
        LAB[m] = sp_label(m)
        B.add(m, s, okp, okq, np.r_[np.ones(len(own), bool), np.zeros(n_c, bool)], has, acc, len(own),
              int((acc & okq).sum()), ls='--' if m.endswith('_ft') else '-')
    if split == 'val':
        f = E.ours_frame('val', 'sub')           # keeps no pose error: no trace of ours in the pose figure
        own = (f['form'] == 'own').to_numpy()
        s, okp = f['score'].to_numpy(float), (f['correct'] & own).to_numpy(bool)
        acc = f['accepted'].to_numpy(bool)
        okq, has, ft = np.zeros(len(f), bool), np.zeros(len(f), bool), None
    else:
        F = C.BENCH / 'fair'
        z = np.load(F / 'truth.npz', allow_pickle=True)
        T = dict(zip(z['uid'], z['T']))
        parts = [pd.read_pickle(F / 'hyps_C_own.pkl')] + [pd.read_pickle(F / f'hyps_C_on_{x}.pkl') for x in SP_DEV]
        s, okp, okq, acc = [], [], [], []
        for i, d in enumerate(parts):
            cnt = np.array([c[0] if len(c) else np.nan for c in d['count']], float)
            far = pd.to_numeric(d['count_far'], errors='coerce').fillna(0).to_numpy()
            nfa = pd.to_numeric(d['log10_nfa'], errors='coerce').to_numpy()
            s.append(np.where((cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan))
            ep, eq = [], []
            for r in d.itertuples():
                if i or not len(r.t):
                    ep.append(False)
                    eq.append(False)
                    continue
                Tg = T[r.uid]
                te = np.linalg.norm(np.asarray(r.t[0]) - Tg[:3, 3])
                Rq = np.asarray(r.R[0]) @ np.asarray(r.Rlev)     # hypothesis rotation applied to the levelled query
                ep.append(te <= 5.0)
                eq.append(te <= 2.0 and LE.rot_deg(Rq.T @ Tg[:3, :3]) <= 5.0)
            okp.append(np.array(ep, bool))
            okq.append(np.array(eq, bool))
            acc.append(d['accepted'].to_numpy(bool))
        s, okp, okq, acc = map(np.concatenate, (s, okp, okq, acc))
        has = np.isfinite(s)
        own = np.r_[np.ones(len(parts[0]), bool), np.zeros(len(s) - len(parts[0]), bool)]
        ft = int((acc & okq).sum())
    B.add('ours', s, okp, okq, own, has, acc, int(own.sum()), ft)
    B.finish()


def main():
    which = sys.argv[1:] or ['spires', 'kitti1', 'kitti_lc', 'mulran_lc', 'mulran_xs', 'nclt']
    if 'spires' in which:
        spires('fair')
        spires('val')
    if 'kitti1' in which:
        kitti_stage1()
    if 'kitti_lc' in which:
        loop_closure('kitti', 'KITTI loop closure', 'pr_kitti_lc')
    if 'mulran_lc' in which:
        loop_closure('mulran', 'MulRan loop closure', 'pr_mulran_lc')
    if 'mulran_xs' in which:
        multi_session('mulran', 'MulRan across sessions', 'pr_mulran_xs',
                      ['ours', 'bevplace', 'egonn', 'sc', 'std', 'btc'])
    if 'nclt' in which:
        multi_session('nclt', 'NCLT across sessions', 'pr_nclt',
                      ['ours', 'ours_scanner', 'bevplace', 'egonn', 'sc', 'std', 'btc'])
    out = ['| Figure | Method | Positives (recall denominator) | True positives at the marker | Answers at the marker | '
           'Found (2 m, 5 deg, every query) at the frozen point |', '|---|---|---|---|---|---|']
    out += [f'| {a} | {b} | {c:,} | {d:,} | {e:,} | {"-" if f is None else f"{f:,}"} |' for a, b, c, d, e, f in ROWS]
    (FIG / 'pr_markers.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
