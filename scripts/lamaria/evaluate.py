"""Evaluation of ours and of the OKVIS2-X loop closure on the LaMAria units (reads the pseudo ground truth).

  evaluate.py label ours/<variant> [unit ...]     per-query files eval/ours_<variant>/<unit>.jsonl
  evaluate.py label okvis [unit ...]              per-query files eval/okvis/<unit>.jsonl (from the log runs)
  evaluate.py table <method> [--split dev|report] [--kind within|across|control] [--units ...]

Labels (docs/lamaria_loop_closure.md): the answer of a query is found when it is within 0.5 m and 2 deg of the
expected answer of at least one reference, near when not found and within 2 m and 10 deg of one, wrong otherwise
(every answer to a query without a reference is wrong). Strict false answers = near + wrong; "wrong place" = wrong.
- ours: the answer is the IMU pose T in the map frame W; the expected answer of reference j is
  T_WS^map(t_j) T_GS^map(t_j)^-1 T_GS^q(t_i) (errors in map units, no scale correction);
- OKVIS2-X: the answer is the relative pose T_Sold_Snew of its candidate; the expected one is
  T_GS^map(t_old)^-1 T_GS^q(t_new) (the brief's form; the old keyframe need not be a reference).
Truth-scaled diagnosis (ORACLE, labelled): the truth translation in the expected answer times the local scale of the
map run (median chord ratio OKVIS / truth), the errors divided by it (columns te_s, re_s, label_s).
Place error (diagnosis of answers to queries without a reference): distance between the truth position the answer
implies (through the map keyframe nearest to the answer in W) and the query's truth position.

Per query: ``score`` = the score of the full sweep (ours: min(S, G) of the map-null rule; OKVIS: RANSAC inliers of its
best candidate), ``score2`` (ours: the test2 count s; OKVIS: DBoW score of the best-inlier candidate), ``fixed`` =
answer at the fixed setting of the method (ours: S >= 3 and G >= 3; OKVIS: its native gates), label of the sweep
answer and label of the fixed answer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import units as U  # noqa: E402

FOUND = (0.5, 2.0)
ERR_M = 5.0           # the error of every answer is measured against the map keyframes within this distance
NEAR = (2.0, 10.0)
EVAL = C.LAM / 'eval'


def rot_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(R).magnitude())


def run_scale(R: dict) -> float:
    ok = R['truth']
    s, _ = C.chord_scale(R['T_WS'][ok, :3, 3], R['T_GS'][ok, :3, 3], R['t_ns'][ok] * 1e-9, 10.0)
    return float(s)


def label_of(te: float, re: float) -> str:
    if not np.isfinite(te):
        return 'wrong'
    if te <= FOUND[0] and re <= FOUND[1]:
        return 'found'
    if te <= NEAR[0] and re <= NEAR[1]:
        return 'near'
    return 'wrong'


def best_error(T: np.ndarray, E: np.ndarray):
    """(te, re) of the expected answer E (k, 4, 4) that gives the best label, then the smallest translation error."""
    te = np.linalg.norm(E[:, :3, 3] - T[:3, 3], axis=1)
    re = rot_deg(np.einsum('kji,jl->kil', E[:, :3, :3], T[:3, :3]))
    rank = np.where((te <= FOUND[0]) & (re <= FOUND[1]), 0, np.where((te <= NEAR[0]) & (re <= NEAR[1]), 1, 2))
    i = np.lexsort((te, rank))[0]
    return float(te[i]), float(re[i])


class Ctx:
    """Unit, query run and map run with truth (evaluation only)."""

    def __init__(self, name: str):
        self.u = U.load(name)
        self.info = self.u['info']
        self.Q, self.M = U.run(self.info['query']), U.run(self.info['map'])
        self.s_m = run_scale(self.M)
        self.within = self.info['kind'] == 'within'
        mk = np.flatnonzero(self.M['truth'])
        self.mk = mk
        self.tree = cKDTree(self.M['T_WS'][mk, :3, 3])
        self.tree_g = cKDTree(self.M['T_GS'][mk, :3, 3])

    def refs(self, i: int) -> np.ndarray:
        return self.u['ref'][self.u['ref_ptr'][i]:self.u['ref_ptr'][i + 1]]

    def refs5(self, i: int) -> np.ndarray:
        """Map keyframes with truth within 5 m of the query's truth position (within a run: at least 60 s older, same
        segment): the poses against which the error of an answer is measured (the positive flag stays 2 m)."""
        k = int(self.u['q_kf'][i])
        near = np.asarray(self.tree_g.query_ball_point(self.Q['T_GS'][k, :3, 3], ERR_M), np.int64)
        r = self.mk[near] if len(near) else np.zeros(0, np.int64)
        if self.within and len(r):
            r = r[((self.Q['t_ns'][k] - self.M['t_ns'][r]) * 1e-9 >= U.GAP_S) & (self.M['seg'][r] == self.Q['seg'][k])]
        return np.sort(r)

    def expected(self, i: int, scaled: bool, r: np.ndarray | None = None) -> np.ndarray:
        """Expected answers (IMU pose in map W) of the references r (default: the references) of query i."""
        k = int(self.u['q_kf'][i])
        r = self.refs(i) if r is None else r
        rel = np.einsum('kij,jl->kil', C.inv(self.M['T_GS'][r]), self.Q['T_GS'][k])
        if scaled:
            rel[:, :3, 3] *= self.s_m
        return np.einsum('kij,kjl->kil', self.M['T_WS'][r], rel)

    def place_error(self, i: int, T: np.ndarray) -> tuple[float, float]:
        """Truth distance between the place the answer implies and the query; distance of the answer to that map
        keyframe (map units)."""
        k = int(self.u['q_kf'][i])
        cand = self.mk
        if self.within:
            cand = cand[(self.Q['t_ns'][k] - self.M['t_ns'][cand]) * 1e-9 >= U.GAP_S]
        if not len(cand):
            return float('nan'), float('nan')
        d = np.linalg.norm(self.M['T_WS'][cand, :3, 3] - T[:3, 3], axis=1)
        j = cand[int(np.argmin(d))]
        p_rel = self.M['T_WS'][j, :3, :3].T @ (T[:3, 3] - self.M['T_WS'][j, :3, 3]) / self.s_m
        implied = self.M['T_GS'][j, :3, :3] @ p_rel + self.M['T_GS'][j, :3, 3]
        return float(np.linalg.norm(implied - self.Q['T_GS'][k, :3, 3])), float(d.min())

    def query_info(self, i: int) -> dict:
        pos = bool(self.u['positive'][i])
        out = dict(query=int(i), t_ns=int(self.u['t_ns'][i]), positive=pos)
        if pos:
            out.update(ref_dist_m=float(self.u['ref_dist'][i]), ref_turn_deg=float(self.u['ref_turn_deg'][i]),
                       ref_gap_s=float(self.u['ref_gap_s'][i]),
                       direction='same' if self.u['ref_turn_deg'][i] < U.SAME_DEG else 'other')
        return out


def label_answer(te, re, positive: bool) -> str:
    """Label of an answer with a pose error: found (positive query) or found_outside (right loop outside the positive
    radius: on neither side of precision and recall), near, wrong; no error = wrong."""
    if te is None or not np.isfinite(te):
        return 'wrong'
    lab = label_of(te, re)
    return 'found_outside' if lab == 'found' and not positive else lab


def label_pose(ctx: Ctx, i: int, T: np.ndarray, out: dict, prefix: str = '') -> None:
    """Labels of an answer pose T (IMU in map W) of query i into ``out``: the pose error against the expected answers
    of the map keyframes within 5 m of the query (truth; within a run at least 60 s older), for every answer."""
    pos = bool(ctx.u['positive'][i])
    r5 = ctx.refs5(i)
    if len(r5):
        te, re = best_error(T, ctx.expected(i, False, r5))
        tes, res = best_error(T, ctx.expected(i, True, r5))
        tes /= ctx.s_m
        out.update({f'{prefix}te': te, f'{prefix}re': re, f'{prefix}label': label_answer(te, re, pos),
                    f'{prefix}te_s': tes, f'{prefix}re_s': res, f'{prefix}label_s': label_answer(tes, res, pos)})
    else:
        out.update({f'{prefix}te': None, f'{prefix}re': None, f'{prefix}label': 'wrong', f'{prefix}label_s': 'wrong'})
    pe, dm = ctx.place_error(i, T)
    out.update({f'{prefix}place_err_m': pe, f'{prefix}answer_to_map': dm})


def decide_ours(r: dict, decision: str):
    """(fixed, score) of a stored query of ours under a decision: 'A' (map-null rule A: S >= 3 and G >= 3; score
    min(S, G)), 'seqM' (agreement of consecutive answers, core/sequence_rule.py: at least M of the K previous answers
    agree within 0.5 m and 2 deg; score = agreeing answers + 0.1 x those agreeing within 0.25 m and 1 deg), 'A|seqM'
    (either; score: the sequence score, answers of rule A placed first with 10)."""
    a = bool(r.get('accepted'))
    sq = r.get('agree', 0) + 0.1 * r.get('agree_fine', 0)
    if decision == 'A':
        return a, float(min(r['S'], r['G']))
    m = int(decision.split('seq')[1])
    q = r.get('agree', 0) >= m
    if decision.startswith('A|'):
        return a or q, float(sq + (10.0 if a else 0.0))
    return q, float(sq)


def label_ours(variant: str, name: str, decision: str = 'A') -> list[dict]:
    ctx = Ctx(name)
    rows = []
    for line in open(C.LAM / 'ours' / variant / f'{name}.jsonl'):
        r = json.loads(line)
        i = int(r['query'])
        out = ctx.query_info(i)
        out.update(n=r.get('n', 0), block=r.get('block'))
        if 'T' in r:
            T = np.eye(4)
            T[:3] = np.asarray(r['T'])
            S, G = r['S'], r['G']
            fixed, score = decide_ours(r, decision)
            out.update(answer=True, fixed=bool(fixed), score=score, score2=float(r['s']), S=S, G=G, accepted_A=bool(r['accepted']),
                       agree=r.get('agree'), agree_fine=r.get('agree_fine'),
                       s=r['s'], g=r['g'], theta=r.get('theta'), delta=r.get('delta'), null_views=r.get('null_views'),
                       T=np.round(T[:3], 5).tolist())
            label_pose(ctx, i, T, out)
        else:
            out.update(answer=False, fixed=False, score=None, score2=None, label=None)
        rows.append(out)
    return rows


# ---- OKVIS2-X: the loop-closure log of the log runs -------------------------------------------------------------
LOG_COLS = ['kind', 'component', 'frame_id', 't_ns', 'is_keyframe', 'old_id', 'old_t_ns', 'dbow', 'native_set', 'matches',
            'points', 'correspondences', 'ransac_inliers', 'ransac_ratio', 'distinctiveness', 'final_inliers',
            'final_ratio', 'stage', 'pass_fixed', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw']


def okvis_log(seq: str) -> tuple[pd.DataFrame, list[str]]:
    d = C.WORK / seq / 'log' / 'raw'
    lg = pd.read_csv(d / 'lc_log.csv')
    comps = (d / 'lc_log_info.txt').read_text().split('components:')[1].split()
    return lg, comps


DRIFT_PCT = 5.0     # drift_percentage_heuristic of okvis_config.py


def drift_budget(seq: str, lg: pd.DataFrame) -> np.ndarray:
    """The heuristic consistency test of ViSlamBackend::attemptLoopClosure (okvis_ceres/src/ViSlamBackend.cpp, about
    lines 2489-2612) offline, for VIO mode (no earlier closure, so every state is its own step), per log row:
    states = the old keyframe, the keyframes of the run between it and the new frame, the new frame (the pose-graph
    states of the real-time graph; the few non-keyframe states of the real-time window before the new frame are not
    in the outputs and are left out), at their causal estimates (causal_trajectory.csv of the log run). numSteps =
    states - 1; path = sum of the step lengths; T_WSj_new = T_WS(old) T_Sold_Snew; the rotation of
    T_WSj_new T_WSj_old^-1 is spread evenly over the steps and the chain is propagated; pass when
    |T_WSj_new.r - propagated.r| / path <= 5%/100 + 0.02 |sum of steps| / path + 0.08 / sqrt(numSteps) and
    angle(T_WSj_new.q, T_WSj_old.q) / numSteps <= 0.0004 + 0.004 / sqrt(numSteps). The test on the uncertainty of
    the relative pose (3 sigma from the information matrix H) is not modelled: the log does not hold H."""
    from scipy.spatial.transform import Rotation as Rot
    tr = pd.read_csv(C.WORK / seq / 'log' / 'raw' / 'causal_trajectory.csv').drop_duplicates('state_id', keep='last')
    tr = tr.sort_values('state_id').reset_index(drop=True)
    sid = tr['state_id'].to_numpy(np.int64)
    P = C.T_of(tr[['px', 'py', 'pz']].to_numpy(float), tr[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    kf = np.flatnonzero(tr['is_keyframe'].to_numpy() == 1)
    rel = C.T_of(lg[['px', 'py', 'pz']].to_numpy(float), lg[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    out = np.zeros(len(lg), bool)
    for r, (o, n) in enumerate(zip(lg['old_id'].to_numpy(np.int64), lg['frame_id'].to_numpy(np.int64))):
        io, inew = np.searchsorted(sid, o), np.searchsorted(sid, n)
        if io >= len(sid) or inew >= len(sid) or sid[io] != o or sid[inew] != n:
            continue
        chain = np.r_[io, kf[(kf > io) & (kf < inew)], inew]
        Ts = P[chain]
        steps = len(chain) - 1
        if steps < 1:
            continue
        dist2 = float(np.linalg.norm(np.diff(Ts[:, :3, 3], axis=0), axis=1).sum())
        vec = Ts[-1, :3, 3] - Ts[0, :3, 3]
        T_new = Ts[0] @ rel[r]
        R_ww = Rot.from_rotvec(Rot.from_matrix(T_new[:3, :3] @ Ts[-1, :3, :3].T).as_rotvec() / steps).as_matrix()
        R, t = Ts[0, :3, :3].copy(), Ts[0, :3, 3].copy()
        for k in range(1, len(chain)):           # T_WS = T_WW * T_WS * T_SS, T_SS = T_prev^-1 T_k
            R_ss = Ts[k - 1, :3, :3].T @ Ts[k, :3, :3]
            t_ss = Ts[k - 1, :3, :3].T @ (Ts[k, :3, 3] - Ts[k - 1, :3, 3])
            t = R_ww @ (R @ t_ss + t)
            R = R_ww @ R @ R_ss
        rel_pos = float(np.linalg.norm(T_new[:3, 3] - t)) / max(dist2, 1e-12)
        rel_ori = float(Rot.from_matrix(T_new[:3, :3].T @ Ts[-1, :3, :3]).magnitude()) / steps
        out[r] = (rel_pos <= DRIFT_PCT / 100 + 0.02 * float(np.linalg.norm(vec)) / max(dist2, 1e-12) + 0.08 / np.sqrt(steps)
                  and rel_ori <= 0.0004 + 0.004 / np.sqrt(steps))
    return out


def label_okvis(name: str, budget: bool = True) -> list[dict]:
    """OKVIS2-X answers of a unit. budget (main row): only candidates that also pass the drift budget of
    attemptLoopClosure (drift_budget) are answers, and the fixed answer of a frame is the first candidate of the
    native order that passes the native gates and the budget (the native code tries the next candidate after an
    unsuccessful attemptLoopClosure). budget = False: native gates only (second row)."""
    ctx = Ctx(name)
    info = ctx.info
    lg, comps = okvis_log(info['query'])
    if info['kind'] == 'within':
        lg = lg[lg['kind'] == 0]
    else:
        if info['map'] not in comps:
            raise ValueError(f"{name}: no component {info['map']} in the log run of {info['query']}")
        lg = lg[(lg['kind'] == 1) & (lg['component'] == comps.index(info['map']))]
    lg = lg[lg['stage'] == 5].sort_values(['t_ns'], kind='stable').reset_index(drop=True)
    if budget:
        ok = drift_budget(info['query'], lg)
        lg = lg[ok].reset_index(drop=True)
    t = lg['t_ns'].to_numpy(np.int64)
    # truth of the new frames (query run) and of the old keyframes (map run)
    T_new, ok_new = U.truth_at(ctx.Q, t)
    T_old, ok_old = U.truth_at(ctx.M, lg['old_t_ns'].to_numpy(np.int64))
    rel = C.T_of(lg[['px', 'py', 'pz']].to_numpy(float), lg[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    # the map run's causal pose of the old keyframe (reference form, diagnosis)
    kt = {int(v): j for j, v in enumerate(ctx.M['t_ns'])}
    rows = []
    for i in range(len(ctx.u['q_kf'])):
        ti = int(ctx.u['t_ns'][i])
        a, b = np.searchsorted(t, ti - 1_000_000_000, side='right'), np.searchsorted(t, ti, side='right')
        out = ctx.query_info(i)
        if a == b:
            out.update(answer=False, fixed=False, score=None, score2=None, label=None)
            rows.append(out)
            continue
        w = lg.iloc[a:b]
        best = a + int(np.lexsort((-w['dbow'].to_numpy(), -w['ransac_inliers'].to_numpy()))[0])
        fx = np.flatnonzero(w['pass_fixed'].to_numpy() == 1)
        out.update(answer=True, score=float(lg.at[best, 'ransac_inliers']), score2=float(lg.at[best, 'dbow']),
                   fixed=bool(len(fx)), candidates=int(b - a))
        sel = {'': best}
        if len(fx):
            # the native answer: per frame the first passing candidate of the native order; the latest such frame
            last_t = w['t_ns'].to_numpy()[fx].max()
            sel['fixed_'] = a + int(fx[w['t_ns'].to_numpy()[fx] == last_t][0])
        for prefix, j in sel.items():
            row = lg.loc[j]
            out.update({f'{prefix}frame_t_ns': int(row['t_ns']), f'{prefix}old_t_ns': int(row['old_t_ns']),
                        f'{prefix}inliers': int(row['ransac_inliers']), f'{prefix}dbow': float(row['dbow']),
                        f'{prefix}rel': np.round(rel[j][:3], 5).tolist()})
            if ok_new[j] and ok_old[j]:
                E = C.inv(T_old[j][None])[0] @ T_new[j]
                te = float(np.linalg.norm(rel[j][:3, 3] - E[:3, 3]))
                re = float(rot_deg(E[:3, :3].T @ rel[j][:3, :3]))
                Es = E.copy()
                Es[:3, 3] *= ctx.s_m
                tes = float(np.linalg.norm(rel[j][:3, 3] - Es[:3, 3])) / ctx.s_m
                pos = bool(ctx.u['positive'][i])
                out.update({f'{prefix}te': te, f'{prefix}re': re, f'{prefix}label': label_answer(te, re, pos),
                            f'{prefix}te_s': tes, f'{prefix}label_s': label_answer(tes, re, pos)})
            else:
                out.update({f'{prefix}te': None, f'{prefix}re': None, f'{prefix}label': 'wrong',
                            f'{prefix}label_s': 'wrong'})
            # place error of the answer: the map run's causal pose of the old keyframe times the relative pose
            jo = kt.get(int(row['old_t_ns']))
            if jo is not None:
                pe, _ = ctx.place_error(i, ctx.M['T_WS'][jo] @ rel[j])
                out[f'{prefix}place_err_m'] = pe
        rows.append(out)
    return rows


# ---- tables ---------------------------------------------------------------------------------------------------
def r100(right: np.ndarray, false: np.ndarray, sc: np.ndarray, total: int):
    """Recall at 100% precision with the score swept (scripts/lidar_benchmarks/u_test_eval.r100)."""
    sys.path.insert(0, str(HERE.parents[0] / 'lidar_benchmarks'))
    try:
        from u_test_eval import r100 as R
    except Exception:              # the module reads files of the LiDAR benchmark at import; the same function
        R = None
    if R is not None:                # u_test_eval.r100 gives percent (one decimal)
        v = R(right, false, sc, total)
        return None if v is None else v / 100.0
    if total == 0:
        return None
    o = np.argsort(-sc, kind='stable')
    sc, right, false = sc[o], right[o], false[o]
    best, tp, i = 0, 0, 0
    while i < len(sc) and np.isfinite(sc[i]):
        j = i
        while j < len(sc) and sc[j] == sc[i]:
            j += 1
        if false[i:j].any():
            break
        tp += int(right[i:j].sum())
        best = tp
        i = j
    return best / total


def pr_curve(d: pd.DataFrame, score: str = 'score', strict: bool = True):
    """(recall, precision) of the sweep: answers ordered by score; false = near + wrong (strict) or wrong only."""
    a = d[d['answer'] & d[score].notna() & (d['label'] != 'found_outside')].sort_values(score, ascending=False,
                                                                                         kind='stable')
    found = (a['label'] == 'found').to_numpy()
    false = (a['label'].isin(['near', 'wrong']) if strict else (a['label'] == 'wrong')).to_numpy()
    pos = int(d['positive'].sum())
    tp, fp = np.cumsum(found), np.cumsum(false)
    rec = tp / max(pos, 1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    return rec, prec, a[score].to_numpy()


def summary(d: pd.DataFrame) -> dict:
    pos = int(d['positive'].sum())
    fx = d[d['fixed']]
    lab = fx.get('fixed_label', fx['label']) if 'fixed_label' in fx else fx['label']
    f, n, w = int((lab == 'found').sum()), int((lab == 'near').sum()), int((lab == 'wrong').sum())
    fo = int((lab == 'found_outside').sum())
    sc = pd.to_numeric(d['score'], errors='coerce').fillna(-np.inf).to_numpy()
    lab_s = d['label'].fillna('none').to_numpy()
    rs = r100(lab_s == 'found', np.isin(lab_s, ['near', 'wrong']), sc, pos) if pos else None
    rw = r100(lab_s == 'found', lab_s == 'wrong', sc, pos) if pos else None
    pe = pd.to_numeric(fx['fixed_place_err_m'], errors='coerce') if 'fixed_place_err_m' in fx else \
        pd.Series(np.nan, index=fx.index)
    out = dict(queries=int(len(d)), positives=pos, answers_fixed=int(len(fx)), found=f, near=n, wrong=w,
               false_strict=n + w, wrong_place=w, found_outside_positive_radius=fo,
               # diagnosis: the place the answer implies, through the map keyframe nearest to it (truth)
               wrong_place_err_over_2m=int(((lab == 'wrong') & ~(pe <= 2.0)).sum()),
               wrong_negative_right_place=int(((lab == 'wrong') & (pe <= 2.0)).sum()),
               recall_fixed=round(f / pos, 4) if pos else None,
               precision_fixed_strict=round(f / (f + n + w), 4) if f + n + w else None,
               precision_fixed_near_neither=round(f / (f + w), 4) if f + w else None,
               recall_at_100p_strict=None if rs is None else round(rs, 4),
               recall_at_100p_near_neither=None if rw is None else round(rw, 4))
    for name, g in (('found', lab == 'found'), ('near', lab == 'near')):
        ct, cr = ('fixed_te', 'fixed_re') if 'fixed_te' in fx else ('te', 're')
        if ct not in fx or cr not in fx:
            continue
        te = pd.to_numeric(fx.loc[g, ct], errors='coerce').dropna()
        re = pd.to_numeric(fx.loc[g, cr], errors='coerce').dropna()
        if len(te):
            out[f'{name}_te_m_median_p90'] = [round(float(te.median()), 3), round(float(te.quantile(0.9)), 3)]
            out[f'{name}_re_deg_median_p90'] = [round(float(re.median()), 2), round(float(re.quantile(0.9)), 2)]
    if 'agree' in d:                 # chance level of the sequence rule: agreeing earlier answers of queries without a reference
        neg = d[~d['positive'] & d['answer']]
        ag = pd.to_numeric(neg['agree'], errors='coerce').fillna(0)
        out.update({f'negatives_agree_ge{m}': int((ag >= m).sum()) for m in (1, 2, 3)})
        out['negatives_with_answer'] = int(len(neg))
    if pos and 'direction' in d:
        for dirn in ('same', 'other'):
            g = d['positive'] & (d['direction'] == dirn)
            if g.any():
                out[f'positives_{dirn}'] = int(g.sum())
                out[f'found_{dirn}'] = int((g & d['fixed'] & (lab.reindex(d.index) == 'found')).sum())
    return out


def method_name(variant: str, decision: str = 'A') -> str:
    return 'ours_' + variant + ('' if decision == 'A' else '_' + decision.replace('|', 'or'))


def write(method: str, name: str, rows: list[dict]) -> None:
    od = EVAL / method
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f'{name}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda v: float(v) if isinstance(v, np.floating) else int(v)) + '\n')


def load(method: str, name: str) -> pd.DataFrame:
    d = pd.read_json(EVAL / method / f'{name}.jsonl', lines=True)
    if 'fixed_label' not in d and 'label' in d:      # ours: the fixed answer is the sweep answer when accepted
        d['fixed_label'] = d['label']
        d['fixed_te'], d['fixed_re'] = d.get('te'), d.get('re')
        d['fixed_place_err_m'] = d.get('place_err_m')
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['label', 'table'])
    ap.add_argument('method')
    ap.add_argument('units', nargs='*')
    ap.add_argument('--split', default=None)
    ap.add_argument('--kind', default=None)
    a = ap.parse_args()
    names = a.units or [p.stem for p in sorted(C.UNITS.glob('*.json'))]
    if a.cmd == 'label':
        for name in names:
            if a.method.startswith('ours/'):
                spec = a.method.split('/', 1)[1]
                variant, decision = (spec.split(':') + ['A'])[:2]
                src = C.LAM / 'ours' / variant / f'{name}.jsonl'
                if not src.exists():
                    continue
                rows = label_ours(variant, name, decision)
                write(method_name(variant, decision), name, rows)
            else:
                info = U.load(name)['info']
                if not (C.WORK / info['query'] / 'log' / 'raw' / 'lc_log.csv').exists():
                    continue
                try:
                    write('okvis_native', name, label_okvis(name, budget=False))     # native gates only
                    rows = label_okvis(name, budget=True)                            # main row: + drift budget
                except ValueError as e:
                    print(e)
                    continue
                write('okvis', name, rows)
            print(name, json.dumps(summary(pd.DataFrame(rows).assign(
                fixed_label=lambda x: x.get('fixed_label', x['label']))) if rows else {}))
        return
    rows = []
    for name in names:
        f = EVAL / a.method / f'{name}.jsonl'
        info = json.loads((C.UNITS / f'{name}.json').read_text())
        if not f.exists() or (a.split and info['split'] != a.split) or (a.kind and info['kind'] != a.kind):
            continue
        d = load(a.method, name)
        s = summary(d)
        rows.append(dict(unit=name, kind=info['kind'], split=info['split'], **s))
        print(json.dumps(rows[-1]))


if __name__ == '__main__':
    main()
