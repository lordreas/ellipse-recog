"""Decision from the map ("map null", docs/map_null.md "Freeze", sections 5, 13 and 15): thresholds read from the map.

The map statistics come from the map-only step: every view of the map runs as a query against the same map; the
count check scores the hypotheses of the view; those within ``EXCLUSION_RADIUS`` of the view (of any keyframe of its
window for accumulated views) are the view's own place and are dropped. Per view: the best excess count of the first
``CANDIDATES`` remaining hypotheses and its lead over the best excess at another place (more than ``OTHER_PLACE``
away). Per map and statistic a tail model above the ``TAIL_QUANTILE`` value (u, sigma, m: 24 bytes for both
statistics) gives the probability that a wrong place of this map reaches a value. A query is answered iff both
probabilities are at most ``EPS``; a map whose views give no tail (no view, or no view above the quantile) never
answers, and the accumulated query needs ``MIN_VIEWS_ACC`` views. Third test (from 2026-12-29): the same tail model fitted to F of the views (``f_tail``); a query is
answered iff S, G and Fc all reach -log10 EPS (``decide_f``).

Inside the engine (2026-12-30): ``MapStatistics`` holds one map's statistics for one query mode (single scan, or
with earlier scans), is stored in the map folder and decides a query (answer or refusal with S, G, O, F, Fc and the
score min(S, G, Fc)); ``union_decision`` is the union rule (single scan first). ``methods/ours_gpu.py`` reads the
statistics at map load and applies them in ``localize``, ``localize_earlier`` and ``localize_union``.

Moved here unchanged from scripts/lidar_benchmarks/map_null.py on 2026-12-23 (names there: DROP, TOP, Q_TAIL,
SIG_MIN, MIN_VIEWS, EPS, ACC_*, file_rule, acc_views, tail_model, tail_p, level; the script keeps these names).
Removed on 2026-12-31 (no answer changed on the development rows, docs/proof/removals_final.md): the floor 0.25 of the
tail scale, the case "no view above u" (sigma = 1, m = 1; now a refusal), the 20-view minimum of the single scan (now
the guard of one view).
"""
from __future__ import annotations

import numpy as np

EXCLUSION_RADIUS = 30.0      # map-only step: hypotheses within this of the view are the same place (m)
CANDIDATES = 5               # the rule's candidates: the first hypotheses after the exclusion
OTHER_PLACE = 5.0            # lead: best excess at a hypothesis more than this away horizontally from the pick (m)
TAIL_QUANTILE = 0.9          # tail model above this quantile of the map's wrong-place values
MIN_VIEWS = 1                # guard: no tail from an empty sample (single scan; was 20 until 2026-12-31)
MIN_VIEWS_ACC = 100          # the same for the accumulated query (docs/map_null.md section 15)
EPS = 1e-3                   # allowed false-answer rate, for the excess count, the lead and the third test F
# third test (calibrated, user decision 2026-12-29, docs/final_design_f.md "Calibrated third test"): Fc >= -log10 EPS,
# Fc = -log10 P_F(F), P_F = the tail model of F over the map's views at their wrong pick. The hand-set level 3.7 of
# 2026-12-24 is no longer part of the decision.

# window of the accumulated query and of the accumulated map views (lc.Accum; docs/unified_method.md section B):
# one earlier view every WINDOW_STEP metres of path back to WINDOW_LENGTH, the WINDOW_CORNERS strongest corners of
# each earlier view, at most WINDOW_MAX landmarks
WINDOW_STEP, WINDOW_LENGTH, WINDOW_CORNERS, WINDOW_MAX = 10.0, 60.0, 64, 2000


def window_keyframes(kf_pos, j):
    """Map keyframes at 10, 20, ..., 60 m of path before keyframe j (lc.Accum.views on the map keyframes)."""
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kf_pos, axis=0), axis=1))]
    out, mark = [], WINDOW_STEP
    for k in range(j - 1, -1, -1):
        d = path[j] - path[k]
        if d > WINDOW_LENGTH + 1e-9:
            break
        if d >= mark:
            out.append(k)
            mark += WINDOW_STEP
    return out


def view_statistics(z, drop=EXCLUSION_RADIUS, top=CANDIDATES, window=False):
    """The rule on every view of one map-only file, as on a query outside the map: the first `top` hypotheses farther
    than `drop` from the view. Returns best count, lead over the best other place (> 5 m from the pick), distance of
    the pick from the view, and the count of the best hypothesis within 2 m of the view (the view's own place).
    window: accumulated views; the place of a view is its whole window (the keyframe and its earlier views at 10-60 m
    of path), so the hypotheses within `drop` of any keyframe of the window are dropped."""
    best, lead, dpick, selfc, objp = [], [], [], [], []
    kfp = z['kf'] if window else None
    ob = z['obj'] if 'obj' in getattr(z, 'files', z) else np.full(np.shape(z['score']), np.nan)
    for j, sc, t, p, oc in zip(z['view'], z['score'], z['t'], z['pos'], ob):
        d = np.hypot(*(t[:, :2] - p[:2]).T)
        if window:
            w = kfp[[int(j)] + window_keyframes(kfp, int(j))][:, :2]
            dw = np.min(np.hypot(t[:, None, 0] - w[None, :, 0], t[:, None, 1] - w[None, :, 1]), axis=1)
        else:
            dw = d
        fin = np.isfinite(sc)
        own = fin & (d <= 2.0)
        selfc.append(sc[own].max() if own.any() else np.nan)
        ok = fin & (dw > drop)
        s, tt, dd, oo = sc[ok][:top], t[ok][:top], d[ok][:top], oc[ok][:top]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), dpick.append(np.nan), objp.append(np.nan)
            continue
        i = int(np.argmax(s))
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > OTHER_PLACE
        o[i] = False
        best.append(s[i]), lead.append(s[i] - (s[o].max() if o.any() else 0.0)), dpick.append(dd[i])
        objp.append(oo[i])
    # obj: the object-only excess count of the view's wrong pick (third test F, section 17; NaN in files without it)
    return dict(best=np.array(best), lead=np.array(lead), dpick=np.array(dpick), self=np.array(selfc),
                obj=np.array(objp))


class NoTail(ValueError):
    """The views give no tail model: no finite sample, or no sample above the quantile u (the mean excess and the
    Lomax tail are undefined). Guard, not a tuned value: such a map gives no answer."""


def tail_model(smp, q=TAIL_QUANTILE):
    """Tail of one map statistic from the map's views: threshold u (quantile q), mean excess sigma, number of
    exceedances m, sorted samples. 12 bytes per statistic are enough on the robot: u, sigma, m (float32). Raises
    ``NoTail`` when there is no finite sample or no sample above u (sigma > 0 whenever m >= 1)."""
    smp = np.sort(smp[np.isfinite(smp)])
    if not len(smp):
        raise NoTail('tail_model: no finite sample (map without views, or a file without this statistic)')
    u = float(np.quantile(smp, q))
    ex = smp[smp > u] - u
    if not len(ex):
        raise NoTail('tail_model: no sample above the quantile u; the tail cannot be fitted')
    return dict(u=u, sigma=float(ex.mean()), m=len(ex), q=q, smp=smp)


def tail_p(x, t, kind='lomax'):
    """Probability that a wrong place of the map reaches x. Below u: the empirical share of views ((r + 1) / (V + 1)).
    Above u: (1 - q) times the exponential tail ('exp', plug-in scale) or its predictive form for a scale estimated from
    m exceedances ('lomax': (1 + (x - u) / (m sigma))^-m, heavier when the map has few views). Above u only u, sigma
    and m are used (the stored map values)."""
    smp, q, u, sg, m = t['smp'], t['q'], t['u'], t['sigma'], t['m']
    x = np.asarray(x, float)
    V = len(smp)
    emp = (V - np.searchsorted(smp, x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        tail = (1 - q) * (np.exp(-(x - u) / sg) if kind == 'exp' else (1 + (x - u) / (m * sg)) ** (-m))
    p = np.where(x > u, tail, emp)
    return np.where(np.isfinite(x), p, 1.0)


def level(t, eps=EPS, kind='lomax'):
    """The count at which tail_p reaches eps (the threshold that the map gives)."""
    r = eps / (1 - t['q'])
    return t['u'] + (t['m'] * t['sigma'] * (r ** (-1 / t['m']) - 1) if kind == 'lomax' else -t['sigma'] * np.log(r))


def decide(s, g, tail_best, tail_lead, eps=EPS):
    """The two-test decision (the design until 2026-12-24; kept so that stored rows can be reproduced):
    S = -log10 P0(excess >= s), G = -log10 P0(lead >= g) and the answer (both probabilities at most eps)."""
    S = -np.log10(tail_p(s, tail_best))
    G = -np.log10(tail_p(g, tail_lead))
    return S, G, (S >= -np.log10(eps)) & (G >= -np.log10(eps))


def fisher(*L):
    """Fisher combination of independent tests given as L_i = -log10 p_i. Two tests: q = p_1 p_2 and the combined
    probability p = q (1 - ln q) (the chance that the product of two independent uniform p values is at most q);
    returns -log10 p."""
    x = np.sum(np.asarray(L, float), axis=0) * np.log(10)        # -ln q
    return -np.log10(np.exp(-x) * (1 + x))


def object_tail(views):
    """Tail models of the third test from the map's views (``view_statistics(...)``: 'obj', and 'best' for F):
    the tail model of the object count at the views' wrong picks (finite values), with the key 'f' holding the tail
    model of F over the views (``f_tail``; None if the views carry no count 'best' or no view has both values).
    Raises if the views carry no object count (map-only file made before the third test). Works on stored map-only
    files: F of the views is computed from the stored per-view values, no new map-only step is needed."""
    ob = np.asarray(views['obj'], float)
    if not np.isfinite(ob).any():
        raise ValueError('map statistics without object counts: no third test possible (rebuild the map-only file)')
    t = tail_model(ob[np.isfinite(ob)])
    t['f'] = f_tail(views) if 'best' in views else None
    return t


def f_tail(views):
    """Tail model of F over the map's views (third test, calibrated; user decision 2026-12-29): per view with a finite
    count b and object count o_view at its wrong pick, S_v = -log10 P_b(b), O_v = -log10 P_o(o_view) under the map's
    tail models of b and o_view (fitted to the same views), F_v = fisher(S_v, O_v); P_F = tail_model(F_v), the same
    model as for every other statistic. Returns None if no view has both values. Forests (every landmark an object,
    o_view = b): no special case; F_v = fisher(S_v, S_v) and the rule is the same."""
    b = np.asarray(views['best'], float)
    ob = np.asarray(views['obj'], float)
    ok = np.isfinite(b) & np.isfinite(ob)
    if not ok.any():
        return None
    tb, to = tail_model(b[np.isfinite(b)]), tail_model(ob[np.isfinite(ob)])
    fv = fisher(-np.log10(tail_p(b[ok], tb)), -np.log10(tail_p(ob[ok], to)))
    return tail_model(fv)


def pick_value(values, pick):
    """The value of the picked candidate from a per-candidate list of the engine (lm_score, lm_obj); NaN if none."""
    if values is None or pick is None or (isinstance(pick, float) and np.isnan(pick)) or not hasattr(values, '__len__'):
        return np.nan
    return float(values[int(pick)])


def decide_f(s, g, o, tail_best, tail_lead, tail_obj, eps=EPS, tail_f=None):
    """The decision of the final design from 2026-12-29 (calibrated third test; docs/final_design_f.md "Calibrated
    third test (2026-12-29)"): the two tests of ``decide`` and the third test Fc >= -log10 eps.
    F = -log10[q (1 - ln q)], q = P_b(s) P_o(o): the Fisher combination of the count evidence S and the object
    evidence O = -log10 P_o(o) (P_o: tail model of the map views' object count at their wrong pick). Fc = -log10 P_F(F),
    P_F: the same tail model fitted to F of the map's views (``f_tail``; ``tail_obj['f']`` unless ``tail_f`` is
    given). One eps for all three tests; no hand-set level. No silent refusal (docs/proof/design_changes_review.md
    finding 2): a query that passes S and G without an object count (NaN o), or a map without object-count or F
    statistics, raises ValueError; the caller must count such queries in a class of their own ("no statistic"), never
    as refused by the third test. Returns S, G, O, F, Fc and the answer. Score of the row for precision-recall sweeps:
    ``row_score(S, G, Fc)``."""
    S, G, ok = decide(s, g, tail_best, tail_lead, eps)
    o = np.asarray(o, float)
    if tail_obj is None or not len(tail_obj['smp']):
        raise ValueError('decide_f: no object-count statistics of the map (map-only file without obj?)')
    if tail_f is None:
        tail_f = tail_obj.get('f')
    if tail_f is None:
        raise ValueError('decide_f: no tail model of F over the map views (object_tail of views without best?)')
    miss = ok & ~np.isfinite(o)
    if np.any(miss):
        raise ValueError(f'decide_f: {int(np.sum(miss))} queries pass S and G without an object count')
    O = -np.log10(tail_p(np.where(np.isfinite(o), o, -np.inf), tail_obj))
    F = fisher(S, O)
    Fc = -np.log10(tail_p(F, tail_f))
    return S, G, O, F, Fc, ok & (Fc >= -np.log10(eps))


def row_score(S, G, Fc):
    """One score per row for precision-recall sweeps of the final design: min(S, G, Fc) (the decision is score >= 3)."""
    return np.minimum(np.minimum(S, G), Fc)


# ---- the decision inside the engine (2026-12-30) -------------------------------------------------------------------
class MapStatistics:
    """The statistics of one map for one query mode (single scan, or with earlier scans), as the engine keeps them: the
    per-view values of the map-only step at the views' wrong pick (best excess count b, lead l, object count o) and the
    tail models fitted to them (P_b, P_l, P_o and P_F of the third test). ``min_views``: fewer views give no answer
    (``MIN_VIEWS`` = 1 single scan, a guard; ``MIN_VIEWS_ACC`` with earlier scans); views that give no tail model
    (``NoTail``) give no answer either. Built by ``from_views`` (the output of
    ``view_statistics``, or any dict of best, lead, obj), stored in the map folder by ``save`` (``FILES``) and read by
    the method at map load. No ground truth is read."""

    FILES = {'single': 'map_statistics.npz', 'earlier': 'map_statistics_earlier.npz'}

    def __init__(self, best, lead, obj, min_views: int = MIN_VIEWS, eps: float = EPS):
        best, lead, obj = (np.asarray(v, float) for v in (best, lead, obj))
        ok = np.isfinite(best)                       # views with a wrong hypothesis (as the scripts' bg / tails)
        self.best, self.lead, self.obj = best[ok], lead[ok], obj[ok]
        self.views, self.min_views, self.eps = int(ok.sum()), int(min_views), float(eps)
        self.tb = self.tl = self.to = None
        if self.views and self.views >= self.min_views:
            try:
                tb, tl = tail_model(self.best), tail_model(self.lead)
                to = object_tail(dict(best=self.best, obj=self.obj)) if np.isfinite(self.obj).any() else None
            except NoTail:                           # guard: no tail model from these views, no answer
                tb = tl = to = None
            self.tb, self.tl, self.to = tb, tl, to

    @classmethod
    def from_views(cls, views: dict, min_views: int = MIN_VIEWS, eps: float = EPS) -> 'MapStatistics':
        return cls(views['best'], views['lead'], views.get('obj', np.full(np.shape(views['best']), np.nan)),
                   min_views, eps)

    @classmethod
    def from_view_file(cls, path, window: bool = False, min_views: int | None = None) -> 'MapStatistics':
        """From a map-only file of the map-only step (``map_null.run_views``); ``window``: views with earlier scans
        (exclusion of their whole window, ``MIN_VIEWS_ACC``)."""
        mv = (MIN_VIEWS_ACC if window else MIN_VIEWS) if min_views is None else min_views
        return cls.from_views(view_statistics(np.load(path), window=window), mv)

    def save(self, path) -> None:
        np.savez(path, best=self.best, lead=self.lead, obj=self.obj, min_views=self.min_views, eps=self.eps)

    @classmethod
    def load(cls, path) -> 'MapStatistics':
        z = np.load(path)
        return cls(z['best'], z['lead'], z['obj'], int(z['min_views']), float(z['eps']))

    def decide_many(self, s, g, o) -> dict:
        """The decision of the final design for arrays of queries: s = excess count of the pick, g = its lead, o =
        object count of the pick (the engine's lm_score[lm_pick], lm_margin, lm_obj[lm_pick]). Answer iff S, G and Fc
        all reach -log10 eps (``decide_f``). Returns arrays answer, S, G, O, F, Fc, score = min(S, G, Fc) and reason:
        'answer', 'refused' (a test below the level), 'no hypothesis' (s not finite), 'few views' (a map with fewer
        than ``min_views`` views or views without a tail model: no answer, score -inf). The score stays for
        precision-recall sweeps."""
        s, g, o = (np.atleast_1d(np.asarray(v, float)) for v in (s, g, o))
        n = len(s)
        out = dict(answer=np.zeros(n, bool), **{k: np.full(n, np.nan) for k in ('S', 'G', 'O', 'F', 'Fc')},
                   score=np.full(n, -np.inf), reason=np.full(n, 'few views', dtype=object))
        if self.tb is None:
            return out
        hyp = np.isfinite(s)
        out['reason'][~hyp] = 'no hypothesis'
        if hyp.any():
            S, G, O, F, Fc, ok = decide_f(s[hyp], g[hyp], o[hyp], self.tb, self.tl, self.to, self.eps)
            for k, v in (('S', S), ('G', G), ('O', O), ('F', F), ('Fc', Fc)):
                out[k][hyp] = v
            out['answer'][hyp] = ok
            out['score'][hyp] = row_score(S, G, Fc)
            out['reason'][hyp] = np.where(ok, 'answer', 'refused')
        return out

    def decide(self, s, g, o) -> dict:
        """``decide_many`` for one query: dict(answer, S, G, O, F, Fc, score, reason) of Python scalars."""
        d = self.decide_many([s], [g], [o])
        return dict(answer=bool(d['answer'][0]), reason=str(d['reason'][0]),
                    **{k: float(d[k][0]) for k in ('S', 'G', 'O', 'F', 'Fc', 'score')})


def engine_values(lm_score, lm_pick, lm_margin, lm_obj):
    """(s, g, o) of a query from the engine's count check: excess count and object count of the pick, and its lead
    (-inf, -inf, nan without a hypothesis)."""
    if lm_score is None or lm_pick is None or len(np.atleast_1d(lm_score)) == 0:
        return -np.inf, -np.inf, np.nan
    p = int(np.asarray(lm_pick))
    return float(np.asarray(lm_score)[p]), float(np.asarray(lm_margin)), pick_value(
        None if lm_obj is None else np.asarray(lm_obj), p)


def union_decision(single: dict, earlier: dict | None) -> tuple[str | None, dict]:
    """The rule of the union row (docs/proof/final_calibrated.md): the single scan first; the query with earlier
    scans only where the single scan gives no answer. Returns (the mode that answers: 'single', 'earlier' or None,
    the decision of that mode; the single scan's decision when neither answers)."""
    if single['answer']:
        return 'single', single
    if earlier is not None and earlier['answer']:
        return 'earlier', earlier
    return None, single
