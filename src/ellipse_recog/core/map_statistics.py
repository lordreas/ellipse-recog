"""Decision from the map ("map null", docs/map_null.md "Freeze", sections 5, 13 and 15): thresholds read from the map.

The map statistics come from the map-only step: every view of the map runs as a query against the same map; the
count check scores the hypotheses of the view; those within ``EXCLUSION_RADIUS`` of the view (of any keyframe of its
window for accumulated views) are the view's own place and are dropped. Per view: the best excess count of the first
``CANDIDATES`` remaining hypotheses and its lead over the best excess at another place (more than ``OTHER_PLACE``
away). Per map and statistic a tail model above the ``TAIL_QUANTILE`` value (u, sigma, m: 24 bytes for both
statistics) gives the probability that a wrong place of this map reaches a value. A query is answered iff both
probabilities are at most ``EPS``; a map with fewer than ``MIN_VIEWS`` views (accumulated query: ``MIN_VIEWS_ACC``)
never answers.

Moved here unchanged from scripts/lidar_benchmarks/map_null.py on 2026-12-23 (names there: DROP, TOP, Q_TAIL,
SIG_MIN, MIN_VIEWS, EPS, ACC_*, file_rule, acc_views, tail_model, tail_p, level; the script keeps these names).
"""
from __future__ import annotations

import numpy as np

EXCLUSION_RADIUS = 30.0      # map-only step: hypotheses within this of the view are the same place (m)
CANDIDATES = 5               # the rule's candidates: the first hypotheses after the exclusion
OTHER_PLACE = 5.0            # lead: best excess at a hypothesis more than this away horizontally from the pick (m)
TAIL_QUANTILE = 0.9          # tail model above this quantile of the map's wrong-place values
SIGMA_MIN = 0.25             # floor of the tail scale (counts)
MIN_VIEWS = 20               # a map with fewer views gives no answer (single scan)
MIN_VIEWS_ACC = 100          # the same for the accumulated query (docs/map_null.md section 15)
EPS = 1e-3                   # allowed false-answer rate, for the excess count and for the lead
LEVEL_F = 3.7                # third test (adopted 2026-12-24, docs/map_null.md section 17): F >= LEVEL_F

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


def tail_model(smp, q=TAIL_QUANTILE):
    """Tail of one map statistic from the map's views: threshold u (quantile q), mean excess sigma, number of
    exceedances m, sorted samples. 12 bytes per statistic are enough on the robot: u, sigma, m (float32)."""
    smp = np.sort(smp[np.isfinite(smp)])
    if not len(smp):
        raise ValueError('tail_model: no finite sample (map without views, or a file without this statistic)')
    u = float(np.quantile(smp, q))
    ex = smp[smp > u] - u
    return dict(u=u, sigma=max(float(ex.mean()) if len(ex) else 1.0, SIGMA_MIN), m=max(len(ex), 1), q=q, smp=smp)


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
    """Tail model of the object count at the views' wrong picks (``view_statistics(...)['obj']``, finite values).
    Raises if the views carry no object count (map-only file made before the third test)."""
    ob = np.asarray(views['obj'], float)
    if not np.isfinite(ob).any():
        raise ValueError('map statistics without object counts: no third test possible (rebuild the map-only file)')
    return tail_model(ob[np.isfinite(ob)])


def pick_value(values, pick):
    """The value of the picked candidate from a per-candidate list of the engine (lm_score, lm_obj); NaN if none."""
    if values is None or pick is None or (isinstance(pick, float) and np.isnan(pick)) or not hasattr(values, '__len__'):
        return np.nan
    return float(values[int(pick)])


def decide_f(s, g, o, tail_best, tail_lead, tail_obj, eps=EPS, level_f=LEVEL_F):
    """The decision of the final design from 2026-12-24 (docs/map_null.md section 17): the two tests of ``decide``
    and the third test F >= level_f, F = -log10[q (1 - ln q)], q = P_b(s) P_o(o): the Fisher combination of the count
    evidence S and the object evidence O = -log10 P_o(o). P_o: the tail model of the map views' object-only count at
    their wrong pick (``view_statistics(...)['obj']``), the same model as for the count. No silent refusal
    (docs/proof/design_changes_review.md finding 2): a query that passes S and G without an object count (NaN o), or a
    tail model of the object count from no view, raises ValueError; the caller must count such queries in a class of
    their own ("no statistic"), never as refused by F. Returns S, G, O, F and the answer."""
    S, G, ok = decide(s, g, tail_best, tail_lead, eps)
    o = np.asarray(o, float)
    if tail_obj is None or not len(tail_obj['smp']):
        raise ValueError('decide_f: no object-count statistics of the map (map-only file without obj?)')
    miss = ok & ~np.isfinite(o)
    if np.any(miss):
        raise ValueError(f'decide_f: {int(np.sum(miss))} queries pass S and G without an object count')
    O = -np.log10(tail_p(np.where(np.isfinite(o), o, -np.inf), tail_obj))
    F = fisher(S, O)
    return S, G, O, F, ok & (F >= level_f)
