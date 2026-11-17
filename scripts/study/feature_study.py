"""Scale plan S5, step 2b: repeatability and selectivity of every object feature (evaluation side).

Input: ``pairs_<region>.npz`` of ``feature_pairs.py``. Per feature (``landmarks/object_features.NAMES``):

- true pairs: |difference| between the query object and the map object (median over the map object's
  observations; and per observation), median and 90th percentile; random pairs: median |difference|;
- rank correlation of query and map value over the true pairs;
- mutual information (bits) between the 8 equal-frequency classes of the query value and of the map value
  over the true pairs (classes by the region's map objects; 3 bits = perfect);
- class keys: k equal-frequency classes (borders = quantiles of the region's map objects) and a margin on the
  query side (a query value within ``margin`` of a border probes both classes); agreement = share of true
  pairs whose map class is probed, pass = share of random pairs whose map class is probed, factor = 1 / pass.
  For each target agreement (90%, 95%) the design with the largest factor (k in 2..8, margin in steps of the
  true-pair spread). The design is chosen on Glen Shields validation (``--choose``) and applied unchanged to the
  other regions (absolute borders and margin; and, as a second variant, the borders as the same quantiles of
  the other map's own objects);
- the same agreement by query set, range band of the query object, viewing angle and session;
- rank correlation between the features over the region's map objects.
NaN values (curvature, roughness, width ratio of objects with too few points) count as a wildcard (probe
every class); their share is reported.

  env -u PYTHONPATH uv run python scripts/study/feature_study.py --region gs_validation
  env -u PYTHONPATH uv run python scripts/study/feature_study.py --region freeway --choose gs_validation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_lookup import REPO, W  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import paths as P  # noqa: E402

FEAT = W / 'demos' / 'scale' / 'features'
SKIP = ('range',)
KS = (2, 3, 4, 5, 6, 8)
MARGINS = np.r_[0.0, np.geomspace(0.002, 1.0, 70)]   # in units of the spread of the map population (p90 - p10)
TARGETS = (0.90, 0.95, 0.97, 0.98, 0.99)
SESSION = {P.MAP_SEQUENCE: '2020-11 map session', P.SAME_SEASON: '2020-12 same season', P.SNOW: '2021-01 snow',
           P.RAIN: '2021-04 rain', P.SUMMER: '2021-07 summer', P.NIGHT: '2021-09 night'}


def load(region: str) -> dict:
    z = np.load(FEAT / f'pairs_{region}.npz', allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['names'] = [str(x) for x in d['names']]
    return d


def borders(pop: np.ndarray, k: int) -> np.ndarray:
    v = pop[np.isfinite(pop)]
    return np.quantile(v, np.arange(1, k) / k)


def classes(v: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.searchsorted(b, v, side='right')


def probe_hits(fq: np.ndarray, fm: np.ndarray, b: np.ndarray, margin: float) -> np.ndarray:
    """True where the map value's class lies in the probed classes of the query value (NaN: wildcard)."""
    cm = classes(fm, b)
    lo = classes(fq - margin, b)
    hi = classes(fq + margin, b)
    hit = (cm >= lo) & (cm <= hi)
    return hit | ~np.isfinite(fq) | ~np.isfinite(fm)


def spread(d: dict, j: int) -> float:
    """Spread of the region's map population, p90 - p10 (unit of the margins)."""
    v = d['Fm'][d['region'], j]
    v = v[np.isfinite(v)]
    return float(max(np.quantile(v, .9) - np.quantile(v, .1), 1e-6)) if len(v) else 1.0


def mutual_info(a: np.ndarray, b: np.ndarray, k: int) -> float:
    ok = (a >= 0) & (b >= 0)
    a, b = a[ok], b[ok]
    J = np.zeros((k, k))
    np.add.at(J, (a, b), 1)
    J /= J.sum()
    pa, pb = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    nz = J > 0
    return float((J[nz] * np.log2(J[nz] / (pa @ pb)[nz])).sum())


def curve(fq_t, fm_t, fq_r, fm_r, pop, unit) -> list[dict]:
    """Every design (k, margin): agreement of the true pairs and pass of the random pairs, with the hit vectors."""
    out = []
    for k in KS:
        b = borders(pop, k)
        for m in MARGINS:
            ht, hr = probe_hits(fq_t, fm_t, b, m * unit), probe_hits(fq_r, fm_r, b, m * unit)
            out.append(dict(k=k, margin=float(m * unit), agree=float(ht.mean()), pass_=float(hr.mean()),
                            borders=b.tolist(), ht=ht, hr=hr))
            if ht.mean() > 0.999:
                break
    return out


def pareto(c: list[dict]) -> list[dict]:
    c = sorted(c, key=lambda x: (-x['agree'], x['pass_']))
    out, best = [], 2.0
    for x in c:
        if x['pass_'] < best:
            out.append(x)
            best = x['pass_']
    return out


def best_at(c: list[dict], target: float):
    ok = [x for x in c if x['agree'] >= target]
    if not ok:
        return None
    x = min(ok, key=lambda x: x['pass_'])
    return {k: v for k, v in x.items() if k not in ('ht', 'hr')} | {'factor': 1 / x['pass_']}


def design(fq_t, fm_t, fq_r, fm_r, pop, unit, target):
    """Largest factor 1 / pass at agreement >= target over k and margin; None if no design reaches it."""
    return best_at(curve(fq_t, fm_t, fq_r, fm_r, pop, unit), target)


def groups(d: dict) -> dict[str, np.ndarray]:
    """Masks over the true pairs."""
    qs, qn, qq = d['q_set'][d['t_query']], d['q_near'][d['t_query']], d['q_seq'][d['t_query']]
    rng = d['QF'][d['t_qobj'], d['names'].index('range')]
    ang = d['t_ang_med']
    g = {}
    for s in ('A', 'B', 'B2', 'C', 'D', 'FA', 'FB'):
        if (qs == s).any():
            g[f'set {s}'] = qs == s
    if (qs == 'FC').any():
        g['set FC 15-30 m'] = (qs == 'FC') & (qn < 30)
        g['set FC 30-50 m'] = (qs == 'FC') & (qn >= 30)
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 100)):
        g[f'range {lo}-{hi} m'] = (rng >= lo) & (rng < hi)
    for lo, hi in ((0, 45), (45, 135), (135, 181)):
        g[f'view angle {lo}-{min(hi, 180)} deg'] = (ang >= lo) & (ang < hi)
    for seq, lab in SESSION.items():
        if (qq == seq).any():
            g[f'session {lab}'] = qq == seq
    return g


def analyse(d: dict, chosen: dict | None, out: list[str], region: str) -> tuple[dict, dict]:
    names = d['names']
    QF, Fm = d['QF'], d['Fm']
    pop_mask = d['region']
    res, fronts = {}, {}
    rows = []
    for j, name in enumerate(names):
        if name in SKIP:
            continue
        fq_t, fm_t = QF[d['t_qobj'], j], Fm[d['t_mobj'], j]
        fq_r, fm_r = QF[d['r_qobj'], j], Fm[d['r_mobj'], j]
        pop = Fm[pop_mask, j]
        dt, dr = np.abs(fq_t - fm_t), np.abs(fq_r - fm_r)
        okt = np.isfinite(dt)
        unit = spread(d, j) if chosen is None else chosen[name]['unit']
        rho = spearmanr(fq_t[okt], fm_t[okt]).statistic if okt.sum() > 10 else np.nan
        b8 = borders(pop, 8)
        mi = mutual_info(np.where(np.isfinite(fq_t), classes(fq_t, b8), -1),
                         np.where(np.isfinite(fm_t), classes(fm_t, b8), -1), 8)
        r = dict(feature=name, nan_pct=100 * (~okt).mean(), true_med=np.nanmedian(dt), true_p90=np.nanquantile(dt, .9),
                 rand_med=np.nanmedian(dr), ratio=np.nanmedian(dr) / max(np.nanmedian(dt), 1e-12), rho=rho, mi8=mi,
                 unit=unit)
        if chosen is None:
            c = curve(fq_t, fm_t, fq_r, fm_r, pop, unit)
            fronts[name] = pareto(c)
        for tgt in TARGETS:
            key = f'd{int(round(tgt * 100))}'
            if chosen is None:
                des = best_at(c, tgt)
            else:
                cd = chosen[name].get(key)
                if cd is None:
                    des = None
                else:
                    b = np.asarray(cd['borders'])
                    des = dict(cd, agree=float(probe_hits(fq_t, fm_t, b, cd['margin']).mean()),
                               pass_=float(probe_hits(fq_r, fm_r, b, cd['margin']).mean()))
                    des['factor'] = 1 / des['pass_']
                    # variant: the same quantile levels of this map's own objects
                    b2 = borders(pop, cd['k'])
                    des['agree_own'] = float(probe_hits(fq_t, fm_t, b2, cd['margin']).mean())
                    des['pass_own'] = float(probe_hits(fq_r, fm_r, b2, cd['margin']).mean())
            r[key] = des
        res[name] = r
        rows.append(r)
    out.append(f'#### {region}: true pairs {len(d["t_qobj"]):,} (query objects {len(QF):,}), random pairs '
               f'{len(d["r_qobj"]):,}; map objects of the region {int(pop_mask.sum()):,}')
    out.append('')
    out.append('Repeatability and selectivity per feature. Key cells: classes k, margin, agreement of true pairs, pass of '
               'random pairs, factor = 1 / pass' + (' (designs of ' + 'the choice region, applied unchanged; in brackets '
               'agreement and pass with the same quantile levels of this map)' if chosen else '') + '.')
    out.append('')
    out.append('| feature | NaN % | true |d| p50 / p90 | random |d| p50 | ratio | rank corr. (true) | MI, 8 classes (bits) | '
               + ' | '.join(f'key at {int(round(100 * t))}%' for t in TARGETS) + ' |')
    out.append('|---|---|---|---|---|---|---|' + '---|' * len(TARGETS))

    def cell(x):
        if x is None:
            return 'none'
        s = f'{x["k"]}, {x["margin"]:.3g}, {100 * x["agree"]:.1f}%, {100 * x["pass_"]:.0f}%, {x["factor"]:.2f}'
        if 'agree_own' in x:
            s += f' ({100 * x["agree_own"]:.1f}%, {100 * x["pass_own"]:.0f}%)'
        return s

    for r in sorted(rows, key=lambda r: -(r['d95']['factor'] if r['d95'] else 0)):
        out.append(f'| {r["feature"]} | {r["nan_pct"]:.0f} | {r["true_med"]:.3g} / {r["true_p90"]:.3g} | '
                   f'{r["rand_med"]:.3g} | {r["ratio"]:.2f} | {r["rho"]:.2f} | {r["mi8"]:.2f} | '
                   + ' | '.join(cell(r[f'd{int(round(100 * t))}']) for t in TARGETS) + ' |')
    out.append('')
    return res, fronts


def combos(fronts: dict, res: dict, out: list[str], top: int = 8) -> dict:
    """Keys from two features (a pair is kept if both features agree): best factor per target agreement."""
    feats = sorted(res, key=lambda f: -(res[f]['d95']['factor'] if res[f]['d95'] else 0))[:top]
    best = {}
    for i, f1 in enumerate(feats):
        for f2 in feats[i + 1:]:
            for x in fronts[f1]:
                if x['agree'] < TARGETS[0]:
                    continue
                for y in fronts[f2]:
                    if y['agree'] < TARGETS[0] or x['agree'] * y['agree'] < TARGETS[0] - 0.03:
                        continue
                    ht = x['ht'] & y['ht']
                    agree = ht.mean()
                    if agree < TARGETS[0]:
                        continue
                    pas = (x['hr'] & y['hr']).mean()
                    for t in TARGETS:
                        if agree >= t and (t not in best or pas < best[t]['pass_']):
                            best[t] = dict(features=[f1, f2], k=[x['k'], y['k']], margin=[x['margin'], y['margin']],
                                           borders=[x['borders'], y['borders']], agree=float(agree), pass_=float(pas),
                                           factor=float(1 / pas))
    out.append(f'Keys from two features (both must agree; search over the Pareto designs of the {top} best single '
               f'features):')
    out.append('')
    out.append('| target agreement | features | classes | margins | agreement | random pass | factor |')
    out.append('|---|---|---|---|---|---|---|')
    for t in TARGETS:
        if t in best:
            b = best[t]
            out.append(f'| {100 * t:.0f}% | {" + ".join(b["features"])} | {b["k"][0]} x {b["k"][1]} | '
                       f'{b["margin"][0]:.3g}, {b["margin"][1]:.3g} | {100 * b["agree"]:.1f}% | {100 * b["pass_"]:.0f}% | '
                       f'{b["factor"]:.2f} |')
    out.append('')
    return {f'd{int(round(100 * t))}': v for t, v in best.items()}


def by_group(d: dict, res: dict, feats: list[str], out: list[str], tgt: int = 90):
    """Agreement of the chosen 90% key per group, for the given features."""
    g = groups(d)
    names = d['names']
    out.append(f'Agreement of true pairs per group with the {tgt}% key of each feature (random-pair pass of the '
               f'region in the header):')
    out.append('')
    out.append('| group | true pairs | ' + ' | '.join(feats) + ' |')
    out.append('|---|---|' + '---|' * len(feats))
    out.append('| (random pairs pass) | ' + f'{len(d["r_qobj"]):,} | ' + ' | '.join(
        f'{100 * res[f][f"d{tgt}"]["pass_"]:.0f}%' if res[f][f'd{tgt}'] else '-' for f in feats) + ' |')
    for lab, m in g.items():
        cells = []
        for f in feats:
            des = res[f][f'd{tgt}']
            if des is None or m.sum() == 0:
                cells.append('-')
                continue
            j = names.index(f)
            fq, fm = d['QF'][d['t_qobj'][m], j], d['Fm'][d['t_mobj'][m], j]
            cells.append(f'{100 * probe_hits(fq, fm, np.asarray(des["borders"]), des["margin"]).mean():.1f}%')
        out.append(f'| {lab} | {int(m.sum()):,} | ' + ' | '.join(cells) + ' |')
    out.append('')


def per_observation(d: dict, res: dict, feats: list[str], out: list[str], tgt: int = 90):
    """Agreement when the map side is one observation (one keyframe's object) instead of the median."""
    names = d['names']
    own, have = d['obs_owner'], d['obs_have']
    idx = np.flatnonzero((own >= 0) & have)
    o = own[idx]
    order = np.argsort(o, kind='stable')
    o, idx = o[order], idx[order]
    a = np.searchsorted(o, d['t_mobj'], 'left')
    b = np.searchsorted(o, d['t_mobj'], 'right')
    cnt = b - a
    rep_pair = np.repeat(np.arange(len(a)), cnt)
    obs = idx[np.concatenate([np.arange(s, e) for s, e in zip(a, b)])] if len(a) else np.zeros(0, int)
    cells = []
    for f in feats:
        des = res[f][f'd{tgt}']
        j = names.index(f)
        fq = d['QF'][d['t_qobj'][rep_pair], j]
        fo = d['Fo'][obs, j]
        hit = probe_hits(fq, fo, np.asarray(des['borders']), des['margin']) if des else np.ones(len(fq), bool)
        cells.append(f'{100 * hit.mean():.1f}%')
    out.append(f'Per observation (map side = one keyframe\'s object, {len(obs):,} pairs; median {np.median(cnt):.0f} '
               f'observations per map object): ' + ', '.join(f'{f} {c}' for f, c in zip(feats, cells)))
    out.append('')


def correlations(d: dict, out: list[str]):
    names = [n for n in d['names'] if n not in SKIP]
    J = [d['names'].index(n) for n in names]
    X = d['Fm'][d['region']][:, J]
    X = X[np.isfinite(X).all(1)]
    C = spearmanr(X).statistic
    out.append(f'Rank correlation between the features over the region\'s map objects ({len(X):,} objects with every '
               f'feature); pairs with |rho| >= 0.7:')
    out.append('')
    pairs = [(names[i], names[j], C[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))
             if abs(C[i, j]) >= 0.7]
    out.append(', '.join(f'{a}-{b} {c:.2f}' for a, b, c in sorted(pairs, key=lambda x: -abs(x[2]))) or 'none')
    out.append('')
    return pd.DataFrame(C, index=names, columns=names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True)
    ap.add_argument('--choose', default=None, help='apply the designs chosen on this region')
    ap.add_argument('--groups', nargs='*', default=None, help='features of the per-group tables')
    a = ap.parse_args()
    d = load(a.region)
    out = []
    chosen = None
    if a.choose:
        chosen = json.loads((FEAT / f'designs_{a.choose}.json').read_text())
    res, fronts = analyse(d, chosen, out, a.region)
    if chosen is None:
        res['_pairs'] = combos(fronts, res, out)
        (FEAT / f'designs_{a.region}.json').write_text(json.dumps(res, indent=1, default=float))
        res.pop('_pairs')
    else:
        res.pop('_pairs', None)
    feats = a.groups or [r for r in sorted(res, key=lambda f: -(res[f]['d95']['factor'] if res[f]['d95'] else 0))][:8]
    by_group(d, res, feats, out)
    per_observation(d, res, feats, out)
    C = correlations(d, out)
    C.to_csv(FEAT / f'corr_{a.region}.csv')
    text = '\n'.join(out)
    print(text)
    (FEAT / f'study_{a.region}{"_with_" + a.choose if a.choose else ""}.md').write_text(text)


if __name__ == '__main__':
    main()
