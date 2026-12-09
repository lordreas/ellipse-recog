"""Figures of the picture story "Thresholds read from the map" (Notion page "LiDAR place recognition ablations").

Plain figures: one heading, axis labels, a legend. Real stored data of the development sequence KITTI 13 with the
final engine (map-only views `scale_lookup/null/k13_sub256.npz`, 1,000 single-scan queries
`scale_lookup/runs/k13/own/member=65536+ccap=256_subf.jsonl`); figure 6 reads the map-only statistics of all maps of
the final design (`map_null/bg_final`). The rule is the frozen one of `scripts/lidar_benchmarks/map_null.py`
(file_rule, tail_model, tail_p, level); nothing is fitted here. Reads the ground truth of the development queries for
the colours of figure 5 (evaluation only). Runs no method.

    env -u PYTHONPATH uv run python scripts/viz/ablations_thresholds.py

Output: data/work/demos/_viz/ablations/thr_<n>_<name>.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / 'lidar_benchmarks'))
sys.path.insert(0, str(S / 'spires'))
import map_null as M  # noqa: E402

WORK = Path(os.environ['WORK_ROOT']) / 'demos'
SL = WORK / 'scale_lookup'
OUT = WORK / '_viz' / 'ablations'
GREY, BLACK, RED, BLUE = '#9a9a9a', '#111111', 'tab:red', '#0072B2'
SIZE = (5.0, 3.6)
QSET, VARIANT = 'k13', 'member=65536+ccap=256_subf'


def save(fig, name, below=None):
    """below = (handles, labels, columns): the legend goes under the axes, so that it covers no data."""
    OUT.mkdir(parents=True, exist_ok=True)
    if below is None:
        fig.tight_layout()
    else:
        h, lab, ncol = below
        rows = -(-len(h) // ncol)
        fig.legend(h, lab, frameon=False, fontsize=7.5, loc='lower center', ncol=ncol, columnspacing=1.0,
                   handlelength=1.6)
        fig.tight_layout(rect=(0, 0.035 + 0.052 * rows, 1, 1))
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print('wrote', OUT / name)


def load():
    z = np.load(SL / 'null' / f'{QSET}_sub256.npz')
    r = M.file_rule(z)
    ok = np.isfinite(r['best'])
    tb, tl = M.tail_model(r['best'][ok]), M.tail_model(r['lead'][ok])
    ev, fr = np.load(SL / 'queries' / f'{QSET}_eval.npz'), np.load(SL / 'queries' / f'{QSET}_frames.npy')
    T = {int(i): ev['T'][k] for k, i in enumerate(fr)}
    rows = [json.loads(x) for x in (SL / 'runs' / QSET / 'own' / f'{VARIANT}.jsonl').read_text().splitlines() if x.strip()]
    s, g, has = M.sg(rows)
    d = np.array([np.linalg.norm(np.asarray(q['est']).reshape(4, 4)[:3, 3] - T[q['frame']][:3, 3]) for q in rows])
    return z, r, tb, tl, rows, s, g, d


def fig_numbers(rows, s, g, d, thb, thl):
    """Counts of the five candidate poses of one real query at its true place (count and lead of the rule)."""
    pick = [i for i, q in enumerate(rows) if d[i] <= 2 and len(q['lm_score']) == 5 and s[i] >= thb and g[i] >= thl
            and abs(sorted(q['lm_score'])[-2] - (s[i] - g[i])) < 1e-6 and int(q['lm_pick']) == 0]
    i = pick[int(np.argmin(np.abs(s[pick] - np.median(s[pick]))))]
    sc = np.array(rows[i]['lm_score'], float)
    k = int(rows[i]['lm_pick'])
    fig, ax = plt.subplots(figsize=SIZE)
    x = np.arange(1, 6)
    ax.bar(x[k], sc[k], color=BLACK, width=0.6, label='best pose: its count')
    ax.bar(x[np.arange(5) != k], sc[np.arange(5) != k], color=GREY, width=0.6, label='other candidate poses')
    nxt = s[i] - g[i]
    ax.plot([x[k] + 0.3, 5.6], [nxt, nxt], color=BLUE, lw=0.8, ls=':')
    ax.plot([5.6, 5.6], [nxt, sc[k]], color=BLUE, lw=2.5, solid_capstyle='butt', label='lead over the next place')
    ax.plot([x[k] + 0.3, 5.6], [sc[k], sc[k]], color=BLUE, lw=0.8, ls=':')
    ax.set_xticks(x)
    ax.set_xlim(0.4, 6.0)
    ax.set_xlabel('candidate pose (order of the vote)')
    ax.set_ylabel('query landmarks on a map landmark (count)')
    ax.set_title('Two numbers per query: count and lead')
    ax.legend(frameon=False, loc='center', bbox_to_anchor=(0.55, 0.55))
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'thr_1_numbers.png')
    return dict(frame=rows[i]['frame'], count=float(sc[k]), lead=float(g[i]))


def fig_views(z):
    """One map view of the real map as a query: own place excluded, the five best poses elsewhere."""
    kf = z['kf'][:, :2]
    best = None
    for n, (j, sc, t, p) in enumerate(zip(z['view'], z['score'], z['t'], z['pos'])):
        dd = np.hypot(*(t[:, :2] - p[:2]).T)
        ok = np.isfinite(sc) & (dd > M.DROP)
        if ok.sum() < 5:
            continue
        tt = t[ok][:5, :2]
        dk = np.min(np.hypot(tt[:, None, 0] - kf[None, :, 0], tt[:, None, 1] - kf[None, :, 1]), axis=1)
        sep = min(np.hypot(*(tt[a] - tt[b])) for a in range(5) for b in range(a))
        cen = np.hypot(*(p[:2] - kf.mean(0)))
        val = (dk.max() < 15) * 1e6 + min(sep, 60) * 10 - cen       # poses on the route, apart, view near the middle
        if best is None or val > best[0]:
            best = (val, n, tt, sc[ok][:5])
    _, n, tt, sc = best
    p = z['pos'][n][:2]
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(kf[:, 0], kf[:, 1], '.', color=GREY, ms=3, label='map keyframes')
    ax.add_patch(Circle(p, M.DROP, fill=False, ec=BLUE, lw=1.5, ls='--'))
    ax.plot(*p, 'o', color=BLACK, ms=6, label='map view used as a query')
    ax.plot(tt[:, 0], tt[:, 1], 'x', color=BLACK, ms=8, mew=1.8, label='five best poses at other places')
    h, lab = ax.get_legend_handles_labels()
    h.insert(2, Line2D([], [], color=BLUE, lw=1.5, ls='--'))
    lab.insert(2, 'own place, excluded (30 m)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('A map view as a query against its own map')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'thr_2_views.png', below=(h, lab, 2))
    return dict(view=int(z['view'][n]), best=float(np.max(sc)))


def fig_tail(smp, t, name, xlabel, title):
    """Share of the map views at or above a value, the tail model and the threshold of the map."""
    th = float(M.level(t))
    v = np.sort(smp)
    surv = 1.0 - np.arange(len(v)) / len(v)
    xs = np.linspace(t['u'], th * 1.08, 200)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.step(v, surv, where='post', color=GREY, lw=2.2, label=f'map views ({len(v)})')
    ax.plot(xs, M.tail_p(xs, t), color=BLACK, lw=1.6, label='tail model above the 90% value')
    ax.axvline(th, color=RED, lw=1.8, label='threshold (chance probability 0.001)')
    ax.axhline(M.EPS, color=RED, lw=0.8, ls=':')
    ax.set_yscale('log')
    ax.set_ylim(3e-4, 1.3)
    ax.set_xlim(max(v.min() - 1, 0), th * 1.1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('share of the views\nat or above the value')
    ax.set_title(title)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, name, below=(*ax.get_legend_handles_labels(), 2))
    return th


def fig_decision(s, g, d, thb, thl):
    """Count and lead of the development queries against the two thresholds of their map."""
    true = d <= 15.0
    acc = (s >= thb) & (g >= thl)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(s[~true], g[~true], 'o', color=GREY, ms=3, alpha=0.8, label='best pose at another place')
    ax.plot(s[true], g[true], 'o', color=BLACK, ms=3, alpha=0.8, label='best pose at the true place')
    top, right = max(g.max(), thl) * 1.3, max(s.max(), thb) * 1.2
    ax.plot([thb, thb, right], [top, thl, thl], color=RED, lw=1.8, label='thresholds of the map')
    ax.set_xscale('log')
    ax.set_yscale('symlog', linthresh=1.0, linscale=0.3)
    ax.set_xlim(max(s.min() * 0.8, 1), right)
    ax.set_ylim(min(g.min(), 0) - 0.15, top)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks([3, 10, 30, 100, 300])
    ax.set_yticks([0, 1, 3, 10, 30, 100, 300])
    ax.minorticks_off()
    ax.set_xlabel('count of the best pose')
    ax.set_ylabel('lead over the next place')
    ax.set_title('Decision for 1,000 queries of this map')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'thr_5_decision.png')
    return dict(queries=len(s), true_place=int(true.sum()), other_place=int((~true).sum()), answers=int(acc.sum()),
                answers_within_2m=int((acc & (d <= 2)).sum()), answers_other_place=int((acc & ~true).sum()))


def fig_maps():
    """Count threshold of every map of the final design (map-only statistics; maps with fewer than 20 views give
    no answer and are left out)."""
    res = {}
    for data in ('kitti', 'mulran', 'nclt'):
        th = []
        for f in sorted((M.OUT / 'bg_final' / data).glob('*_d30_t5.npz')):
            if f.name.startswith('control'):
                continue
            b = np.load(f)['best']
            b = b[np.isfinite(b)]
            if len(b) >= M.MIN_VIEWS:
                th.append(float(M.level(M.tail_model(b))))
        res[data] = np.array(th)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=SIZE)
    for k, data in enumerate(res):
        x = k + rng.uniform(-0.22, 0.22, len(res[data]))
        ax.plot(x, res[data], 'o', color=BLACK, ms=3, alpha=0.45, label='one map' if k == 0 else None)
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels([M.NAMES[d] for d in res])
    ax.set_xlim(-0.6, len(res) - 0.4)
    ax.set_ylim(0, None)
    ax.set_xlabel('data set')
    ax.set_ylabel('count threshold of the map')
    ax.set_title('Each map gets its own threshold')
    ax.legend(frameon=False, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'thr_6_maps.png')
    return {d: dict(maps=len(v), lo=float(v.min()), median=float(np.median(v)), hi=float(v.max())) for d, v in res.items()}


def main():
    z, r, tb, tl, rows, s, g, d = load()
    ok = np.isfinite(r['best'])
    out = {}
    thb = fig_tail(r['best'][ok], tb, 'thr_3_count.png', 'count of the best pose at another place',
                   'Chance counts of one map')
    thl = fig_tail(r['lead'][ok], tl, 'thr_4_lead.png', 'lead of the best pose at another place',
                   'Chance leads of the same map')
    out['map'] = dict(views=int(ok.sum()), count=dict(u=tb['u'], sigma=tb['sigma'], m=tb['m'], threshold=thb),
                      lead=dict(u=tl['u'], sigma=tl['sigma'], m=tl['m'], threshold=thl))
    out['example_query'] = fig_numbers(rows, s, g, d, thb, thl)
    out['example_view'] = fig_views(z)
    out['decision'] = fig_decision(s, g, d, thb, thl)
    out['maps'] = fig_maps()
    (OUT / 'thr_numbers.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
