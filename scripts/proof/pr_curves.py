"""Precision-recall curves from the stored per-query rows (docs/proof/final_rescored.md section 7). No method runs.

  pr_curves.py [out_dir]     figures pr_car_sets.pdf, pr_car_sets_zoom.pdf, the table pr_recall_at_precision.tex and
                             pr_figures.tex into out_dir (default /home/leonard/latex/hough_pr_draft/fig); the numbers
                             as JSON beside the row files (final_rescored/pr_curves.json)

Input: /media/leonard/T9/ellipse-recog/final_rescored/rows/<set>__<row>.parquet (final_rescored.py rt / nclt / car).
Labels: corrected truth where it exists (lab_c): TP = answer within 2 m and 5 deg, every other answer FP. Own queries
only (control queries are left out, as in the count tables). Road Trip loops: queries in the same direction as the
map drive. Curve: sweep of the score over every answer, answers = score >= t; recall = TP / queries of the set,
precision = TP / (TP + FP). A score is usable if the answers at the fixed threshold equal score >= t for one t (then
the operating point lies on the curve); otherwise the method gets its operating point only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROWS = Path('/media/leonard/T9/ellipse-recog/final_rescored/rows')
OUTJ = ROWS.parent / 'pr_curves.json'
SETS = [('kgl', 'KITTI global localisation'), ('klc', 'KITTI loop closure'), ('mlc', 'MulRan loop closure'),
        ('mxs', 'MulRan across sessions'), ('sejong', 'MulRan Sejong'), ('nclt', 'NCLT'),
        ('rt_l0718', 'Road Trip loop 2025-07-18'), ('rt_l0806', 'Road Trip loop 2025-08-06')]
# key: (legend name, colour, line style, marker)
METHODS = {
    'ours_single': ('HoughPR, single scan', '#111111', '-', 'o'),
    'ours_accA': ('HoughPR, with earlier scans', '#111111', '--', 's'),
    'bevplace': ('BEVPlace++', '#0072B2', '-', 'D'),
    'egonn': ('EgoNN', '#E69F00', '-', '^'),
    'imlpr': ('ImLPR', '#009E73', '-', 'v'),
    'unilgl': ('UniLGL', '#CC79A7', '-', 'P'),
    'sc': ('Scan Context', '#D55E00', '-', 'X'),
    'mapclosures_native': ('MapClosures', '#56B4E9', '-', '<'),
    'std': ('STD', '#7F7F7F', '-', '>'),
    'btc': ('BTC', '#8C564B', '-', 'h'),
    'segmap_native': ('SegMap', '#808000', '-', 'p'),
}
FIXED = ['ours_single', 'ours_accA', 'bevplace', 'egonn', 'imlpr', 'unilgl', 'sc', 'mapclosures_native']
BEST_OF = ['std', 'btc', 'segmap_native']
LEVELS = (1.0, 0.999, 0.99)


def load(setname, row):
    f = ROWS / f'{setname}__{row}.parquet'
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d = d[d['own'].to_numpy(bool)]
    if setname.startswith('rt_'):
        d = d[d['direction'] == 'same']
    if (d['lab_c'] == 'UND').any():
        raise SystemExit(f'{setname}/{row}: undetermined labels')
    return d.reset_index(drop=True)


def curve(d):
    """Operating point, sweep (recall, precision, threshold) and whether the score is usable."""
    n = len(d)
    acc = d['acc'].to_numpy(bool)
    tp = (d['lab_c'] == 'TP').to_numpy()
    s = d['score'].to_numpy(float)
    ntp, nans = int((acc & tp).sum()), int(acc.sum())
    op = dict(queries=n, tp=ntp, fp=nans - ntp, recall=ntp / n, precision=ntp / nans if nans else np.nan)
    fin = np.isfinite(s)
    usable = bool(acc.any() and fin[acc].all())
    if not acc.any() and fin.any():                   # no answer at the fixed threshold: curve, no marker
        usable = True
        op['threshold'] = np.inf
    elif usable:
        t0 = s[acc].min()
        usable = bool(np.array_equal(acc, fin & (s >= t0)))
        op['threshold'] = float(t0)
    if not usable:
        return op, None
    o = np.argsort(-s[fin], kind='stable')
    ss, tt = s[fin][o], tp[fin][o]
    ctp, cn = np.cumsum(tt), np.arange(1, len(ss) + 1)
    last = np.r_[ss[1:] != ss[:-1], True]            # end of each group of equal scores
    sw = dict(recall=ctp[last] / n, precision=ctp[last] / cn[last], threshold=ss[last])
    if not np.isfinite(op['threshold']):
        return op, sw
    k = np.flatnonzero(sw['threshold'] == op['threshold'])
    assert len(k) == 1 and np.isclose(sw['recall'][k[0]], op['recall']) and \
        np.isclose(sw['precision'][k[0]], op['precision']), 'operating point not on the curve'
    return op, sw


def recall_at(op, sw, p):
    if sw is None:
        return op['recall'] if op['precision'] >= p else 0.0
    ok = sw['precision'] >= p - 1e-12
    return float(sw['recall'][ok].max()) if ok.any() else 0.0


def collect():
    res = {}
    for sk, _ in SETS:
        r = {}
        for m in METHODS:
            d = load(sk, m)
            if d is None:
                continue
            op, sw = curve(d)
            r[m] = dict(op=op, sw=sw, at={str(p): recall_at(op, sw, p) for p in LEVELS})
        best = [m for m in BEST_OF if m in r]
        if best:
            keep = max(best, key=lambda m: r[m]['op']['recall'])
            for m in best:
                if m != keep:
                    r.pop(m)
        res[sk] = r
    return res


def setup():
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8, 'font.family': 'STIXGeneral',
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6})


def figure(res, path, ylo):
    setup()
    cm = 1 / 2.54
    fig, axs = plt.subplots(2, 4, figsize=(17 * cm, 9.6 * cm), sharex=True, sharey=True)
    used = []
    for ax, (sk, name) in zip(axs.flat, SETS):
        for m, r in res[sk].items():
            nm, col, ls, mk = METHODS[m]
            lw = 1.3 if m.startswith('ours') else 0.9
            if r['sw'] is not None:
                ax.plot(r['sw']['recall'], r['sw']['precision'], color=col, ls=ls, lw=lw, zorder=3 if m.startswith('ours') else 2)
            if r['op']['tp'] + r['op']['fp']:
                ax.plot([r['op']['recall']], [r['op']['precision']], ls='none', marker=mk, ms=4, mfc=col, mec='white',
                        mew=0.4, zorder=4, clip_on=r['op']['precision'] < ylo + 0.02 * (1 - ylo))
            if m not in used:
                used.append(m)
        ax.set_title(name)
        ax.set_xlim(0, 1)
        ax.set_ylim(ylo, 1.0 + (1 - ylo) * 0.01)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
        if ylo == 0:
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
        else:
            ax.set_yticks([0.9, 0.925, 0.95, 0.975, 1.0])
            ax.set_yticklabels(['0.9', '0.925', '0.95', '0.975', '1'])
        ax.grid(True, lw=0.3, color='#dddddd')
        ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel('recall')
    for ax in axs[:, 0]:
        ax.set_ylabel('precision')
    order = [m for m in METHODS if m in used]
    h = [Line2D([], [], color=METHODS[m][1], ls=METHODS[m][2], lw=1.3 if m.startswith('ours') else 0.9,
                marker=METHODS[m][3], ms=4, mfc=METHODS[m][1], mec='white', mew=0.4) for m in order]
    fig.legend(h, [METHODS[m][0] for m in order], loc='lower center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.235, wspace=0.1, hspace=0.3)
    fig.savefig(path)
    plt.close(fig)


def pct(x):
    return f'{100 * x:.1f}'


def table(res, path):
    cols = [m for m in METHODS if any(m in res[s] for s, _ in SETS)]
    star_any = any(r['sw'] is None for s, _ in SETS for r in res[s].values())
    L = [r'\begin{table*}', r'\centering', r'\footnotesize',
         r'\caption{Recall (\%) at precision 100\,\%, 99.9\,\% and 99\,\% per method and data set (corrected ground '
         r'truth; Road Trip loops: queries in the same direction as the map drive). A dash: the method was not run on '
         r'the set, or of STD, BTC and SegMap it is not the one with the highest recall at the fixed threshold.'
         + (r' An asterisk: the method has no usable score, and the value is that of its fixed threshold.' if star_any
            else '') + '}',
         r'\label{tab:pr_recall_at_precision}',
         r'\begin{tabular}{l' + 'rrr' * len(SETS[:4]) + '}', r'\toprule']
    out = []
    for ip, part in enumerate((SETS[:4], SETS[4:])):
        hdr = ' & '.join(r'\multicolumn{3}{c}{' + n + '}' for _, n in part)
        rule = ' '.join(rf'\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(part)))
        out += [f'Method & {hdr} \\\\', rule, ' & ' + ' & '.join(['100', '99.9', '99'] * len(part)) + r' \\', r'\midrule']
        for m in cols:
            cells = []
            for sk, _ in part:
                r = res[sk].get(m)
                if r is None:
                    cells += ['--'] * 3
                    continue
                star = '' if r['sw'] is not None else '*'
                cells += [pct(r['at'][str(p)]) + star for p in LEVELS]
            out.append(f'{METHODS[m][0]} & ' + ' & '.join(cells) + r' \\')
        out.append(r'\midrule' if ip == 0 else r'\bottomrule')
    L += out + [r'\end{tabular}', r'\end{table*}', '']
    Path(path).write_text('\n'.join(L))


def figtex(path):
    Path(path).write_text(r"""\begin{figure*}
\centering
\includegraphics[width=\textwidth]{fig/pr_car_sets.pdf}
\caption{Precision against recall per data set when the score threshold of each method is varied; markers show the fixed threshold of each method, Road Trip loops count the queries in the same direction as the map drive.}
\label{fig:pr_car_sets}
\end{figure*}

\begin{figure*}
\centering
\includegraphics[width=\textwidth]{fig/pr_car_sets_zoom.pdf}
\caption{The curves of Figure~\ref{fig:pr_car_sets} with the precision axis shown from 0.9 to 1.0 only.}
\label{fig:pr_car_sets_zoom}
\end{figure*}
""")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/home/leonard/latex/hough_pr_draft/fig')
    out.mkdir(parents=True, exist_ok=True)
    res = collect()
    figure(res, out / 'pr_car_sets.pdf', 0.0)
    figure(res, out / 'pr_car_sets_zoom.pdf', 0.9)
    table(res, out / 'pr_recall_at_precision.tex')
    figtex(out / 'pr_figures.tex')
    js = {sk: {m: dict(op=r['op'], usable_score=r['sw'] is not None, recall_at_precision=r['at'])
               for m, r in res[sk].items()} for sk in res}
    OUTJ.write_text(json.dumps(js, indent=1, default=float))
    for sk, name in SETS:
        print(f'## {name}')
        for m, r in res[sk].items():
            print(f"  {METHODS[m][0]:30s} op R={pct(r['op']['recall'])} P={pct(r['op']['precision'])} "
                  f"TP={r['op']['tp']} FP={r['op']['fp']} score={'yes' if r['sw'] is not None else 'NO'} "
                  + ' '.join(f"R@{p}={pct(r['at'][str(p)])}" for p in LEVELS))


if __name__ == '__main__':
    main()
