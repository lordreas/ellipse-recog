"""All recordings and figures of the demos, from the files the demo agents write (agent ``viz``).

  env -u PYTHONPATH uv run python scripts/viz/make_all.py [--demos boreas euroc vigor floorplan forest] [--max 20]

Per demo folder ``data/work/demos/<demo>`` with debug files, per variant in ``debug/``:
``rerun/<variant>.rrd`` (common player ``viz/demo.py``, at most ``--max`` queries, outcomes mixed),
``figures/query_<variant>_<query>.png`` and ``figures/summary.png``. Then ``data/work/demos/_viz/overview.png``
(one example per demo, the four demos) and ``overview_forest.png`` (with the forest branch).
``hard_cases.png`` holds one failure (wrong, else no answer, else the smallest margin) per demo.
Boreas also gets ``rerun/play_<variant>_BD.rrd`` from ``viz/play.py`` with the vote views.
``CONFIG`` names variants, the summary's result files and the baseline where the defaults do not fit
(defaults: every variant in ``debug/``, every result file with a ``found`` column).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ellipse_recog.viz import demo as player
from ellipse_recog.viz import demo_data as D
from ellipse_recog.viz import figures

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'data/work/demos'
CONFIG = {
    'boreas': dict(variants=['ours_engine', 'ours_vote'], summary=['ours_engine', 'ours_vote', 'bevplace'],
                   baseline='bevplace', map='objects', play=dict(run='engine-val', method='ours_engine', sets=['B', 'D'])),
    'forest': dict(variants=['tuned_inter_q03_m04', 'tuned_inter_q04_m03', 'tuned_intra_v03', 'tuned_intra_v04'],
                   summaries={'summary': (['tuned_inter_q03_m04', 'tuned_inter_q04_m03', 'treelocpp_inter_offset_corrected'],
                                          'treelocpp_inter_offset_corrected'),
                              'summary_intra_v03': (['tuned_intra_v03', 'treelocpp_intra_V03'], 'treelocpp_intra_V03'),
                              'summary_intra_v04': (['tuned_intra_v04', 'treelocpp_intra_V04'], 'treelocpp_intra_V04')}),
    'euroc': {}, 'vigor': {}, 'floorplan': {},
}
OVERVIEW = ['boreas', 'euroc', 'vigor', 'floorplan']


def variants_of(name: str) -> list[str]:
    cfg = CONFIG.get(name, {})
    d = ROOT / name / 'debug'
    have = sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob('*.npz'))) if d.exists() else []
    return [v for v in cfg.get('variants', have) if v in have]


def main_variant(name: str) -> str | None:
    """The variant shown in the overviews: CONFIG ``main``, else the first variant named ``*final*``, else the
    first of CONFIG ``variants``, else the one with most debug files."""
    vs = variants_of(name)
    if not vs:
        return None
    cfg = CONFIG.get(name, {})
    if cfg.get('main') in vs:
        return cfg['main']
    final = [v for v in vs if 'final' in v]
    if final:
        return final[0]
    if cfg.get('variants'):
        return vs[0]
    return max(vs, key=lambda v: len(list((ROOT / name / 'debug' / v).glob('*.npz'))))


def make(name: str, max_n: int, only_summary=False):
    cfg = CONFIG.get(name, {})
    ddir = ROOT / name
    vs = variants_of(name)
    if not vs:
        print(f'{name}: no debug files')
        return None
    sums = cfg.get('summaries') or {'summary': (cfg.get('summary'), cfg.get('baseline'))}
    for fname, (variants, baseline) in sums.items():
        figures.summary_figure(ddir, ddir / 'figures' / f'{fname}.png', baseline, D.demo_title(ddir, name), variants,
                               subtitle=fname.replace('summary', '').strip('_').replace('_', ' '))
    if only_summary:
        return main_variant(name)
    for v in vs:
        out = ddir / 'rerun' / f'{v}.rrd'
        args = [str(ddir), '--variant', v, '--max', str(max_n), '--save', str(out)]
        if cfg.get('map'):
            args += ['--map', cfg['map']]
        player.main(args)
        if out.stat().st_size > 500e6:
            print(f'WARNING {out} is above 500 MB')
        figures.main([str(ddir), '--variant', v, '--demo', name, '--max', str(max_n), '--no-summary'])
    p = cfg.get('play')
    if p:
        from ellipse_recog.viz import play
        play.main([str(REPO / 'data/work/runs' / p['run']), '--method', p['method'], '--set', *p['sets'],
                   '--debug-dir', str(ddir / 'debug' / vs[0]), '--only-debug',
                   '--save', str(ddir / 'rerun' / f"play_{vs[0]}_{''.join(p['sets'])}.rrd")])
    return main_variant(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--demos', nargs='*', default=list(CONFIG))
    ap.add_argument('--max', type=int, default=20)
    ap.add_argument('--only-overview', action='store_true')
    a = ap.parse_args()
    first = {}
    for name in a.demos:
        try:
            v = make(name, a.max, only_summary=a.only_overview)
        except Exception as e:          # one broken demo must not stop the others
            print(f'{name}: FAILED {type(e).__name__}: {e}')
            continue
        if v:
            first[name] = v
    for name in CONFIG:                 # the overviews show every demo with debug files, not only the ones redone
        if name not in first and variants_of(name):
            first[name] = main_variant(name)
    out = ROOT / '_viz'
    for fname, names, pick in (('overview.png', OVERVIEW, 'success'), ('overview_forest.png', OVERVIEW + ['forest'], 'success'),
                               ('hard_cases.png', OVERVIEW + ['forest'], 'hard')):
        key = 'hard_example' if pick == 'hard' else 'example'
        demos = [(n, ROOT / n, first[n], CONFIG.get(n, {}).get(key)) for n in names if n in first]
        if demos:
            print(figures.overview_figure(demos, out / fname, pick))


if __name__ == '__main__':
    main()
