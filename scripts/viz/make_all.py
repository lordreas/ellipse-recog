"""All recordings and figures of the demos, from the files the demo agents write (agent ``viz``).

  scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/viz/make_all.py [--demos boreas euroc ...] [--max 20]
  scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/viz/make_all.py --only-overview

Each demo runs in its own process under ``scripts/tools/mem_run.sh 8`` (measured peaks 0.76-0.84 GB per demo);
the overviews and comparisons run in the parent afterwards.

Per demo folder ``data/work/demos/<demo>`` with debug files, per variant in ``debug/``:
``rerun/<variant>.rrd`` (common player ``viz/demo.py``, at most ``--max`` queries, outcomes mixed),
``figures/query_<variant>_<query>.png``, ``figures/votes_<variant>_<query>.png`` and ``figures/summary.png``.
Boreas also gets ``rerun/play_<variant>_BD.rrd`` from ``viz/play.py`` with the vote views.

Then in ``data/work/demos/_viz/``:
- ``overview.png``: one example per demo (the four demos), ``overview_forest.png`` with the forest branch,
  ``overview_all.png`` also with the SAM + CLIP objects on EuRoC;
  the example is the found query with most matches of the demo's main variant; a demo whose main variant
  has no debug files yet is left out (no baseline under the method's heading);
- ``hard_cases.png``: one failure per demo (wrong, else no answer, else the smallest margin);
- ``votes_<demo>.png``: the three-panel votes figure of the overview example;
- ``compare_<demo>.png`` (also ``<demo>/figures/compare.png``): found and wrong of the method next to the
  feature-only baselines, from the result files.

``CONFIG`` per demo: ``main`` (preferred main variants, in order; never an "open" or baseline variant),
``variants`` (recordings and query figures; the demos keep dozens of trial variants, only these are drawn), ``summary``/``baseline`` or ``summaries``, ``compare``. The headline of a tile is the
field ``headline`` of the demo's ``demo.json`` when present (numbers checked by the lead session), and the
title its ``short_title``.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ellipse_recog.viz import demo as player
from ellipse_recog.viz import demo_data as D
from ellipse_recog.viz import figures

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'data/work/demos'
CONFIG = {
    'boreas': dict(main=['ours_engine'], variants=['ours_engine', 'ours_vote'],
                   summary=['ours_engine', 'ours_vote', 'bevplace'], baseline='bevplace', map='objects',
                   play=dict(run='engine-val', method='ours_engine', sets=['B', 'D']),
                   compare=dict(variants=['ours_engine', 'bevplace'], icp=True,
                                labels={'ours_engine': 'tuple hash', 'bevplace': 'BEVPlace++ (top 1, no rejection)'},
                                group='validation split, sets B and D',
                                note='Boreas validation split, sets B and D (query driven in the opposite direction to '
                                     'the map, 107 queries). Found: within 2 m and 5 deg of the ground truth; before '
                                     'and after the common ICP refinement.')),
    'euroc': dict(main=['tri_t5_g32', 'grav_tilt_t5'],
                  variants=['tri_t5_g32', 'tri_t5_g32_m1.0', 'grav_tilt_t5'],
                  compare=dict(variants=['tri_t5_g32', 'tri_t5_g32_m1.0', 'grav_tilt_t5', 'full_t5',
                                         'baseline_okvis_native', 'baseline_brisk', 'visual'],
                               labels={'tri_t5_g32': 'tuple hash, triples + IMU vertical',
                                       'tri_t5_g32_m1.0': 'same, line above every false group',
                                       'grav_tilt_t5': 'tuple hash, quads + IMU vertical',
                                       'full_t5': 'tuple hash, quads, 6-DoF votes',
                                       'baseline_okvis_native': 'OKVIS2-X place recognition',
                                       'baseline_brisk': 'BRISK matching + RANSAC',
                                       'visual': 'image retrieval + LightGlue + PnP'},
                               groups=[('report part · rooms (V2)', 'report', 'V2'),
                                       ('report part · Machine Hall', 'report', 'MH'),
                                       ('tune part · room V1', 'tune', 'V1')],
                               widths=[1.0, 1.0, 1.0],
                               note='EuRoC, query and map from different sequences of the same place (in map). Found: '
                                    'within 0.25 m and 5 deg of the ground truth; 3 s windows; thresholds set on room '
                                    'V1. Not in map: queries of the other place.',
                               cross=dict(groups=[('cross-session · report part (V1 and V2)', 'report', None, 'cross'),
                                                  ('cross-session · tune part', 'tune', None, 'cross')],
                                          note='EuRoC, query and map from the two rooms V1 and V2 (the same physical room, '
                                               'changed between the sessions), truth through the alignment of the two '
                                               'rooms. Found: within 0.25 m and 5 deg of the ground truth; 3 s windows.'))),
    # main variants and examples as named by the demo agents (sat 16:15, floor "for viz")
    'vigor': dict(main=['k2__e2d_kind_tile__tile'], variants=['k2__e2d_kind_tile__tile', 'k2__e2d_kind_area__area'],
                  example='13CoC_1P1svMxGl97KPLuw', hard=('k2__e2d_kind_area__area', '2bTDsMr17S6f_Opp5rqD8Q')),
    'floorplan': dict(main=['C5L_final_picks'], variants=['C5L_final_picks', 'C5L_final'], stats='C5L_final',
                      prefer=['floor_2_2025-12-03', 'floor_2_2025-05-05'],     # most answers are in these runs
                      hard=('C5L_final_picks', 'floor_2_2025-05-05_run_1__0085__map2'),   # facade matched turned 90 deg
                      summary=['C5L_final'],
                      coverage=dict(variant='C5L_final', maps={1: 'map_floor_1_k0123.npz', 2: 'map_floor_2_k0123.npz'},
                                    note='Hilti-Trimble, report part: true position of every query on its own floor. '
                                         'Accepted: answered within the limits of the demo (no wrong answer). Best '
                                         'group correct, rejected: the best group of the engine is at the true pose '
                                         'but below the decision threshold. Best group wrong: mostly the facade matched '
                                         'to itself turned by 90 deg.')),
    'forest': dict(main=['tuned_inter_q03_m04'],
                   variants=['tuned_inter_q03_m04', 'tuned_inter_q04_m03', 'tuned_intra_v03', 'tuned_intra_v04'],
                   summaries={'summary': (['tuned_inter_q03_m04', 'tuned_inter_q04_m03', 'treelocpp_inter_offset_corrected'],
                                          'treelocpp_inter_offset_corrected'),
                              'summary_intra_v03': (['tuned_intra_v03', 'treelocpp_intra_V03'], 'treelocpp_intra_V03'),
                              'summary_intra_v04': (['tuned_intra_v04', 'treelocpp_intra_V04'], 'treelocpp_intra_V04')},
                   compare=dict(csv='summary_d3_tuned.csv',
                                pair_labels={'inter q V04 / m V03': 'query session V-04, map V-03',
                                             'inter q V03 / m V04': 'query session V-03, map V-04',
                                             'intra V03': 'within session V-03', 'intra V04': 'within session V-04'},
                                labels={'engine': 'tuple hash', 'TreeLoc++ top-1': 'TreeLoc++ (top-1)',
                                        'TreeLoc++ score>=0.0254': 'TreeLoc++ (score threshold)'},
                                note='Wild-Places, Venman sessions V-03 and V-04, tree positions per LiDAR frame. '
                                     'Correct: within 1 m and 5 deg of the ground truth, corrected by the constant '
                                     'offset between the sessions; wrong: answered with another pose. Share of all '
                                     'queries of a pair, including queries with no map frame within 5 m.')),
    # second dataset in the forest folder (variants d2_*, title from the prefixes of forest/demo.json)
    # SAM 2.1 + CLIP objects on EuRoC (item V7): variants obj_* in the EuRoC folder, title and headline from the
    # prefix obj_ of euroc/demo.json; debug files carry the segment view (scripts/vio/objects_debug_view.py)
    'euroc_objects': dict(dir='euroc', main=['obj_t8'], variants=['obj_t8'], summary=[], require_map=True),
    'digiforests': dict(dir='forest', main=['d2_d2x_trunks_frozen', 'd2_d2_trunks_frozen'],
                        variants=['d2_d2x_trunks_frozen', 'd2_d2_trunks_frozen'], summary=[], require_map=True),
}
OVERVIEW = ['boreas', 'euroc', 'vigor', 'floorplan']
OVERVIEW_ALL = ['boreas', 'euroc', 'euroc_objects', 'vigor', 'floorplan', 'forest', 'digiforests']


def folder(name: str) -> Path:
    return ROOT / CONFIG.get(name, {}).get('dir', name)


def maps_known(name: str, variant: str) -> bool:
    """With ``require_map``: the debug files must name or carry their map (the folder holds several)."""
    if not CONFIG.get(name, {}).get('require_map'):
        return True
    f = next(iter(sorted((folder(name) / 'debug' / variant).glob('*.npz'))), None)
    if f is None:
        return False
    import numpy as np
    z = np.load(f, allow_pickle=True)
    return 'map' in z.files or 'map_x' in z.files


def variants_of(name: str) -> list[str]:
    cfg = CONFIG.get(name, {})
    d = folder(name) / 'debug'
    have = sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob('*.npz'))) if d.exists() else []
    return [v for v in cfg.get('variants', have) if v in have] or (have if not cfg.get('variants') else [])


def main_variant(name: str) -> str | None:
    """The variant of the overviews: the first of CONFIG ``main`` that has debug files; None when ``main`` is set
    but none has (the demo is then left out). Without ``main``: a ``*final*`` variant, else the variant with most
    debug files; "open" and baseline variants never."""
    d = folder(name) / 'debug'
    have = sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob('*.npz'))) if d.exists() else []
    have = [v for v in have if maps_known(name, v)]
    cfg = CONFIG.get(name, {})
    if cfg.get('main'):
        return next((v for v in cfg['main'] if v in have), None)
    ok = [v for v in have if 'open' not in v and 'baseline' not in v]
    final = [v for v in ok if 'final' in v]
    if final:
        return final[0]
    return max(ok, key=lambda v: len(list((d / v).glob('*.npz')))) if ok else None


def compare(name: str):
    """Found and wrong of the method next to the baselines (``compare_<demo>.png``)."""
    cfg = CONFIG.get(name, {}).get('compare')
    if not cfg:
        return None
    ddir = folder(name)
    title = f'{D.demo_title(ddir, name, variant=main_variant(name))}: method and baselines'
    if cfg.get('csv'):                  # forest: one summary table with every pair and method
        t = pd.read_csv(ddir / 'results' / cfg['csv'])
        pair = t['pair'].replace(cfg.get('pair_labels', {}))
        table = pd.DataFrame(dict(group=pair + ' (' + t['part'] + ' part)',
                                  method=t['method'].replace(cfg.get('labels', {})), n=t['n'],
                                  found=t['correct'], wrong=t['wrong'], n_out=0, out_answered=0))
        out = figures.comparison_figure(table, ddir / 'figures' / 'compare.png', title,
                                        ylabel='share of all queries of the pair (%)', found_label='correct',
                                        note=cfg.get('note', ''))
    elif cfg.get('groups'):             # per part and place, one category per panel (EuRoC)
        variants = list(cfg['variants'])
        if cfg.get('extra_match'):
            variants += sorted(f.stem for f in (ddir / 'results').glob('*.csv')
                               if cfg['extra_match'] in f.stem and f.stem not in variants)
        labels = dict(cfg.get('labels', {}))
        labels.update({v: f'tuple hash, {v}' for v in variants if v not in labels})
        table = figures.compare_table_by_groups(ddir, variants, labels, cfg['groups'])
        if len(table) < 2:
            return None
        out = figures.comparison_figure(table, ddir / 'figures' / 'compare.png', title, note=cfg.get('note', ''),
                                        widths=cfg.get('widths'))
        cross = cfg.get('cross')
        if cross:                       # cross-session pairs: a figure of their own
            ct = figures.compare_table_by_groups(ddir, variants, labels, cross['groups'])
            if len(ct):
                co = figures.comparison_figure(ct, ddir / 'figures' / 'compare_cross.png',
                                               f'{D.demo_title(ddir, name)}: cross-session pairs', note=cross.get('note', ''),
                                               ylabel='share of cross-session pairs (%)')
                shutil.copy(co, ROOT / '_viz' / f'compare_{name}_cross.png')
    else:
        table = figures.compare_table_from_results(ddir, cfg['variants'], cfg.get('labels'), cfg.get('part'),
                                                   cfg.get('icp', False), cfg.get('group'))
        if len(table) < 2:
            return None
        out = figures.comparison_figure(table, ddir / 'figures' / 'compare.png', title, note=cfg.get('note', ''))
    (ROOT / '_viz').mkdir(exist_ok=True)
    shutil.copy(out, ROOT / '_viz' / f'compare_{name}.png')
    return out


BOREAS_TEST = [('tuple hash, triples + vertical (frozen)', ['engine-tri-test-ab', 'engine-tri-test-c', 'engine-tri-test-de'],
                'ours_engine_tri'),
               ('tuple hash, quads (frozen)', ['vote-test-ab', 'vote-test-c', 'vote-test-de'], 'ours_vote'),
               ('BEVPlace++ (50 candidates, no rejection)', ['bevplace-test-abb2', 'bevplace-test-c', 'bevplace-test-de',
                                                    'bevplace-test-e'], 'bevplace_top50'),
               ('MegaLoc image retrieval', ['megaloc-abc', 'megaloc-de'], 'visual_megaloc')]


def boreas_test():
    """Test split per set: found at place level (percent), wrong answers, not-in-map answered (set E)."""
    from ellipse_recog.eval import metrics as M
    from ellipse_recog.eval.runner import load_results
    rows = []
    for label, runs, method in BOREAS_TEST:
        dfs = [load_results(REPO / 'data/work/runs' / r) for r in runs if (REPO / 'data/work/runs' / r).is_dir()]
        if not dfs:
            continue
        df = pd.concat(dfs).drop_duplicates(['method', 'uid'], keep='last')
        df = df[(df['method'] == method) & (df['split'] == 'test')]
        if not len(df):
            continue
        ans = df['status'] == 'ok'
        ok = M.correct(df, 'place')
        e = df['set'] == 'E'
        for st in ['A', 'B', 'B2', 'C', 'D']:
            sel = df['set'] == st
            if sel.any():
                rows.append(dict(set=st, method=label, n=int(sel.sum()), found=int((ok & sel).sum()),
                                 wrong=int((ans & ~ok & sel).sum()), n_out=int(e.sum()) if st == 'A' else 0,
                                 out_answered=int((ans & e).sum()) if st == 'A' else 0))
        inm = df['set'].isin(['A', 'B', 'B2', 'C', 'D'])
        print(f'{label}: {int((ok & inm).sum())}/{int(inm.sum())} found, {int((ans & ~ok & inm).sum())} wrong, '
              f'{int((ans & e).sum())}/{int(e.sum())} not in map answered')
    if not rows:
        return None
    out = figures.grouped_found_figure(
        pd.DataFrame(rows), ROOT / 'boreas' / 'figures' / 'compare_test.png',
        'LiDAR objects · Boreas: test split', ylabel='found at place level (%)',
        set_labels={'A': 'same direction', 'B': 'opposite direction', 'B2': 'opposite direction',
                    'C': 'other seasons', 'D': 'other seasons,\nopposite direction'},
        note='Boreas test split. Found at place level: answer within 15 m of the truth; wrong answers in brackets above '
             'a bar. Not in map: set E, places off the map route.')
    shutil.copy(out, ROOT / '_viz' / 'compare_boreas_test.png')
    return out


FEW = [('quads (frozen)', [(100, 'boreas/results/planar.csv'), (50, 'boreas/results/l7_planar_k50.csv'),
                           (30, 'boreas/results/l7_planar_k30.csv')]),
       ('quads + likelihood vote weights', [(100, 'prob/results/p_rad_lik__line_count08m.csv'),
                                            (50, 'prob/results/p_rad_lik_k50__line_count08m.csv'),
                                            (30, 'prob/results/p_rad_lik_k30__line_count08m.csv')]),
       ('triples, 8 nearest', [(100, 'boreas/results/l7_tri_t8.csv'), (50, 'boreas/results/l7_tri_t8_k50.csv'),
                               (30, 'boreas/results/l7_tri_t8_k30.csv')])]


def few_landmarks():
    """Found queries against the share of query objects kept (Boreas validation, in-map queries)."""
    series, wrong, n_total = {}, 0, None
    for label, pts in FEW:
        vals = []
        for share, rel in pts:
            f = ROOT / rel
            if not f.exists():
                continue
            t = pd.read_csv(f, dtype={'query': str})
            for c in ('in_map', 'found', 'wrong', 'answered'):
                if c in t:
                    t[c] = t[c].astype(str).str.lower().isin(['true', '1', '1.0'])
            inm = t[t['in_map']] if 'in_map' in t else t
            vals.append((share, int(inm['found'].sum())))
            wrong += int(inm['wrong'].sum()) + (int(t[~t['in_map']]['answered'].sum()) if 'in_map' in t else 0)
            n_total = len(inm)
        if vals:
            series[label] = vals
            print(label, vals)
    if not series:
        return None
    note = ('Boreas validation split, all sets, in-map queries; a random share of the query objects is kept per query. '
            'Found: answer within 15 m of the ground truth (place level). '
            + ('No wrong answer and no answer to a not-in-map query at any point.' if wrong == 0
               else f'{wrong} wrong or not-in-map answers in total.'))
    out = figures.share_lines_figure(series, ROOT / 'boreas' / 'figures' / 'few_landmarks.png',
                                     'Few landmarks: found queries against the share of objects kept', n_total, note)
    shutil.copy(out, ROOT / '_viz' / 'few_landmarks.png')
    return out


def make(name: str, max_n: int, only_summary=False):
    cfg = CONFIG.get(name, {})
    ddir = folder(name)
    vs = [v for v in variants_of(name) if maps_known(name, v)]
    if not vs:
        print(f'{name}: no debug files' + (' that name their map' if cfg.get('require_map') else ''))
        return None
    sums = cfg.get('summaries') or ({'summary': (cfg.get('summary'), cfg.get('baseline'))} if cfg.get('summary') != []
                                    else {})
    for fname, (variants, baseline) in sums.items():
        figures.summary_figure(ddir, ddir / 'figures' / f'{fname}.png', baseline, D.demo_title(ddir, name, variant=vs[0]),
                               variants, subtitle=fname.replace('summary', '').strip('_').replace('_', ' '))
    if only_summary:
        return main_variant(name)
    for v in vs:
        out = ddir / 'rerun' / f'{v}.rrd'
        args = [str(ddir), '--variant', v, '--max', str(max_n), '--save', str(out)]
        if cfg.get('map'):
            args += ['--map', cfg['map']]
        for old in [ddir / 'rerun' / f'{v}.rrd', *(ddir / 'rerun').glob(f'{v}__*.rrd')]:
            old.unlink(missing_ok=True)  # a variant may now give one recording per map
        player.main(args)
        for f in [ddir / 'rerun' / f'{v}.rrd', *(ddir / 'rerun').glob(f'{v}__*.rrd')]:
            if f.exists() and f.stat().st_size > 500e6:
                print(f'WARNING {f} is above 500 MB')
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
    ap.add_argument('--one', action='store_true', help='internal: this process makes one demo, no overviews')
    ap.add_argument('--mem-gb', type=int, default=8, help='memory limit of each per-demo process (mem_run.sh)')
    a = ap.parse_args()
    if a.one:                           # one demo in this process (started by the parent below)
        make(a.demos[0], a.max, only_summary=a.only_overview)
        return
    import subprocess
    for name in a.demos:                # one process per demo, each under its own memory limit
        cmd = [str(REPO / 'scripts/tools/mem_run.sh'), str(a.mem_gb), 'env', '-u', 'PYTHONPATH', 'uv', 'run', 'python',
               __file__, '--one', '--demos', name, '--max', str(a.max)] + (['--only-overview'] if a.only_overview else [])
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode:
            print(f'{name}: FAILED (exit {r.returncode}{", memory limit" if r.returncode == 137 else ""})')
    main = {n: main_variant(n) for n in CONFIG}
    for n, v in main.items():
        if v is None:
            print(f'{n}: no debug files of a main variant {CONFIG.get(n, {}).get("main")}; left out of the overviews')
    out = ROOT / '_viz'
    extra = ['forest', 'digiforests']
    for fname, names, pick in (('overview.png', OVERVIEW, 'success'), ('overview_forest.png', OVERVIEW + extra, 'success'),
                               ('overview_all.png', OVERVIEW_ALL, 'success'), ('hard_cases.png', OVERVIEW + extra, 'hard')):
        demos = []
        for n in names:
            if not main.get(n):
                continue
            cfg = CONFIG.get(n, {})
            if pick == 'hard' and cfg.get('hard'):      # (variant, query or None) named by the demo agent
                v, qn = cfg['hard']
                if (folder(n) / 'debug' / v).is_dir():
                    demos.append((n, folder(n), v, qn, cfg.get('stats')))
                    continue
            demos.append((n, folder(n), main[n], cfg.get('example') if pick == 'success' else None, cfg.get('stats'),
                          cfg.get('prefer')))
        if demos:
            print(figures.overview_figure(demos, out / fname, pick))
    for n, v in main.items():           # the three-panel votes figure of each demo's example
        if v is None:
            continue
        try:
            q, row, _ = figures._pick_example(folder(n), v, CONFIG.get(n, {}).get('example'), 'success',
                                              CONFIG.get(n, {}).get('prefer'))
            if q is not None and q.vote_t is not None:
                m = D.map_of_query(q, folder(n))
                if m is None:
                    mp = D.find_map(folder(n), v)
                    m = D.load_map(mp) if mp is not None else None
                print(figures.votes_figure(q, m, row, out / f'votes_{n}.png', D.demo_title(folder(n), n, variant=v)))
        except Exception as e:
            print(f'{n}: votes figure FAILED {type(e).__name__}: {e}')
    for n, cfg in CONFIG.items():       # where on the map the method works (floor plan)
        cov = cfg.get('coverage')
        if cov and (folder(n) / 'results' / f"{cov['variant']}.csv").exists():
            try:
                r = figures.coverage_figure(folder(n), cov['variant'], cov['maps'], folder(n) / 'figures' / 'coverage.png',
                                            f'{D.demo_title(folder(n), n)}: where the method works', note=cov.get('note', ''))
                shutil.copy(r, ROOT / '_viz' / f'coverage_{n}.png')
                print(r)
            except Exception as e:
                print(f'{n}: coverage FAILED {type(e).__name__}: {e}')
    for fn in (boreas_test, few_landmarks):
        try:
            r = fn()
            if r:
                print(r)
        except Exception as e:
            print(f'{fn.__name__}: FAILED {type(e).__name__}: {e}')
    for n in CONFIG:
        try:
            r = compare(n)
            if r:
                print(r)
        except Exception as e:
            print(f'{n}: comparison FAILED {type(e).__name__}: {e}')


if __name__ == '__main__':
    main()
