"""summary.json and report.md for one run directory."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

REFERENCE = ('keyframe_oracle',)
HIDDEN = ('oracle', 'abstain')


def _pct(v):
    return '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{100 * v:.1f}'


def write_report(run_dir: Path, df: pd.DataFrame) -> dict:
    manifest = json.loads((run_dir / 'manifest.json').read_text()) if (run_dir / 'manifest.json').exists() else {}
    has_icp = 'te_icp' in df and df['te_icp'].notna().any()
    rec = M.recall_table(df)
    summary = {'recall': rec.replace({np.nan: None}).to_dict('records')}
    for (m, s), g in df[df['label'].isin(M.IN_MAP)].groupby(['method', 'set'], sort=False):
        for lvl in ('place', '2m5d', '0.5m5d'):
            for icp in ([False, True] if has_icp else [False]):
                lo, hi = M.block_bootstrap(g, lvl, icp)
                summary.setdefault('ci', []).append({'method': m, 'set': s, 'level': lvl, 'icp': icp, 'lo': lo, 'hi': hi})
    pr = []
    for m, g in df.groupby('method', sort=False):
        for lvl in ('place', '2m5d', '0.5m5d'):
            for icp in ([False, True] if has_icp else [False]):
                for sc in (['score', 'fitness'] if icp else ['score']):
                    if sc not in g:
                        continue
                    _, p, r = M.pr_curve(g, lvl, icp, sc)
                    entry = {'method': m, 'level': lvl, 'icp': icp, 'score': sc, 'ap': M.average_precision(p, r)}
                    val, test = g[g['split'] == 'validation'], g[g['split'] == 'test']
                    if len(val) and len(test):
                        entry.update({f'op_{k}': v for k, v in M.operating_point(val, test, lvl, icp, score=sc).items()})
                    pr.append(entry)
    summary['pr'] = pr
    summary['timing'] = M.timing_table(df).replace({np.nan: None}).to_dict('records')
    summary['maps'] = {k: {kk: v.get(kk) for kk in ('build_s', 'map_bytes')} for k, v in manifest.get('maps', {}).items()}
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))

    lines = [f"# Run {manifest.get('run', {}).get('name', run_dir.name)}", '',
             f"git `{manifest.get('git', '?')}`, map split `{manifest.get('run', {}).get('map_split', '?')}`, "
             f"budget {manifest.get('run', {}).get('budget_s')} s, {len(df['uid'].unique())} queries.", '']
    if manifest.get('incomplete_data'):
        lines += ['**Development run on incomplete data: do not report.**', '']
    lines += ['Success rate of the returned pose (top-1, no acceptance threshold), in-map queries, %. '
              'Each cell: before ICP / after ICP. Levels: place = within 15 m; then (2 m, 5°), (0.5 m, 5°), (0.25 m, 2°).', '']
    # a run with only not-in-map queries has no in-map rows, and then no columns either
    shown = rec if rec.empty else (rec[~rec['method'].isin(HIDDEN)] if (~rec['method'].isin(HIDDEN)).any() else rec)
    for s, g in (shown.groupby('set', sort=False) if not shown.empty else ()):
        lines += [f'### Set {s}', '', '| method | n | place | 2 m, 5° | 0.5 m, 5° | 0.25 m, 2° | median error (place hits) | answered |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for _, r in g.iterrows():
            cells = [f"{_pct(r[L])} / {_pct(r[L + '_icp'])}" if has_icp else _pct(r[L]) for L, _, _ in M.LEVELS]
            med = f"{r['med_te']:.2f} m, {r['med_re']:.2f}°" if np.isfinite(r['med_te']) else '–'
            name = r['method'] + (' (reference)' if r['method'].split('@')[0] in REFERENCE else '')
            lines.append(f"| {name} | {r['n']} | " + ' | '.join(cells) + f" | {med} | {_pct(r['answered'])} |")
        lines.append('')
    if has_icp and not shown.empty:
        lines += [f'### Reference: ICP with a fitness gate of {M.FITNESS_GATE}', '',
                  'The ICP result is used only if its fitness reaches the gate; otherwise the pose of the method '
                  'stays. Each cell: after ICP / after ICP with the gate, %.', '',
                  '| set | method | place | 2 m, 5° | 0.5 m, 5° | 0.25 m, 2° |', '|---|---|---:|---:|---:|---:|']
        for _, r in shown.iterrows():
            lines.append(f"| {r['set']} | {r['method']} | " +
                         ' | '.join(f"{_pct(r[L + '_icp'])} / {_pct(r[L + '_gate'])}" for L, _, _ in M.LEVELS) + ' |')
        lines.append('')
    tt = M.timing_table(df)
    if not tt.empty:
        lines += ['### Time per query (median / 95th percentile, s)', '', '| method | localize | ' +
                  ('ICP | ' if has_icp else '') + 'stages |', '|---|---:|' + ('---:|' if has_icp else '') + '---|']
        for _, r in tt.iterrows():
            stages = ', '.join(f"{c[2:-4]} {r[c]:.3f}" for c in tt.columns if c.startswith('t_') and c.endswith('_med')
                               and pd.notna(r[c]))
            icp = f"{r.get('refine_s_med', np.nan):.3f} / {r.get('refine_s_p95', np.nan):.3f} | " if has_icp else ''
            lines.append(f"| {r['method']} | {r['total_s_med']:.3f} / {r['total_s_p95']:.3f} | {icp}{stages} |")
        lines.append('')
    if pr:
        lines += ['### Precision-recall', '', 'AP over the method score (and over ICP fitness after ICP). Operating point: '
                  'lowest threshold with validation precision >= 0.95, applied to the test split.', '',
                  '| method | level | ICP | score | AP | test precision | test recall |', '|---|---|---|---|---:|---:|---:|']
        for e in pr:
            if e['method'] in HIDDEN:
                continue
            lines.append(f"| {e['method']} | {e['level']} | {'after' if e['icp'] else 'before'} | {e['score']} | "
                         f"{e['ap']:.3f} | {_pct(e.get('op_precision'))} | {_pct(e.get('op_recall'))} |")
        lines.append('')
    (run_dir / 'report.md').write_text('\n'.join(lines))
    return summary
