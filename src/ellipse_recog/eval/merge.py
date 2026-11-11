"""Merge several run directories (e.g. method groups run in parallel) into one report.

``python -m ellipse_recog.eval.merge <out_dir> <run_dir> [<run_dir> ...]``

Results are concatenated; when the same method answered the same query in
several runs, the row of the last run given is kept; manifests are combined under ``runs``; the report and
figures are written for the merged table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .report import write_report
from .runner import load_results


def merge(out: Path, runs: list[Path]) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    parts, manifests = [], {}
    for r in runs:
        parts.append(load_results(r))
        manifests[r.name] = json.loads((r / 'manifest.json').read_text())
    df = pd.concat(parts, ignore_index=True).drop_duplicates(['method', 'uid'], keep='last').reset_index(drop=True)
    first = next(iter(manifests.values()))
    merged = {**first, 'runs': manifests, 'maps': {k: v for m in manifests.values() for k, v in m.get('maps', {}).items()},
              'incomplete_data': any(m.get('incomplete_data') for m in manifests.values())}
    (out / 'manifest.json').write_text(json.dumps(merged, indent=1, default=str))
    df.to_parquet(out / 'results.parquet', index=False)
    (out / 'results').mkdir(exist_ok=True)
    for m, g in df.groupby('method', sort=False):
        g.to_json(out / 'results' / f'{m}.jsonl', orient='records', lines=True)
    write_report(out, df)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--figures', action='store_true')
    a = ap.parse_args(argv)
    merge(a.out, a.runs)
    if a.figures:
        from ..viz import plots
        plots.main([str(a.out)])
    print(a.out / 'report.md')


if __name__ == '__main__':
    main()
