"""The new cross-dataset reference against the stored joint-map run (docs/scale_limits.md section 10.3): per pack and
method, found / near / wrong place / answers in another dataset in both runs, and query by query the queries with
another status and with a changed top count; the working memory median per query (GPU peak - resident).

    env -u PYTHONPATH uv run python scripts/limits/all5bu_table.py [stored run] [new run]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from compare import compare, load  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402

PACKS = ('gs-val', 'gs-test', 'fw', 'cc', 'venman', 'd2')
PAIRS = (('v3_quat_nb_q', 'v3_quat_nb_q8'), ('ours_gpu_tri_comb', 'ours_gpu_tri_comb'))


def rows(run: str, pack: str, meth: str) -> list[dict]:
    p = work_root() / 'runs' / run / 'results' / pack / f'{meth}.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def classes(rs: list[dict]) -> dict:
    out = {k: sum(r['cls'] == k for r in rs) for k in ('found', 'near', 'wrong', 'false', 'none')}
    out['other'] = sum(r['cls'] in ('near', 'wrong', 'false') and r.get('ans_part') not in (None, r['dataset'])
                       for r in rs)
    w = [r['t_gpu_peak_mb'] - r['t_gpu_resident_mb'] for r in rs if r.get('t_gpu_peak_mb') is not None]
    out['work'] = float(np.median(w)) if w else float('nan')
    out['ms'] = 1000 * float(np.median([r['t_backend_s'] for r in rs if r.get('t_backend_s') is not None]))
    return out


def main():
    old, new = (sys.argv[1:3] + ['cross-joint-all5bu', 'ref2-cross-all5bu'][len(sys.argv[1:3]):])[:2]
    lines = ['| Pack | Method: stored -> new | Queries | Found | Near | Wrong place (in another dataset) | Same status | '
             'Top count changed | Largest pose difference (same answer) | Working MB median | Engine ms median |',
             '|' + '---|' * 11]
    for pk in PACKS:
        for mo, mn in PAIRS:
            a, b = rows(old, pk, mo), rows(new, pk, mn)
            ca, cb = classes(a), classes(b)
            c = compare(load(f'{old}/{pk}:{mo}'), load(f'{new}/{pk}:{mn}'), cross=True)
            lines.append(f"| {pk} | `{mo}` -> `{mn}` | {len(b):,} | {ca['found']:,} -> {cb['found']:,} | "
                         f"{ca['near']} -> {cb['near']} | {ca['wrong'] + ca['false']} ({ca['other']}) -> "
                         f"{cb['wrong'] + cb['false']} ({cb['other']}) | {c['same_status']:,} | {c['top_count_changed']:,} | "
                         f"{c['max_t_diff_m']:.1e} m | {ca['work']:.0f} -> {cb['work']:.0f} | {ca['ms']:.1f} -> {cb['ms']:.1f} |")
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
