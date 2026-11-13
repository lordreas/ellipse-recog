"""The summary table of the EuRoC demo: engine rows (final and causal query side) with three acceptance lines, then
the baselines. Lines, all chosen on the tune part (V1 queries):
  (a) plain: zero wrong among the answers of the tune part (decide.py default);
  (b) margin 1.0: the line lies above every false group of the tune part (decide.py --margin 1.0);
  (c) margin 1.5: the pre-stated rule of the lead session, taken from Boreas (decide.py --margin 1.5).
(b) and (c) were added after the line-(a) results were seen. Cells: found / n, wrong.

Usage: env -u PYTHONPATH uv run python scripts/vio/final_table.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402

ROWS = [('quads take 5', 'grav_tilt_t5', 'grav_tilt_t5_cs'),
        ('quads take 8', 'grav_tilt_t8', 'grav_tilt_t8_cs'),
        ('triples take 5', 'tri_t5_g32', 'tri_t5_g32_cs'),
        ('covariance gate, take 5', 'cov_grav_tilt_t5', 'cov_grav_tilt_t5_c'),
        ('SAM + CLIP objects (V7), triples take 8', 'obj_t8', 'obj_t8_cs'),
        ('SAM + CLIP objects (V7), triples take 5', 'obj_t5', 'obj_t5_cs'),
        ('SAM + CLIP objects (V7), take 8, CLIP check 0.85', 'obj_t8_f85', 'obj_t8_f85_cs')]
BASE = [('feature-only: DINOv2 + SuperPoint/LightGlue + PnP', 'visual'),
        ('BRISK descriptors + 3D-3D RANSAC (agent okvis)', 'baseline_brisk'),
        ('OKVIS2-X place recognition, line from tune', 'baseline_okvis'),
        ('OKVIS2-X place recognition, native', 'baseline_okvis_native')]
LINES = [('a', ''), ('b', '_m1.0'), ('c', '_m1.5')]


def ensure(raw: str, suffix: str) -> str | None:
    name = raw + suffix
    if not (E.WORK / 'raw' / f'{raw}.csv').exists():
        return None
    res = E.WORK / 'results' / f'{name}.summary.json'
    if not res.exists() or res.stat().st_mtime < (E.WORK / 'raw' / f'{raw}.csv').stat().st_mtime:
        args = ['env', '-u', 'PYTHONPATH', 'uv', 'run', 'python', 'scripts/vio/decide.py', raw, '--by-room']
        if suffix:
            args += ['--margin', suffix.split('_m')[1], '--out', name]
        elif raw == 'baseline_okvis_native':      # OKVIS's own decision: any recognition in the window
            args += ['--line', '1', '0']
        subprocess.run(args, cwd=E.REPO, check=True, capture_output=True)
    return name


def cells(name: str) -> list[str]:
    s = json.loads((E.WORK / 'results' / f'{name}.summary.json').read_text())
    br, t, r = s['report_by_room'], s['tune'], s['report']
    f = lambda c: f"{c['found']} / {c['n']}, {c['wrong']}"
    nim = f"{t['not_in_map']['answered']} + {r['not_in_map']['answered']} / {t['not_in_map']['n'] + r['not_in_map']['n']}"
    return [f(t['in_map']), f(br['V2']['in_map']), f(br['MH']['in_map']), f(t['cross']), f(r['cross']), nim]


def main():
    hdr = ['V1 tune', 'V2 report', 'MH report', 'cross tune', 'cross report', 'not in map answered']
    print('| row | query side | line | ' + ' | '.join(hdr) + ' |')
    print('|' + '---|' * (3 + len(hdr)))
    for label, fin, cau in ROWS:
        for side, raw in (('final', fin), ('causal', cau)):
            for ln, suf in LINES:
                name = ensure(raw, suf)
                if name is None:
                    print(f'| {label} | {side} | {ln} | ' + ' | '.join(['-'] * len(hdr)) + ' |')
                    continue
                print(f'| {label} | {side} | {ln} | ' + ' | '.join(cells(name)) + ' |')
    for label, raw in BASE:
        name = ensure(raw, '')
        if name is not None:
            print(f'| {label} | - | a | ' + ' | '.join(cells(name)) + ' |')


if __name__ == '__main__':
    main()
