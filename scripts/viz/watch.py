"""Watch the demo folders and redo the recordings and figures when the files of a demo change.

  env -u PYTHONPATH uv run python scripts/viz/watch.py [--every 300] [--hours 14]

Every ``--every`` seconds: a signature per demo (names, sizes and times of the debug files of the CONFIG
variants of ``make_all.py``, of the result files and of ``demo.json``). When it changed, ``make_all.py`` runs for
that demo (recordings, figures), then once for the overviews and comparisons. Log: ``data/work/demos/_viz/watch.log``.
Stops after ``--hours``. Every job runs under ``scripts/tools/mem_run.sh 8``; it only writes the files of the
agent ``viz``. Start it itself under a small limit: ``scripts/tools/mem_run.sh 2 env -u PYTHONPATH uv run python
scripts/viz/watch.py``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'viz'))
import make_all  # noqa: E402


def signature(name: str) -> tuple:
    d = make_all.folder(name)
    cfg = make_all.CONFIG.get(name, {})
    names = set(cfg.get('variants') or []) | set(cfg.get('main') or [])
    files = []
    for v in sorted(names):
        files += sorted((d / 'debug' / v).glob('*.npz'))
    files += sorted((d / 'results').glob('*.csv')) + [d / 'demo.json']
    return tuple((str(f), f.stat().st_size, int(f.stat().st_mtime)) for f in files if f.exists())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--every', type=int, default=300)
    ap.add_argument('--hours', type=float, default=14.0)
    a = ap.parse_args()
    log = make_all.ROOT / '_viz' / 'watch.log'
    log.parent.mkdir(exist_ok=True)
    seen = {n: signature(n) for n in make_all.CONFIG}
    end = time.time() + 3600 * a.hours
    cmd = [str(REPO / 'scripts/tools/mem_run.sh'), '8', 'env', '-u', 'PYTHONPATH', 'uv', 'run', 'python',
           str(REPO / 'scripts/viz/make_all.py')]
    while time.time() < end:
        time.sleep(a.every)
        changed = [n for n in make_all.CONFIG if signature(n) != seen[n]]
        if not changed:
            continue
        time.sleep(60)                  # let the writer finish
        with open(log, 'a') as f:
            f.write(f"{time.strftime('%H:%M')} changed: {' '.join(changed)}\n")
            f.flush()
            r = subprocess.run(cmd + ['--demos', *changed], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
            bad = [ln for ln in r.stdout.splitlines() if any(w in ln for w in ('FAILED', 'WARNING', 'left out', 'Error'))]
            f.write('\n'.join(bad) + (f"\n{time.strftime('%H:%M')} done, exit {r.returncode}\n"))
        seen.update({n: signature(n) for n in changed})


if __name__ == '__main__':
    main()
