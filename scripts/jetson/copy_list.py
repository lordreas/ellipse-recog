"""Copy list of the Jetson (files under WORK_ROOT that the workstation runs of bench.py opened, plus the front-end
samples), with sizes. Writes WORK_ROOT/demos/jetson/copy_list.txt (paths relative to WORK_ROOT) for
``rsync --files-from``.

    WORK_ROOT=... python scripts/jetson/copy_list.py
"""
from __future__ import annotations

import json
import os

from common import BENCH, WORK

fs = set()
for p in (BENCH / 'out' / 'ws').glob('*.json'):
    if not p.name.startswith('fe_'):
        fs |= set(json.loads(p.read_text())['files'])
fs |= {f'demos/jetson/fe/{d}.npz' for d in ('gs', 'fw', 'sp')}
tot = 0
for f in sorted(fs):
    s = os.path.getsize(WORK / f)
    tot += s
    print(f'{s / 2 ** 20:9.1f} MB  {f}')
print(f'{tot / 2 ** 30:.3f} GB in {len(fs)} files')
(BENCH / 'copy_list.txt').write_text('\n'.join(sorted(fs)) + '\n')
