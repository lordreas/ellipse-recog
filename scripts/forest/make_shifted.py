"""Copies of the Wild-Places map sessions whose trajectory is shifted by the constant offset between the
ground truths of the two sessions (measured from the trees, ``d3_treeloc.session_offset``). Tree CSVs are
symbolic links; only ``trajectory.txt`` changes. Used to run TreeLoc++ against the corrected ground truth."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3_treeloc import session_offset  # noqa: E402
from treeloc_data import FOREST, load_session  # noqa: E402

SRC = FOREST / 'ext/TreeLoc-plusplus/data'
info = {}
for q, m in (('V03', 'V04'), ('V04', 'V03')):
    o = session_offset(load_session('inter', q), load_session('inter', m))     # map tree - query tree
    info[f'q{q}_m{m}'] = o.tolist()
    dst = FOREST / 'shifted' / f'Wild_{m}'
    dst.mkdir(parents=True, exist_ok=True)
    for f in (SRC / f'Wild_{m}').glob('TreeManagerState_*.csv'):
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f)
    lines = []
    for line in (SRC / f'Wild_{m}' / 'trajectory.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            lines.append(line)
            continue
        v = line.split()
        xyz = np.array(v[1:4], float) - o
        lines.append(' '.join([v[0], *[repr(float(a)) for a in xyz], *v[4:]]))
    (dst / 'trajectory.txt').write_text('\n'.join(lines) + '\n')
(FOREST / 'shifted' / 'offsets.json').write_text(json.dumps(info, indent=1))
print(info)
