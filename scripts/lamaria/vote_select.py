"""Choice of the G4 / G5 settings from the trial rows G4a-c on the development runs (docs/lamaria_gnssokvis.md).

  vote_select.py      -> scripts/lamaria/vote_choice.json, then the G4 and G5 input files of all six runs

Rule (fixed before the trial runs): lowest mean over sequence_2_11 and R_11_5cp of the horizontal no-alignment error
after the final BA; a trial within 0.3 m of the best counts as equal, then the lowest mean causal no-alignment error.
A trial with a run without GPS initialisation is not chosen. Only the development runs are read.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GNS = Path('/home/leonard/git/ellipse-recog/data/work/demos/lamaria_gnssokvis')
DEV = ['sequence_2_11', 'R_11_5cp']
ALL = ['sequence_2_11', 'R_11_5cp', 'R_12_10cp', 'sequence_1_19', 'R_13_15cp', 'sequence_1_20']
TRIALS = ['G4a', 'G4b', 'G4c']


def main():
    res = {}
    for t in TRIALS:
        f, c = [], []
        for s in DEV:
            p = GNS / 'eval' / f'{t}_r1_{s}.json'
            r = json.loads(p.read_text()) if p.exists() else {}
            f.append((r.get('na_final') or {}).get('h', np.nan))
            c.append((r.get('na_causal') or {}).get('h', np.nan))
        res[t] = dict(final_h=float(np.mean(f)), causal_h=float(np.mean(c)),
                      settings=json.loads((GNS / 'gnss' / DEV[0] / t / 'settings.json').read_text()))
    ok = {t: v for t, v in res.items() if np.isfinite(v['final_h']) and np.isfinite(v['causal_h'])}
    best = min(v['final_h'] for v in ok.values())
    near = [t for t, v in ok.items() if v['final_h'] <= best + 0.3]
    pick = min(near, key=lambda t: ok[t]['causal_h'])
    st = res[pick]['settings']
    out = dict(trials=res, chosen=pick, settings=st)
    (HERE / 'vote_choice.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))
    args = ['--sigma', str(st['sigma']), '--every', str(st['every']), '--drop', str(st['drop'])]
    if st['sigma_low'] is not None:
        args += ['--sigma-low', str(st['sigma_low']), '--conf-low', str(st['conf_low'])]
    for row, ver in (('G4', 'V1_gfbc'), ('G5', 'V1_gfb')):
        subprocess.run([sys.executable, str(HERE / 'vote_prep.py'), row, ver, *ALL, *args], check=True)


if __name__ == '__main__':
    main()
