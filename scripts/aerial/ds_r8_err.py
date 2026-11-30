"""Round 8 (agent "desc"): position error of true corner matches between query and map (ORACLE reference for the
tolerance sweep). Every 5th query (DS_EVERY=5) of AMtown01 tune, AMtown02, AMvalley01; 30,000 corners per km2;
a true match = the nearest map corner within 3 m at the true pose with the direction within 10 deg and the 8-byte
code within Hamming 23 (bank of the true heading). Output: results/ds-r8-err.csv (median, 90%, 95% per flight).

    DS_EVERY=5 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r8_err.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402

det, mp, half = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19', 12500.0
from ellipse_recog.aerial import pieces as PC  # noqa: E402
mx = np.asarray(PC.box_landmarks(mp, half))[:, :2]
md = np.asarray(PC.box_dirs(mp, half, det), np.float64)
mc = np.load(R3.code_path(mp, half))
tree = cKDTree(mx)
rows = []
for s in ('AMtown01-tune', 'AMtown02', 'AMvalley01'):
    seq = DV.make_seq(s)
    qcf = np.load(R3.qcode_path(s, det))
    ds = []
    for f in seq.frames:
        R, t, _ = seq.truth(int(f))
        R, t = np.asarray(R)[:2, :2], np.asarray(t)[:2]
        h = DV.heading(R)
        q80, qd = seq.points(int(f), det)
        dd, jj = tree.query(q80 * seq.agl(int(f)) / 80.0 @ R.T + t, distance_upper_bound=3.0)
        ok = np.isfinite(dd)
        ok[ok] = D.angdiff(qd[ok] + h, md[jj[ok]], np.pi / 2) <= math.radians(10.0)
        b = int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12
        ok[ok] = R3.POP[qcf[f'f{int(f)}'][b][ok] ^ mc[jj[ok]]].sum(-1) <= 23
        ds.append(dd[ok])
    d = np.concatenate(ds)
    rows.append(dict(flight=s, matches=len(d), median=float(np.median(d)), p90=float(np.quantile(d, 0.9)),
                     p95=float(np.quantile(d, 0.95)), share_below_1m=float(np.mean(d <= 1.0))))
df = pd.DataFrame(rows)
df.to_csv(f'{D.RES}/ds-r8-err.csv', index=False)
print(df.round(3).to_string(index=False))
