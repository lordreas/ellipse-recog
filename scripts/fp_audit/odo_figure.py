"""False-answer audit, section 10.1: top view of the scan where the odometry of rows 19-20 fails (Road Trip loop
2024-12-04, drive 11-56, scan 3748) and of a scan of the same drive where it holds (scan 1000)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import odo_check as C  # noqa: E402

d = C.Drive('2024-12-04-11-56')
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True, sharey=True)
for ax, i, name in ((axs[0], 3748, 'scan 3748 (odometry fails)'), (axs[1], 1000, 'scan 1000 (odometry holds)')):
    p = d.D.scan(None, i)
    p = p[(np.abs(p[:, 0]) < 60) & (np.abs(p[:, 1]) < 60)]
    hi = p[:, 2] > -1.0
    ax.scatter(p[~hi, 0], p[~hi, 1], s=0.2, c='0.7', label='points 1 m or more below the sensor')
    ax.scatter(p[hi, 0], p[hi, 1], s=0.2, c='tab:blue', label='points above that')
    ax.set_aspect('equal')
    ax.set_xlabel('x in the scan frame (m)')
    ax.legend(loc='lower left', markerscale=20, fontsize=7, title=name, title_fontsize=7)
axs[0].set_ylabel('y in the scan frame (m)')
fig.suptitle('Road Trip loop 2024-12-04, drive 11-56: top view of two scans')
fig.savefig(HERE.parents[1] / 'docs' / 'figures' / 'fp_audit' / 'odo_l1204_scans.png', dpi=80, bbox_inches='tight')
