"""Synthetic demo folders (2D and 3D) in the format of the agent rules, for developing the player.

  env -u PYTHONPATH uv run python scripts/viz/make_synthetic.py <out_dir>
writes <out_dir>/syn2d and <out_dir>/syn3d.
"""
import sys
from pathlib import Path

from ellipse_recog.viz.synthetic import make_demo

out = Path(sys.argv[1])
for d in (2, 3):
    print(make_demo(out / f'syn{d}d', dim=d))
