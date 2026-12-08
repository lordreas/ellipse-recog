"""The size bench (scripts/scale_lookup/bench.py) under the selector study's own name, so that a process of this study
is not mistaken for a run of the scale study (docs/selector.md). Same arguments as bench.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scale_lookup'))
import bench  # noqa: E402

if __name__ == '__main__':
    bench.main()
