"""Runs odo_var.py with the lc module of the given tree imported first (the boreas-night worktree that odo_var's
Road Trip loader puts on the path has an older lc without boreas_ref_times)."""
import runpy
import sys
tree = sys.argv.pop(1)
sys.path.insert(0, tree + '/scripts/lidar_benchmarks')
import lc  # noqa: E402,F401
sys.argv[0] = tree + '/scripts/runtime_engine/odo_var.py'
runpy.run_path(sys.argv[0], run_name='__main__')
