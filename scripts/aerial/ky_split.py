"""The pieces of a piece run that are not saved yet, split into k comma lists (agent "key"): to restart a run in k
processes. Prints one list per line (round robin over the remaining pieces in index order).

    env -u PYTHONPATH uv run python scripts/aerial/ky_split.py <tag> <n pieces> <k> [<strip>]
"""
import os
import sys

RUNS = os.path.join(os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work'), 'demos/aerial/pieces_runs')
tag, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
st = sys.argv[4] if len(sys.argv) > 4 else '0'
left = [p for p in range(n) if not os.path.exists(f'{RUNS}/{tag}/s{st}/{p:04d}.npz')]
for i in range(k):
    print(','.join(str(p) for p in left[i::k]))
