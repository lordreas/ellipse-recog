"""Append one dated line to the progress file of the agent "seq" (data/work/demos/_status/seq.md).

    env -u PYTHONPATH uv run python scripts/aerial/sq_note.py "M1: ..."
"""
import datetime
import os
import sys

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
PATH = f'{WORK}/demos/_status/seq.md'

if __name__ == '__main__':
    new = not os.path.exists(PATH)
    with open(PATH, 'a') as f:
        if new:
            f.write('# Progress of the agent "seq" (brief data/work/demos/_status/brief_seq.md)\n\n')
        f.write(f'- {datetime.datetime.now():%Y-%m-%d %H:%M} {" ".join(sys.argv[1:])}\n')
    print(open(PATH).read())
