"""Table of section 11 of docs/scale_lookup.md: sub-cell order against D1 (development query sets; ground truth in the
evaluation only). Cells: found / near / wrong / distractor; reads and candidates (medians); oracle = true place is the
first group (positives); x100 = out-of-map answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

ROWS = [('U, room (no cap)', 'member=65536'), ('U, sub-cell order (no cap)', 'member=65536_sub'),
        ('D1: K = 4,096 per cell', 'member=65536+ccap=4096'), ('K = 8,192 per cell', 'member=65536+ccap=8192'),
        ('K = 16,384 per cell', 'member=65536+ccap=16384'),
        ('sub-cells, K_s = 256, stored descriptors', 'member=65536+ccap=256_subf'),
        ('sub-cells, K_s = 512, stored descriptors', 'member=65536+ccap=512_subf'),
        ('sub-cells, K_s = 1,024, stored descriptors', 'member=65536+ccap=1024_subf'),
        ('sub-cells, K_s = 2,048, stored descriptors', 'member=65536+ccap=2048_subf')]


def cell(qs, st, v):
    s = A.summary(qs, st, v)
    if s is None:
        return '-'
    if st.startswith('x'):
        return f"{s['answers']}"
    return (f"{s['found']} / {s['near']} / {s['wrong']} / {s['distractor']}; {s['exam'] / 1e6:.0f} M; "
            f"{s['cand'] / 1e6:.2f} M; {s['rank0']}")


for qs, steps in (('k13', ('own', '100', 'x100')), ('n0526', ('own', '100', 'm300', 'x100'))):
    print(f'\n**{qs}** (cells: found / near / wrong / distractor; reads; candidates; oracle true place first)\n')
    print('| variant | ' + ' | '.join(steps) + ' |')
    print('|' + '---|' * (len(steps) + 1))
    for name, v in ROWS:
        print(f'| {name} | ' + ' | '.join(cell(qs, st, v) for st in steps) + ' |')
