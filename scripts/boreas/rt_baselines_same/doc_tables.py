"""Fills the table markers of docs/boreas_rt_baselines_same.md from the evaluator outputs (rtbs_eval.py).

  doc_tables.py      replaces every <!-- T:name --> ... <!-- /T --> block with the current table
"""
import re
from pathlib import Path

MAIN = Path('/home/leonard/git/ellipse-recog')
O = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines_same'
DOC = MAIN / 'docs' / 'boreas_rt_baselines_same.md'


def section(f, head):
    """The table that follows the heading line starting with `head` in file f."""
    lines = f.read_text().splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(head))
    out, started = [], False
    for x in lines[i + 1:]:
        if x.startswith('|'):
            out.append(x)
            started = True
        elif started:
            break
    return '\n'.join(out)


T = {
    'dir_a': section(O / 'eval_ufa_a' / 'summary.md', '## Per method, all routes'),
    'dir_stored': section(O / 'eval' / 'summary.md', '## Per method, all routes'),
    'dir_ufa3': section(O / 'eval_ufa3' / 'summary.md', '## Per method, all routes'),
    'route_a': section(O / 'eval_ufa_a' / 'summary.md', '## Per method and route'),
    'fall_a': section(O / 'eval_ufa_a' / 'summary.md', '## Fall-off'),
    'far_stored': section(O / 'eval' / 'summary.md', '## Places not in the map'),
    'far_a': section(O / 'eval_ufa_a' / 'summary.md', '## Places not in the map'),
    'single_all': section(O / 'eval' / 'single_vs_joined.md', 'All routes except the control'),
    'single_route': section(O / 'eval' / 'single_vs_joined.md', '| Route |') if False else '',
}
lines = (O / 'eval' / 'single_vs_joined.md').read_text().split('\n\n')[0]
T['single_route'] = lines
s = DOC.read_text()
for k, v in T.items():
    s = re.sub(rf'<!-- T:{k} -->.*?<!-- /T -->', lambda m: f'<!-- T:{k} -->\n{v}\n<!-- /T -->', s, flags=re.S)
DOC.write_text(s)
print('filled', len(T))
