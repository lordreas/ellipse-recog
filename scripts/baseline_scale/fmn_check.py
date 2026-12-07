"""Quick summary of one forest_mapnull.py result file (development check): answers, found, wrong, first-candidate place."""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import forest_mapnull as F  # noqa: E402

for pair in sys.argv[1:]:
    f = F.OUT / f'{pair.replace(":", "_")}.jsonl'
    r = [json.loads(x) for x in f.read_text().splitlines()]
    a = [x for x in r if x.get('answer')]
    te = np.array([x['te'] for x in a])
    re = np.array([x['re'] for x in a])
    tall = np.array([x.get('txy', 99.0) for x in r])
    print(pair, 'queries', len(r), 'answers', len(a), 'found 2 m', int(((te <= 2) & (re <= 5)).sum()),
          'found 1 m', int(((te <= 1) & (re <= 5)).sum()), 'wrong >15 m', int((te > 15).sum()),
          'pick within 5 m (before the rule)', int((tall <= 5).sum()),
          'landmarks p50', float(np.median([x['n'] for x in r])))
