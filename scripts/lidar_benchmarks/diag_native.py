"""Diagnosis of a native runner failure (STD on NCLT): resident memory at READY and the index of the failing query.

  diag_native.py --method std --data nclt --qseq 2012-05-26
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402


def rss_gb(pid):
    for ln in Path(f'/proc/{pid}/status').read_text().splitlines():
        if ln.startswith('VmRSS:'):
            return int(ln.split()[1]) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='std')
    ap.add_argument('--data', default='nclt')
    ap.add_argument('--qseq', default='2012-05-26')
    a = ap.parse_args()
    D = Dm.dataset(a.data)
    ent = D.sampled(D.MAP, 2.0)
    mp = X.kf_clouds_at(D, X.kf_root(a.data), D.MAP, ent)
    lst = Path(tempfile.mkdtemp(prefix='kf-diag-')) / 'map_list.txt'
    lst.write_text('\n'.join(mp) + '\n')
    r = L.Runner(a.method, 'serve', {}, str(lst))
    print('READY', r.ready, f'rss {rss_gb(r.proc.pid):.2f} GB', 'log', r.tmp, flush=True)
    q = D.sampled(a.qseq)
    qp = X.kf_clouds_at(D, X.kf_root(a.data), a.qseq, q)
    for k, p in enumerate(qp):
        try:
            r.ask(p)
        except RuntimeError as e:
            print(f'failed at query {k} (frame {q[k]}, {p}): {e}; code {r.proc.poll()}', flush=True)
            return
        if k % 500 == 0:
            print(k, f'rss {rss_gb(r.proc.pid):.2f} GB', flush=True)
    print('all queries answered', flush=True)


if __name__ == '__main__':
    main()
