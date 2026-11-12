"""All DigiForests plots with the frozen generic pipeline (2026-11-13): extract ("trunks" values), second
levelling, evaluation inside each session (time blocks) and, for plots with several sessions, across sessions
(map = the 2023-03 session). Every top group is stored; the frozen line and the ratio rule are applied after.

    digiforests_all.py <plot> [<plot> ...]      plots: c1 d2 m1 m2 m3 m4 m5
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2_digiforests as D  # noqa: E402
from digiforests import axis_level, load_xyz  # noqa: E402

G = '{"vote_dof": "gravity", "accept_count": 0.0, "accept_slope": 0.0, "extra": {"fit": "gravity", "lookup_chunk": 128}}'


def level2(plot, variant='trunks'):
    for s in D.sessions(plot):
        dst = D.OUT / f'{plot}_{D.session_name(s)}_level2.npz'
        if dst.exists():
            continue
        z = np.load(D.OUT / f'{plot}_{D.session_name(s)}_{variant}.npz')
        L2s, nax = [], []
        for k, f in enumerate(z['files']):
            L2, n = axis_level(load_xyz(s / 'ground_clouds' / str(f)) @ z['L'][k][:3, :3].T)
            L2s.append(L2); nax.append(n)
        np.savez_compressed(dst, files=z['files'], L2=np.array(L2s), n_axes=np.array(nax))
        print(plot, D.session_name(s), 'axes median', np.median(nax), flush=True)


if __name__ == '__main__':
    for plot in sys.argv[1:]:
        ns = lambda **kw: argparse.Namespace(**{**dict(plot=plot, variant='trunks', kind='objects', part='report', stride=1, qstride=1,
                                                      engine_json=G, chance=False, debug=0, force=False, level2=True, map_session=''), **kw})
        D.extract(ns())
        level2(plot)
        D.evaluate(ns(name=f'dfa_{plot}_in'))
        names = [D.session_name(s) for s in D.sessions(plot)]
        m = [n for n in names if n.startswith('2023-03')]
        if len(names) > 1 and m:
            D.evaluate(ns(name=f'dfa_{plot}_x', map_session=m[0]))
