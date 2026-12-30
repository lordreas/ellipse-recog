"""Front-end study on Oxford Spires, round 2, agent indoormap: map statistics of a submap from the views of another
map (no default changes; the stored path is untouched).

fe_engine_diag.py run / eval (outputs under OUT/<tag>, map and engine caches copied from the candidate), with one
optional change: --views-from C takes the statistic views of the map-only step from candidate C (the map landmarks
of C that each viewpoint of C observed, final_spires.map_views on C's map), while the engine map is the candidate's
own map. Without --views-from this is fe_engine_diag.py exactly.

The map-only step is unchanged otherwise: every view is a query against the candidate's map; the hypotheses within
map_statistics.EXCLUSION_RADIUS (30 m, horizontal) of the viewpoint are the same place and dropped; the first 5 beyond
give the wrong-place statistics (best count, lead, object count).

  fe_statviews.py run|eval --tag T --cand C [--eng JSON] [--views-from C2]
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe_engine_diag as D  # noqa: E402

D.OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/r2_indoormap/seeds')


def main():
    argv = sys.argv[1:]
    src = None
    if '--views-from' in argv:
        i = argv.index('--views-from')
        src = argv[i + 1]
        del argv[i:i + 2]
    if src:
        orig = D.FS.map_views

        def map_views(wd: Path):
            site = next(s for s in D.DEV if Path(wd).name.startswith(s + '-'))
            other = D.R.ROOT / src / 'w' / 'maps' / f'{site}-{src}-v5sub'
            print(f'statistic views of {site} from {other}', flush=True)
            return orig(other)
        D.FS.map_views = map_views
    sys.argv = [sys.argv[0]] + argv
    D.main()


if __name__ == '__main__':
    main()
