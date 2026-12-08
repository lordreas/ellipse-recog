"""Link folders (SEL/maps/link) of the size-bench maps that live in the map-size study's folders, with the existing
sub-cell layout files linked where they exist (docs/selector.md). Run before the bench with SL_LINK_ROOT=SEL/maps/link."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seldata as SD  # noqa: E402
import bench as B  # noqa: E402

for qs, steps in (('k13', ('own', '100', 'x100')), ('n0526', ('own', '100', 'm300', 'x100'))):
    m = B.method(qs)
    ecfg, sel = m.m.ecfg, m.m._map_select()
    for st in steps:
        wd = B.step_dir(qs, st)
        if B.MS in wd.parents:
            lw = SD.link_dir(wd, ecfg, sel)
            print(qs, st, lw, sorted(p.name for p in (lw.parent.parent / 'demos' / 'boreas' / 'engine').glob(
                f'{wd.parent.name}-*')))
        else:
            print(qs, st, wd, '(bench folder, read only)')
