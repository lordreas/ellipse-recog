"""Map definitions (aerial/mapdef.py): AMtown keeps the chunk grid, box and names of the stored products; the
other maps have their own frame, box and folders."""
import math

import numpy as np

from ellipse_recog.aerial import geo
from ellipse_recog.aerial import mapdef as MD

E0, N0 = -358.3789313493773, -260.4912037668371
CENTRE = (285.4, 234.6)
CORE = 120.0


def _old_chunk_list(half_km):
    """bigmap_frontend.chunk_list before the map definitions (commit 9faa294)."""
    h = half_km * 1000.0
    i0 = int(math.floor((CENTRE[0] - h - E0) / CORE))
    i1 = int(math.floor((CENTRE[0] + h - E0) / CORE))
    j0 = int(math.floor((CENTRE[1] - h - N0) / CORE))
    j1 = int(math.floor((CENTRE[1] + h - N0) / CORE))
    out = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def ring(ij):
        return max(abs(E0 + (ij[0] + 0.5) * CORE - CENTRE[0]), abs(N0 + (ij[1] + 0.5) * CORE - CENTRE[1]))
    return sorted(out, key=ring)


def test_amtown_chunk_grid_unchanged():
    am = MD.get(None)
    assert am is MD.AMTOWN and am.origin == geo.ORIGIN
    for hk in (0.5, 2.5, 5.0, 12.5):
        assert am.chunk_list(hk * 1000.0) == _old_chunk_list(hk)
    assert am.chunk_box(3, -7) == (E0 + 3 * CORE, N0 - 7 * CORE, E0 + 4 * CORE, N0 - 6 * CORE)
    x = np.array([[CENTRE[0] + 5000.0, CENTRE[1]], [CENTRE[0] + 5000.001, CENTRE[1]]])
    assert am.in_box(x, 5000.0).tolist() == [True, False]
    assert am.tag(24800.0) == 'h24800'


def test_vpair_box_and_grid():
    v = MD.get('vpair')
    assert v.box_for(None) == (-26500.0, -14900.0, 10400.0, 12700.0)
    assert v.tag(None) == 'box'
    cl = v.chunk_list(None)
    ii = np.array(cl)
    assert ii[:, 0].min() == 0 and ii[:, 0].max() == 307 and ii[:, 1].min() == 0 and ii[:, 1].max() == 229
    assert len(cl) == 308 * 230
    e0, n0, e1, n1 = v.box_for(None)
    assert math.ceil((e1 - e0) / 5000.0) * math.ceil((n1 - n0) / 5000.0) == 48
    assert '/maps/vpair/' in v.pieces and v.bigmap != MD.AMTOWN.bigmap


def test_hk_centres_are_the_fetch_centres():
    for name, (lat, lon) in (('hkairport', (22.41590, 114.04301)), ('hkisland', (22.20596, 114.25960))):
        m = MD.get(name)
        e = geo.geodetic_to_enu(lat, lon, 0.0, m.origin)
        assert abs(e[0] - m.centre[0]) < 0.1 and abs(e[1] - m.centre[1]) < 0.1
        assert m.box_for(8750.0) == (m.centre[0] - 8750.0, m.centre[1] - 8750.0, m.centre[0] + 8750.0,
                                     m.centre[1] + 8750.0)
        # the chunks of the 17.5 km square are a subset of those of the 25 km square
        assert set(m.chunk_list(8750.0)) <= set(m.chunk_list(12500.0))


def test_missing_tiles(tmp_path):
    p = tmp_path / 'missing_19.txt'
    p.write_text('1 2\n3 4\n1 2\n')
    m = MD.get('hkisland').__class__(**{**MD.get('hkisland').__dict__, 'missing': str(p)})
    assert m.missing_tiles() == {(1, 2), (3, 4)}
    assert m.shift().tolist() == [0.0, 0.0]
