"""VPAIR map: UTM conversion, the tile-pixel mapping of the build, and (if built) reading the map like any other."""
import numpy as np
import pytest

from ellipse_recog.aerial import geo, utm
from ellipse_recog.aerial import vpair_map as VM

# reference values: pyproj 3.7.2, EPSG:4258 -> EPSG:25832 (computed once in a throwaway environment)
REF = [((50.65, 7.10), (365682.0346155375, 5612627.194759123)),
       ((50.52521, 6.74166), (339929.3094458212, 5599464.252225539)),
       ((50.75445, 7.23249), (375324.9735739757, 5624008.875396327)),
       ((48.0, 6.0), (276224.08460118825, 5320655.789069565))]


def test_utm_against_pyproj():
    lat = np.array([r[0][0] for r in REF])
    lon = np.array([r[0][1] for r in REF])
    e, n = utm.latlon_to_utm(lat, lon)
    ref = np.array([r[1] for r in REF])
    assert np.abs(e - ref[:, 0]).max() < 1e-3 and np.abs(n - ref[:, 1]).max() < 1e-3
    la, lo = utm.utm_to_latlon(ref[:, 0], ref[:, 1])
    assert np.abs(la - lat).max() < 1e-9 and np.abs(lo - lon).max() < 1e-9


def test_utm_round_trip():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(47, 55, 500), rng.uniform(5.5, 15.5, 500)
    la, lo = utm.utm_to_latlon(*utm.latlon_to_utm(lat, lon))
    assert np.abs(la - lat).max() < 1e-10 and np.abs(lo - lon).max() < 1e-10


def test_tile_pixel_mapping_bilinear_is_exact():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'aerial' / 'vpair_map_build.py'
    spec = importlib.util.spec_from_file_location('vpair_map_build', p)
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    x0, y0, x1, y1 = VM.tile_range()
    tx, ty = np.array([x0, (x0 + x1) // 2, x1]), np.array([y0, (y0 + y1) // 2, y1])
    E, N = B.tile_pixel_utm(tx, ty)
    f = np.arange(256) + 0.5
    for k in range(3):
        X, Y = np.meshgrid(tx[k] * 256 + f, ty[k] * 256 + f)
        lat, lon = geo.pixel_to_latlon(X, Y, VM.Z)
        e, n = utm.latlon_to_utm(lat, lon)
        assert np.abs(E[k] - e).max() < 1e-3 and np.abs(N[k] - n).max() < 1e-3


def test_box_and_tile_range():
    x0, y0, x1, y1 = VM.tile_range()
    assert (x1 - x0 + 1) * (y1 - y0 + 1) == 441216
    # the flight box (lat / lon of docs/aerial_datasets.md) lies inside BOX with 1 km to spare
    la0, lo0, la1, lo1 = VM.FLIGHT_BOX_LATLON
    c = geo.geodetic_to_enu(np.array([la0, la0, la1, la1]), np.array([lo0, lo1, lo0, lo1]), np.zeros(4), VM.ORIGIN)
    e0, n0, e1, n1 = VM.BOX
    assert c[:, 0].min() - e0 >= 999 and e1 - c[:, 0].max() >= 999
    assert c[:, 1].min() - n0 >= 999 and n1 - c[:, 1].max() >= 999


@pytest.mark.skipif(not (VM.TILE_ROOT / VM.SOURCE / str(VM.Z)).exists(), reason='VPAIR map not built here')
def test_map_reads_like_any_tile_map():
    img, valid = VM.raster(-200.0, -150.0, 200.0, 150.0, 0.5)
    assert img.shape == (600, 800, 3) and valid.all() and img.mean() > 10


def test_projection_offset():
    # at the origin the local vertical is the frame's: no offset; 25 km west, ground 150 m up in the frame: about
    # 150 m * 25 km / 6371 km = 0.6 m towards the origin (east)
    assert np.hypot(*VM.projection_offset((0.0, 0.0, 450.0), 300.0)) < 1e-3
    de, dn = VM.projection_offset((-25000.0, 0.0, 450.0), 300.0)
    assert 0.5 < de < 0.7 and abs(dn) < 0.05
