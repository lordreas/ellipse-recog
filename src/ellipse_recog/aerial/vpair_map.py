"""The VPAIR reference map: the open official orthophotos of North Rhine-Westphalia (Geobasis NRW, DOP10, 2025) and
Rhineland-Palatinate (LVermGeo RP, DOP20, 2023; south-east corner only), resampled to XYZ Web-Mercator tiles of 256 px
at zoom 19. Map minus truth on the even segments: (-0.35, -0.26) m median (``data/work/demos/aerial_datasets/oracle/
vpair_map_shift.json``).

Same layout as every other map of the aerial demo (``<TILE_ROOT>/<SOURCE>/19/<x>/<y>.jpg``), so that
:class:`ellipse_recog.aerial.satellite.TileCache` and :func:`ellipse_recog.aerial.satellite.raster` read it unchanged;
only the local frame differs: ``ORIGIN`` is the frame of the VPAIR frame table (``data/datasets/vpair/frames_vpair.npz``),
so map and truth share one east-north frame. ``BOX`` = flight box plus 1 km (east, north in metres).

Built by ``scripts/aerial/vpair_map_fetch.py`` (download) and ``scripts/aerial/vpair_map_build.py`` (resampling);
docs/aerial_datasets.md, section "VPAIR map".

Licences: NRW "Datenlizenz Deutschland - Zero - Version 2.0" (no condition); RP "Datenlizenz Deutschland -
Namensnennung - Version 2.0": attribution ``ATTRIBUTION`` must go with every use of the map or a figure of it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import geo
from . import satellite as S

ORIGIN = (50.65, 7.10, 0.0)                     # = scripts/aerial/prep_vpair.ORIGIN
FLIGHT_BOX_LATLON = (50.52521, 6.74166, 50.75445, 7.23249)
BOX = (-26500.0, -14900.0, 10400.0, 12700.0)    # e0, n0, e1, n1: ENU bounds of the flight box + 1 km, to 100 m
TILE_MARGIN = 100.0                             # tiles cover BOX + this margin (chunk windows reach past the box)
Z = 19
TILE_ROOT = Path('/home/leonard/git/ellipse-recog/data/datasets/vpair/maps')
SOURCE = 'dop_nrw_rlp'
RAW = Path('/media/leonard/T9/ellipse-recog/datasets/vpair/dop')
ATTRIBUTION = ('Orthophotos: Geobasis NRW 2025, Datenlizenz Deutschland - Zero - Version 2.0; '
               '(c) GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet] '
               '(resampled to Web Mercator)')


def cache(size: int = 512) -> S.TileCache:
    return S.TileCache(SOURCE, Z, TILE_ROOT, size=size)


def raster(e0: float, n0: float, e1: float, n1: float, gsd: float, tile_cache: S.TileCache | None = None):
    """North-up raster of the map in the VPAIR frame (see :func:`ellipse_recog.aerial.satellite.raster`)."""
    return S.raster(tile_cache or cache(), e0, n0, e1, n1, gsd, origin=ORIGIN)


def projection_offset(enu_cam, agl: float):
    """Map position minus truth position (east, north, m) of the ground point under the camera that comes from the
    frame alone: the map places latitude / longitude through the tangent plane at U = 0, the levelled query puts the
    ground straight below the camera in the local frame at its own height U = U_cam - agl; the local vertical there is
    turned by distance / earth radius against the frame's. About 0.2-2 m over the box (truth side only)."""
    e, n, u = (float(v) for v in enu_cam)
    lat, lon, _ = geo.enu_to_geodetic(e, n, u - float(agl), ORIGIN)
    a = geo.geodetic_to_enu(lat, lon, 0.0, ORIGIN)
    b = geo.geodetic_to_enu(lat, lon, 100.0, ORIGIN)
    p = a + (-a[2] / (b[2] - a[2])) * (b - a)                 # same latitude, longitude at U = 0
    return float(p[0] - e), float(p[1] - n)


def tile_range(box=BOX, margin: float = TILE_MARGIN, z: int = Z):
    """(x0, y0, x1, y1), inclusive, of the zoom-z tiles that cover ``box`` widened by ``margin`` (ENU of ORIGIN)."""
    e0, n0, e1, n1 = box
    t = np.linspace(0.0, 1.0, 101)
    e = np.r_[e0 - margin + t * (e1 - e0 + 2 * margin), np.full(101, e1 + margin),
              e0 - margin + t * (e1 - e0 + 2 * margin), np.full(101, e0 - margin)]
    n = np.r_[np.full(101, n0 - margin), n0 - margin + t * (n1 - n0 + 2 * margin),
              np.full(101, n1 + margin), n0 - margin + t * (n1 - n0 + 2 * margin)]
    lat, lon, _ = geo.enu_to_geodetic(e, n, np.zeros_like(e), ORIGIN)
    px, py = geo.latlon_to_pixel(lat, lon, z)
    return int(px.min() // 256), int(py.min() // 256), int(px.max() // 256), int(py.max() // 256)
