"""Map definitions of the drone-image-to-satellite-map method: one record per map area, passed through the map tools
(``scripts/aerial/bigmap_frontend.py``, ``satmap.big_points``, the loaders of ``pieces``, ``check2.build_count_set``,
``scripts/aerial/ds_mapdesc.py``). AMtown is the default and keeps every path and number of the stored AMtown products.

A map area has:
- a tile set: ``<tile_root>/<source>/<zoom>/<x>/<y>.<ext>`` (XYZ Web-Mercator tiles of 256 px, read by
  ``satellite.TileCache``) and optionally a list of tiles that do not exist (``missing``: one "x y" per line, for
  example open sea); a missing tile gives no pixel and so no corner;
- a local east-north-up (ENU) frame: ``origin`` = (latitude, longitude, ellipsoid height); map points and the truth of
  the flights of the area share this frame;
- a box: either fixed (``box`` = e0, n0, e1, n1 in metres) or a square of half width ``half`` around ``centre``
  (the tools take ``half`` in metres; ``half = None`` means the fixed box);
- the chunk grid of the front-end: cores of 120 m from ``chunk_origin`` (windows of 160 m);
- the calibration shift (``shift_file``, JSON with ``shift_en`` = map minus truth, metres): subtracted from every map
  point (a calibration of the evaluation, never seen by a method); ``None``: no shift;
- the folders of the products. AMtown keeps its old folders; every other map has one folder
  ``<WORK>/demos/aerial/maps/<name>/`` with ``bigmap/`` (corner chunks), ``pieces/`` (box landmarks, pieces with
  triples), ``g2/`` (count set of the whole box) and ``desc/map/`` (32-byte codes per corner).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np

from . import geo

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
DATASETS = Path('/home/leonard/git/ellipse-recog/data/datasets')
CORE, OVER = 120.0, 20.0                              # chunk core and window margin of the front-end (metres)


@dataclasses.dataclass(frozen=True)
class MapDef:
    name: str
    tile_root: Path
    source: str
    zoom: int
    origin: tuple
    centre: tuple
    chunk_origin: tuple
    shift_file: str | None
    bigmap: str
    pieces: str
    g2: str
    desc: str
    box: tuple | None = None
    missing: str | None = None
    ext: str = 'jpg'
    licence: str = ''

    @property
    def is_amtown(self) -> bool:
        """AMtown (also with other product folders, as in the identity check): the old names and file fields."""
        return self.name == 'amtown'

    # ---- box -----------------------------------------------------------------------------------------------------
    def box_for(self, half_m: float | None = None):
        """(e0, n0, e1, n1) of the map: the square of half width ``half_m`` around the centre, or the fixed box."""
        if half_m:
            c = self.centre
            h = float(half_m)
            return (c[0] - h, c[1] - h, c[0] + h, c[1] + h)
        if self.box is None:
            raise ValueError(f'map {self.name}: no fixed box, give the half width')
        return tuple(float(v) for v in self.box)

    def tag(self, half_m: float | None = None) -> str:
        """Part of the file names: 'h<half>' (square around the centre) or 'box' (the fixed box)."""
        return f'h{int(half_m)}' if half_m else 'box'

    def in_box(self, x: np.ndarray, half_m: float | None = None) -> np.ndarray:
        """Points (N, 2) inside the closed map box (AMtown: the test of ``satmap.big_points``)."""
        if half_m:
            c = self.centre
            return (np.abs(x[:, 0] - c[0]) <= half_m) & (np.abs(x[:, 1] - c[1]) <= half_m)
        e0, n0, e1, n1 = self.box_for(None)
        return (x[:, 0] >= e0) & (x[:, 0] <= e1) & (x[:, 1] >= n0) & (x[:, 1] <= n1)

    # ---- calibration shift ---------------------------------------------------------------------------------------
    def shift(self) -> np.ndarray:
        if self.shift_file and os.path.exists(self.shift_file):
            return np.asarray(json.load(open(self.shift_file))['shift_en'], np.float64)
        return np.zeros(2)

    # ---- tiles ---------------------------------------------------------------------------------------------------
    def cache(self, size: int = 512):
        from . import satellite as S
        return S.TileCache(self.source, self.zoom, Path(self.tile_root), ext=self.ext, size=size)

    def tile_path(self, x: int, y: int) -> Path:
        return Path(self.tile_root) / self.source / str(self.zoom) / str(x) / f'{y}.{self.ext}'

    def missing_tiles(self) -> set:
        """Tiles known not to exist (the fetch found none: open sea, or a failed request; see the fetch log)."""
        if not self.missing or not os.path.exists(self.missing):
            return set()
        out = set()
        for line in open(self.missing):
            p = line.split()
            if len(p) == 2:
                out.add((int(p[0]), int(p[1])))
        return out

    def raster(self, cache, e0, n0, e1, n1, gsd):
        from . import satellite as S
        return S.raster(cache, e0, n0, e1, n1, gsd, origin=self.origin)

    # ---- chunk grid of the front-end (cores of CORE metres, windows CORE + 2 OVER) --------------------------------
    def chunk_box(self, i: int, j: int):
        ce0, cn0 = self.chunk_origin[0] + i * CORE, self.chunk_origin[1] + j * CORE
        return ce0, cn0, ce0 + CORE, cn0 + CORE

    def chunk_list(self, half_m: float | None = None):
        """All chunk indices whose core meets the map box, nearest the centre first (the order of the landmarks).
        Square boxes (``half_m``): the closed box (the AMtown rule); the fixed box: the half-open box, so that no row
        of chunks lies only on its upper border (the tiles end 100 m past the box)."""
        E0, N0 = self.chunk_origin
        C = self.centre
        e0, n0, e1, n1 = self.box_for(half_m)
        i0 = int(math.floor((e0 - E0) / CORE))
        j0 = int(math.floor((n0 - N0) / CORE))
        if half_m:
            i1 = int(math.floor((e1 - E0) / CORE))
            j1 = int(math.floor((n1 - N0) / CORE))
        else:
            i1 = int(math.ceil((e1 - E0) / CORE - 1e-9)) - 1
            j1 = int(math.ceil((n1 - N0) / CORE - 1e-9)) - 1
        out = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

        def ring(ij):
            return max(abs(E0 + (ij[0] + 0.5) * CORE - C[0]), abs(N0 + (ij[1] + 0.5) * CORE - C[1]))
        return sorted(out, key=ring)

    def chunk_range(self, lo, hi):
        """Chunk indices (i, j) around the ENU box [lo, hi] (map frame, shifted back to the tile frame by the caller),
        one chunk wider on every side (the loop of ``pieces.piece_dirs``)."""
        E0, N0 = self.chunk_origin
        return [(i, j) for i in range(int(np.floor((lo[0] - E0) / CORE)) - 1, int(np.floor((hi[0] - E0) / CORE)) + 2)
                for j in range(int(np.floor((lo[1] - N0) / CORE)) - 1, int(np.floor((hi[1] - N0) / CORE)) + 2)]

    def with_dirs(self, root: str) -> 'MapDef':
        """The same map with every product folder under ``root`` (identity checks, tests)."""
        return dataclasses.replace(self, bigmap=f'{root}/bigmap', pieces=f'{root}/pieces', g2=f'{root}/g2',
                                   desc=f'{root}/desc')


def _local(name):
    d = f'{OUT}/maps/{name}'
    return dict(bigmap=f'{d}/bigmap', pieces=f'{d}/pieces', g2=f'{d}/g2', desc=f'{d}/desc')


# AMtown (MARS-LVIG, Armenia): Google tiles of the user's student and the lead's download (private use, this machine
# only). Box: a square of half width ``half`` around the centre of the flight-area box (2,460 km2: half 24,800 m).
AMTOWN = MapDef(
    name='amtown', tile_root=DATASETS / 'mars_lvig/AMtown01/maps', source='google_sat', zoom=19, origin=geo.ORIGIN,
    centre=(285.4, 234.6), chunk_origin=(-358.3789313493773, -260.4912037668371),
    shift_file=f'{OUT}/sat/sat_shift.json', bigmap=f'{OUT}/cache/bigmap', pieces=f'{OUT}/pieces',
    g2=f'{OUT}/cache/g2', desc=f'{OUT}/desc', licence='Google imagery (student tiles and lead download), private use')

# VPAIR (Bonn and the Eifel): open state orthophotos (NRW DOP10 2025, RP DOP20 2023) as zoom-19 tiles
# (docs/aerial_datasets.md section 10, ``aerial/vpair_map.py``). Fixed box = flight box + 1 km; chunk grid from its
# lower corner; shift measured on the even segments (ORACLE, evaluation only).
_VB = (-26500.0, -14900.0, 10400.0, 12700.0)          # = vpair_map.BOX
VPAIR = MapDef(
    name='vpair', tile_root=DATASETS / 'vpair/maps', source='dop_nrw_rlp', zoom=19, origin=(50.65, 7.10, 0.0),
    centre=(0.5 * (_VB[0] + _VB[2]), 0.5 * (_VB[1] + _VB[3])), chunk_origin=(_VB[0], _VB[1]), box=_VB,
    shift_file=f'{WORK}/demos/aerial_datasets/oracle/vpair_map_shift.json',
    licence='Geobasis NRW 2025 dl-de/zero-2-0; (c) GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0 [Daten bearbeitet]',
    **_local('vpair'))

# Hong Kong (MARS-LVIG HKairport and HKisland): Google tiles of the lead's download (one tile set for both areas,
# fetched outwards from the two centres; tiles over open sea do not exist). One map per area in its own frame (the
# origin of ``uavscenes.ORIGINS``); centre = the fetch centre in that frame; square boxes of half width ``half``;
# chunk grid from centre - 12.5 km (the 25 km square), so a smaller square uses a subset of the same chunks. No
# calibration shift was measured (no truth check against these tiles yet).
_HK_ROOT = DATASETS / 'mars_lvig/HK/maps'
_HK_MISS = f'{_HK_ROOT}/google_sat/missing_19.txt'


def _hk(name, origin, centre, box):
    return MapDef(name=name, tile_root=_HK_ROOT, source='google_sat', zoom=19, origin=origin, centre=centre,
                  chunk_origin=(centre[0] - 12500.0, centre[1] - 12500.0), box=box, shift_file=None,
                  missing=_HK_MISS, licence='Google imagery (lead download), private use', **_local(name))


# Fixed box (``half = None``, tag 'box'): the whole downloaded tile box (22.09039-22.53066 N, 113.91845-114.38377 E,
# download complete 2026-11-27) in the frame of the area, 150 m inside its edges and rounded inwards to 100 m:
# 2,299 and 2,294 km2. It holds both flight areas, so each area has a map of the size of the AMtown map (user,
# 2026-11-26: "so we have the same reference"). The chunk grid is the one of the squares, so their chunks are reused.
HKAIRPORT = _hk('hkairport', (22.4164, 114.0428, 0.0), (21.6, -55.4),      # fetch centre 22.41590 N, 114.04301 E
                (-12600.0, -35900.0, 34900.0, 12500.0))
HKISLAND = _hk('hkisland', (22.2057, 114.2597, 0.0), (-10.3, 28.8),        # fetch centre 22.20596 N, 114.25960 E
               (-34900.0, -12500.0, 12600.0, 35800.0))

MAPS = {m.name: m for m in (AMTOWN, VPAIR, HKAIRPORT, HKISLAND)}
DEFAULT = AMTOWN


def get(area=None) -> MapDef:
    """The map definition of ``area`` (a name, a MapDef, or None = AMtown)."""
    if area is None:
        return DEFAULT
    if isinstance(area, MapDef):
        return area
    return MAPS[str(area).lower()]


