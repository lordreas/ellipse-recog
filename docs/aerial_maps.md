# Map building for any map area: the map definition, the VPAIR map and the Hong Kong maps (agent "maps", 2026-11-26)

Brief: the map-building tools of the drone-image-to-satellite-map method had the AMtown map built in. Make them work
for any map area, prove that AMtown is reproduced exactly, and build the maps of the new areas (VPAIR, HKairport,
HKisland), so that the frozen method can run on the new flights. No method and no baseline was run on any query; no
query image, pose or frame table of any flight was opened (a map is not query data); no tile was downloaded;
`src/ellipse_recog/core/` is unchanged; in `aerial/pieces.py` only the loaders changed (not `run_piece` and below).

Abbreviations: ENU = local east-north-up frame; km2 = square kilometre; NRW = North Rhine-Westphalia; RP =
Rhineland-Palatinate; HK = Hong Kong; PCA = principal component analysis; SP = SuperPoint; NMS = non-maximum
suppression; ORACLE = a number that uses the ground truth (evaluation and diagnosis only).

## 0. Summary

- **Map definition** (`src/ellipse_recog/aerial/mapdef.py`): tiles, local frame, box, chunk grid, calibration shift
  and product folders per map area; AMtown is the default. The front-end, the landmark and piece loaders, the count
  set, the code store and `pc_run.py --build-only` take `--area`; `scripts/aerial/maps_build.sh <area> [half]` builds
  every product of a new area in one command.
- **AMtown identity** (final code): 40 corner chunks of 3 detectors, the box landmarks of 100 km2 and 2,460 km2
  (11,838,151 points), 3 pieces (100 km2 and both 2,460 km2 sets with overlap), the piece count set, the whole count-set
  file and the codes of 2 blocks are all equal value for value to the stored files; the piece folder names are
  unchanged (section 3).
- **VPAIR map built** (1,018 km2, 48 pieces): 4.73 M corners (4,645 per km2) and 87.4 M triples at 5,000 per km2,
  11.5 M corners and 145.9 M triples at 12,000 per km2, the count set and the 32-byte codes (same network, 0.5 m, AMtown
  PCA); 11.8 GB; about 1 h 40 min on the processor. The density cap is reached in every window.
- **Hong Kong maps built for the 22 km squares** (484 km2 each, 25 pieces), the largest squares the download allowed
  at 09:55 (radius 15.8-16.0 km; the 625 km2 squares need 17.7 km). HKairport: tiles everywhere, cap reached
  everywhere. HKisland: tiles on 62 % of the box (the rest is sea without tiles, so no corners). 16 tiles failed in the
  download (8 holes per map). Commands for the 625 km2 maps: section 6.
- Not done: the query side of the run scripts for new flights (section 7); no run on any query.

## 1. The map definition (`src/ellipse_recog/aerial/mapdef.py`)

One record (`MapDef`) per map area. `mapdef.get(area)` returns it by name; `None` gives AMtown, so every old call
keeps its meaning.

| Field | Meaning |
|---|---|
| `name` | map name; also the folder of its products (`data/work/demos/aerial/maps/<name>/`), except AMtown |
| `tile_root`, `source`, `zoom`, `ext` | tiles `<tile_root>/<source>/<zoom>/<x>/<y>.<ext>` (XYZ Web-Mercator, 256 px; read by `satellite.TileCache`) |
| `missing` | optional list of tiles that do not exist ("x y" per line; the HK download writes it): a chunk does not wait for them; a missing tile gives no pixel and so no corner |
| `origin` | latitude, longitude, ellipsoid height of the local ENU frame; map points and flight truth share it |
| `centre` | ENU centre of square boxes; boxes are `centre +- half` (the tools take `half` in metres) |
| `box` | optional fixed box (e0, n0, e1, n1) in metres; `half = None` selects it |
| `chunk_origin` | origin of the front-end chunk grid (cores of 120 m, windows of 160 m) |
| `shift_file` | calibration shift (JSON `shift_en`, map minus truth); subtracted from every map point (evaluation calibration, never seen by a method); `None` = no shift |
| `bigmap`, `pieces`, `g2`, `desc` | product folders: corner chunks, box landmarks and pieces, count set, codes |

The map grid methods (`chunk_box`, `chunk_list`, `chunk_range`, `in_box`, `box_for`, `tag`) moved from
`scripts/aerial/bigmap_frontend.py` into the record; the script keeps its AMtown constants (`E0`, `N0`, `CENTRE`,
`chunk_list(half_km)`) for the scripts that import them.

| Map | Tiles | Origin (lat, lon, h) | Box (ENU, m) | Chunk grid origin | Shift (m) | Products |
|---|---|---|---|---|---|---|
| `amtown` (default) | `mars_lvig/AMtown01/maps/google_sat/19` | 39.92, 44.825, 1000 (`geo.ORIGIN`) | square `centre +- half`, centre (285.4, 234.6); 2,460 km2 = half 24,800 | (-358.38, -260.49) (flight-area grid) | (-1.34, -0.62) `sat/sat_shift.json` | old folders: `cache/bigmap`, `pieces`, `cache/g2`, `desc` |
| `vpair` | `vpair/maps/dop_nrw_rlp/19` | 50.65, 7.10, 0 (`vpair_map.ORIGIN`) | fixed E -26,500..10,400, N -14,900..12,700 (1,018 km2) | lower corner of the box | (-0.35, -0.26) `aerial_datasets/oracle/vpair_map_shift.json` | `maps/vpair/` |
| `hkairport` | `mars_lvig/HK/maps/google_sat/19` (+ `missing_19.txt`) | 22.4164, 114.0428, 0 (`uavscenes.ORIGINS`) | square `centre +- half`, centre (21.6, -55.4) = fetch centre 22.41590 N, 114.04301 E | centre - 12.5 km (the 25 km square; smaller squares use a subset of its chunks) | none measured | `maps/hkairport/` |
| `hkisland` | same tile set | 22.2057, 114.2597, 0 | square, centre (-10.3, 28.8) = fetch centre 22.20596 N, 114.25960 E | centre - 12.5 km | none measured | `maps/hkisland/` |

Rules kept from AMtown for every map: the closed box `|x - centre| <= half` for squares; for a fixed box the chunks
of the half-open box (no row of chunks that lies only on the upper border: the VPAIR tiles end 100 m past the box).
File names carry `h<half>` (square) or `box` (fixed box). The chunk files hold ENU points of the tile frame; the shift
is subtracted when they are read (`satmap.big_points`, `pieces.piece_count_set`, `pieces.piece_dirs`,
`check2.build_count_set`), and the code store reads the tiles at landmark + shift (`ds_lib.Rasterizer`), as for
AMtown.

**Tools that take the map** (`--area <name>`, default `amtown`; `--half` optional where a fixed box exists):
`scripts/aerial/bigmap_frontend.py` (also `--redo-filled`: chunks whose window lacked a tile that is on disk now are
done again), `satmap.big_points` / `big_map` / `map_dirs`, `maps.build_map`, `pieces.box_landmarks` / `box_dirs` /
`piece_dirs` / `piece_count_set` / `box_of` / `map_dir`, `check2.build_count_set` (`scripts/aerial/g2_mapcache.py`),
`scripts/aerial/pc_run.py --build-only`, `scripts/aerial/ds_mapdesc.py map`, `scripts/aerial/ds_box12k.py`,
`ds_lib.Rasterizer`. New: `scripts/aerial/maps_build.sh` (all products of one area), `maps_identity.py` (section 3),
`maps_stats.py` (section 5), `tests/test_aerial_mapdef.py`.

**Changes of behaviour, none for AMtown:** the front-end computes the points of corner detectors that differ only in
the edge direction once per chunk (harris05_d5k and harris05_d5k_ow4) and adds the directions as `corners` does
(same arrays, section 3); it writes per chunk a stats line (`<bigmap>/stats/<k>of<n>.jsonl`: valid share of the
window, tiles absent, per detector the points of the core and of the window and the density cap of the window). The
anti-alias blur of `ds_lib.Rasterizer` uses the tile resolution at the latitude of the map origin (as
`satellite.raster` since the VPAIR work): the same blur in metres on every map.

## 2. How to build a map for a new area

1. Tiles: zoom-19 XYZ tiles of the area on this machine (`<tile_root>/<source>/19/<x>/<y>.jpg`), covering the box
   plus 100 m. Tiles that do not exist (sea) go into a list (`missing`), else the front-end waits for them.
2. Add one `MapDef` to `src/ellipse_recog/aerial/mapdef.py` (name, tiles, origin of the frame of the flight truth,
   centre or fixed box, chunk origin, shift file or `None`) and to `MAPS`.
3. One command, from the repository root (every step is resumable and skips what is done):

```
bash scripts/aerial/maps_build.sh <area> [half_m | -]      # "-": the fixed box of the area
```

| Step | What | Tool | Output (under `data/work/demos/aerial/maps/<area>/`) |
|---|---|---|---|
| `frontend` | Harris corners 0.5 m, 5,000 per km2 (`harris05_d5k`), the same with the o4 edge direction (`harris05_d5k_ow4`), 12,000 per km2 with direction (`harris05_d12k_ow4`), per 160 m window, kept in the 120 m core; `$J` processes (default 6) | `bigmap_frontend.py --area` | `bigmap/<detector>/<i>_<j>.npz`, `bigmap/stats/*.jsonl`, `bigmap/progress_*.json` |
| `left` | stops if a chunk of the box is not done (tiles not there yet) | `bigmap_frontend.py --left` | |
| `pieces` | box landmarks; pieces of 5 km from the lower corner of the box with 200 m overlap and 400 m margin, their triples (`configs/aerial/standard/single.toml`; same map key as the frozen configs), for 5,000 and for 12,000 per km2 | `pc_run.py --area --build-only` | `pieces/landmarks_<map>_<tag>.npy`, `pieces/<map>_<tag>_s5000_m400_<key>_o200/<piece>.npz` |
| `countset` | the dense count set of the whole box (position, direction, strength) | `g2_mapcache.py --area` | `g2/countset_harris05_d12k_ow4_<tag>.npz` |
| `codes` | 32-byte code per corner of both sets: SP dense descriptor at 0.5 m per pixel in blocks of 512 m plus 32 m, sampled at the corner, the AMtown PCA (`desc/pca_sp50_m32.npz`, not fitted again), int8; processor (`DS_DEVICE=cpu`, 3 threads per worker, as the AMtown store); then the dense codes in the order of the dense box landmarks | `ds_mapdesc.py map --area`, `ds_box12k.py --area` | `desc/map/sp50_m32_{h5k,h12k,h12kbox}_<tag>.npy`, `desc/map/sp50_m32_done_<tag>.npy` |
| `stats` | corners per km2, cap reached, land share, density maps | `maps_stats.py --area` | `stats_<tag>.json`, `../fig/density_<area>_<tag>_{5k,12k}.png` |

`<tag>` = `h<half>` or `box`; the piece folder key hashes the map name, its box, the map variant, piece size, margin
and the map key of the config. The test thresholds of the code test (`desc/thr_sp50_m32.json`) and the network stay
those of AMtown; nothing is fitted on a new map. Logs: `maps/<area>/logs/`.

## 3. Identity check with the default map (AMtown)

`scripts/aerial/maps_identity.py --out <scratch> --chunks 40 --full --codes` makes the AMtown products again with
the new code into a scratch folder (the stored files are only read) and compares them value for value (keys, data
type, shape, every value; NaN equals NaN). The `.npz` files are not compared byte for byte: `np.savez` writes the
time into the zip entries. Run with `DS_DEVICE=cpu OMP_NUM_THREADS=3` (as the stored code store). Result
(`data/work/demos/aerial/maps/identity_amtown.json`, run on the final code, 2026-11-27, 123 s):

| Product | Compared | Result |
|---|---|---|
| corner chunks, `harris05_d5k` | 40 chunks of the 2,460 km2 box (the centre chunk and 39 at random) | 40 of 40 equal |
| corner chunks, `harris05_d12k_ow4` | the same 40 chunks | 40 of 40 equal |
| corner chunks, `harris05_d5k_ow4` | the same 40 chunks | every stored array equal in 40 of 40; the new files also hold `pol`, `bis`, `qpol`, fields that `orientations` returns since commit fcff4b7 (2026-11-23 21:00), after the stored files were written (20:07). The old front-end (commit 9faa294) run on the same 40 chunks gives the new files exactly (120 of 120 files, all fields) |
| names of the stored piece folders (`pieces.map_dir`) | `..._h24800_s5000_m400_af3cef3977e6_o200` (5k), `..._2379da567524_o200` (12k), `..._h5000_s5000_m400_ee2f36efb729` | all three equal |
| box landmarks, 100 km2 (h5000) | from the stored chunks, `pieces.box_landmarks` | 487,614 points, equal (same order) |
| piece 0 of the 100 km2 pieces | built from these landmarks | equal (the stored file of 2026-11-23 20:14 lacks the field `overlap`, added at 20:44 in commit 0726e54) |
| piece 44 of the 2,460 km2 pieces with 200 m overlap, 5,000 per km2 | from the stored landmarks | equal: 163,967 landmarks, 2,313,152 triples |
| piece 44, 12,000 per km2 | from the stored landmarks | equal: 395,187 landmarks, 4,055,068 triples |
| count set of piece 44 (`pieces.piece_count_set`) | against the stored count-set file, the same window | 395,187 points and directions equal |
| box landmarks, 2,460 km2 (h24800) | from the 171,810 stored chunks | 11,838,151 points, equal (same order) |
| count-set file, 2,460 km2 | `check2.build_count_set` | 28,594,731 corners; every field equal (x, d, s, cell, origin, missing, det, half) |
| 32-byte codes | 2 blocks of 512 m (the flight area and one 14 km away), processor, 3 threads | 2,654 (5k) and 6,395 (12k) rows, 0 differ |

The AMtown identity holds because every AMtown path keeps its old operations: the same chunk order (`chunk_list`
with the same floating-point steps; unit test against the old function), the closed box test, the shift file, the
`h<half>` names, the old folders, the 97 x 97 block grid of the code store.

## 4. Products per map

All products are under `data/work/demos/aerial/maps/<area>/` (AMtown: the old folders); counts and sizes from
`maps_stats.py --area <area> --products` (`products_<tag>.json`). GB = 10^9 bytes. AMtown (stored) for comparison.

| Product | AMtown 2,460 km2 (stored) | VPAIR 1,018 km2 (`box`) | HKairport 484 km2 (`h11000`) | HKisland 484 km2 (`h11000`) |
|---|---|---|---|---|
| chunks of the box (120 m cores) | 171,810 | 70,840 | 33,856 | 33,856 |
| chunk files 5k / 5k with direction / 12k (GB) | 0.87 / 1.41 / 3.34 | 0.35 / 0.69 / 1.34 | 0.17 / 0.34 / 0.66 | 0.12 / 0.25 / 0.44 |
| box landmarks 5,000 per km2 (file) | 11,838,151 (0.19 GB) | 4,730,466 (0.08 GB) | 2,348,149 (0.04 GB) | 1,383,904 (0.02 GB) |
| pieces 5k, 200 m overlap: pieces, triples, GB | 100, 220,053,894, 7.41 | 48, 87,381,199, 2.95 | 25, 44,033,358, 1.48 | 25, 26,489,304, 0.89 |
| box landmarks 12,000 per km2 (file) | 28,594,731 (0.46 GB) | 11,503,651 (0.18 GB) | 5,671,907 (0.09 GB) | 3,328,996 (0.05 GB) |
| pieces 12k, 200 m overlap: pieces, triples, GB | 100, 373,603,266, 12.86 | 48, 145,941,255, 5.03 | 25, 78,562,569, 2.69 | 25, 47,722,989, 1.63 |
| count set (corners, GB) | 28,594,731, 0.69 | 11,503,651, 0.28 | 5,671,907, 0.14 | 3,328,996, 0.08 |
| codes h5k / h12k / h12kbox (GB) | 0.38 / 0.92 / 0.92 | 0.15 / 0.37 / 0.37 | 0.08 / 0.18 / 0.18 | 0.04 / 0.11 / 0.11 |
| all products (GB) | 29.5 | 11.8 | 6.1 | 3.7 |

Paths (VPAIR; HK the same with `h11000` in place of `box`):
- chunks `maps/vpair/bigmap/{harris05_d5k,harris05_d5k_ow4,harris05_d12k_ow4}/<i>_<j>.npz`;
- landmarks `maps/vpair/pieces/landmarks_big_d_harris05_d5k_z19_box.npy`, `..._d12k_ow4_z19_box.npy`;
- pieces `maps/vpair/pieces/big_d_harris05_d5k_z19_box_s5000_m400_0e41b9372504_o200/`,
  `maps/vpair/pieces/big_d_harris05_d12k_ow4_z19_box_s5000_m400_697a8ee6c229_o200/` (48 files each, `grid.json`);
- count set `maps/vpair/g2/countset_harris05_d12k_ow4_box.npz`;
- codes `maps/vpair/desc/map/sp50_m32_{h5k,h12k,h12kbox}_box.npy` (int8, 32 per row; rows = the 5k box landmarks,
  the count set, the 12k box landmarks; the 12k box landmarks are the count set in the same order, so h12kbox =
  h12k); no row is all zero (every corner was described).

**Build times** (processor only, the GPU was not used; other agents' jobs on the machine):

| Step | VPAIR | HKairport / HKisland (`h11000`) |
|---|---|---|
| front-end, 3 detectors | 65 min wall with 5 processes (5.3 core-hours, 192 km2 per hour per process) | ran behind the download (one process, 232 / 342 km2 per hour per process; sea is fast) |
| box landmarks + pieces 5k (48 / 25 pieces) | 236 s, host peak 1.1 GB | 183 s / 277 s, host peak 0.9 GB |
| box landmarks + pieces 12k | 370 s, host peak 1.6 GB | 311 s / 414 s, host peak 1.3 GB |
| count set | 19 s | 10 s / 10 s |
| codes (3,942 / 1,849 and 1,217 blocks of 512 m, 2 workers x 3 threads) + h12kbox | 2,113 s | 1,285 s / 1,005 s (both maps at once) |

Per km2 the products scale as on AMtown: VPAIR 4,645 landmarks (AMtown 4,812), 85,800 triples of the 5k pieces with
overlap (89,400), 2.9 MB of 5k pieces (3.0 MB), 4.9 MB of 12k pieces (5.2 MB).

## 5. Corner density (`maps_stats.py`; `maps/<area>/stats_<tag>.json`)

The detectors keep the strongest corners after NMS up to a cap of 5,000 (12,000) per km2 of valid pixels of each
160 m window; the corners of the 120 m core are kept. "Cap reached" = the window had at least as many corners after
NMS as its cap. Density per km2 of the box; chunks fully inside the box; cells of 960 m (8 x 8 chunks) for the
figures.

| Map | Share of the box with tiles | 5k: corners per km2 (box / with tiles) | 5k: windows with the cap reached | 5k: cells of 960 m, 5 / 50 / 95 % | 12k: corners per km2 (box / with tiles) | 12k: cap reached | 12k: cells 5 / 50 / 95 % |
|---|---|---|---|---|---|---|---|
| AMtown 2,460 km2 (stored) | 1.00 | 4,812 / 4,812 | (not recorded) | 4,565 / 4,827 / 5,012 | 11,624 / 11,624 | (not recorded) | 11,108 / 11,648 / 12,056 |
| VPAIR 1,018 km2 | 1.00 | 4,645 / 4,645 | 100.0 % | 4,146 / 4,692 / 4,992 | 11,295 / 11,295 | 100.0 % | 10,275 / 11,395 / 12,043 |
| HKairport 484 km2 | 1.00 (8 tiles absent: failed requests) | 4,852 / 4,853 | 100.0 % | 4,613 / 4,875 / 5,038 | 11,721 / 11,722 | 100.0 % | 11,166 / 11,764 / 12,123 | |
| HKisland 484 km2 | 0.62 (12,158 of 33,124 chunks without any tile: sea) | 2,862 / 4,595 | 92.5 % | 0 / 4,431 / 4,976 | 6,884 / 11,052 | 91.6 % | 0 / 10,768 / 12,012 | |

Reading:
- **VPAIR: the cap is reached in every window** (70,610 of 70,610 for both densities): the orthophotos (0.19 m
  tiles from 0.1 / 0.2 m sources) have enough Harris corners everywhere, fields and forest included. The mean density
  is 3.5 % (5k) and 2.8 % (12k) below AMtown: the cap holds per window, but the corners of a window gather where the
  texture is (the core keeps a share), and 1.7 % of the 960 m cells hold less than 80 % of the cap (5k; none on
  AMtown), mostly in the west half of the box (density map; the cause was not checked).
- **HKairport: the cap is reached in every window**, density as AMtown (4,852 per km2). 8 tiles failed in the download (network errors, not sea):
  8 holes of 70 m in 32 chunks.
- **HKisland: tiles cover 62 % of the box** (the rest is open sea without tiles: no corner there; 12,158 of 33,124
  chunks have no tile at all). Where tiles exist the density is 4,595 per km2 and the cap is reached in 92.5 % of the
  windows with tiles: coastal windows hold sea tiles with few corners. 8 tiles failed in the download (holes).

Figures (`data/work/demos/aerial/maps/fig/`): `density_hist_5k.png`, `density_hist_12k.png` (share of 960 m cells
per density, all maps), `density_<area>_<tag>_{5k,12k}.png` (density map per map; the VPAIR figures must carry the
attribution of `vpair_map.ATTRIBUTION` if published).

## 6. Hong Kong: what was built, and the commands for the rest

**Download** (lead, `data/work/demos/aerial_datasets/logs/fetch_hk.log`): one tile set for both areas, fetched
outwards from the two fetch centres. At 10:17 on 2026-11-27: 290,000 of 471,226 tiles checked, radius about 16.0 km
around each centre, 53,356 missing. Of the missing tiles, 16 failed by network errors (the log names them) and the
others have no tile (open sea: no answer with an image). The front-end ran behind the download in passes
(`bigmap_frontend.py --area <hk> --half-km 12.5`, one process) until 09:55.

**Built: the 22 km squares (half 11,000 m, 484 km2) of both areas**, the largest squares whose chunks were all done
(a square of half h needs the download radius h x 1.41: 15.6 km for 11 km). The 25 km squares (625 km2) need a radius
of 17.7 km; at 16.0 km about 1,100 chunks per area (the corners of the square) still waited for tiles. 25 pieces of
5 km per map (the last row and column 2 km). Every product of section 2 exists for both (table of section 4).

**Commands for the 625 km2 maps** (from the worktree or the merged branch; every step resumes; the chunks of the
22 km squares are reused, the pieces, count sets and codes are made new for the 25 km box):

```
# when fetch_hk.log reports a radius of 17.7 km or more:
bash scripts/aerial/maps_build.sh hkairport 12500          # front-end (6 processes), check, pieces, count set, codes, stats
bash scripts/aerial/maps_build.sh hkisland 12500
# the 16 tiles that failed (network errors): after a new run of the fetch has stored them, redo the chunks that lacked
# them and the products of the box (delete the piece folders, count set and codes of that tag first):
env -u PYTHONPATH uv run python scripts/aerial/bigmap_frontend.py --area hkairport --half-km 12.5 \
    --detectors harris05_d5k harris05_d5k_ow4 harris05_d12k_ow4 --redo-filled
env -u PYTHONPATH uv run python scripts/aerial/maps_stats.py --area hkairport --half 12500 --products
```

Expected size of each 625 km2 map: about 1.3 times the 22 km map (HKairport about 8 GB, HKisland about 5 GB); time
on 6 processes about 15 min for the front-end of the missing chunks, 40 min for pieces, count set and codes.

## 7. What the run of the frozen method on a new flight still needs (not done here: query side)

The map side is complete for VPAIR and for the HK squares built (section 6). The query side and the run scripts still
read AMtown in these places:
- `pc_run.py` builds its queries from the AMtown01 bag (`aerial.data.Frames`, `queries.frame_points` on the drone
  cache `cache/det/drone/<detector>/<frame>.npz`); with another area it accepts only `--build-only`. The map loaders
  inside the run (`box_dirs`, `piece_dirs`, `piece_count_set`) already take the area (`area=` passed through). A run
  needs: the drone front-end of the new flight (same detectors) and its query tables from `uavscenes.SeqFrames` /
  `vpair.VpairFrames`, then `--area` for the run.
- `ds_run.py` reads the map codes from `desc/map/sp50_m32_<set>.npy` (AMtown); another map has
  `maps/<area>/desc/map/sp50_m32_<set>_<tag>.npy`. The query codes (`desc/query/...`) come from the drone images of
  the flight (same network, banks, PCA).
- `ds_rescore.py` (descriptor count), `li_common.py`, `ni_runs.sh`, `sc_run.py`, `pc_eval.py`, `check2.CornerMap.load
  (keep_half=...)` hold AMtown paths or the AMtown centre.
- Evaluation calibration: HK has no measured shift (`shift_file = None`). Like AMtown (RoMa oracle on the tune part)
  or VPAIR (orthophoto check on the even segments), HKisland can be measured on its development runs only
  (HKisland01, HKisland_GNSS01; ORACLE) and the value written to a file named in `mapdef`. Every HKairport run is
  locked, so HKairport gets no measured shift before the final run (an open decision: no shift, or the HKisland
  value of the same tile source).
- Not-in-map control by omission: works per piece as on AMtown (the pieces touching the flight box left out).

## 8. What was not done

- No method, baseline or query front-end on any flight; no frame table, image or pose of a flight was opened (the
  locked runs of the split included). The map boxes come from the dataset reports (VPAIR box, HK fetch centres).
- The query side of the run scripts (section 7) stays AMtown; `pc_run.py` refuses a run on another area.
- HK: the 25 km squares (625 km2) were not built (download radius 16.0 km of the 17.7 km needed; section 6); the
  16 failed tiles were not fetched again; no calibration shift.- The dense maps were not checked against the drone images (repeatability of the corners on the orthophotos of
  another season and source): that needs query images, not allowed here.
- `box_dirs` (map directions as one file per box) was not built for the new maps: the runs read the directions per
  piece from the chunk files (`--piece-dirs`, as the descriptor runs on AMtown).
- SAM segments (`--sam`) and the other detectors of the front-end were not run on the new maps (not part of the
  frozen method).
- No byte-for-byte comparison of `.npz` files (the zip entries carry the write time); the comparison is value for
  value.
