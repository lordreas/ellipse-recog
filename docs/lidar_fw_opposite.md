# Scans on the other carriageway of the freeway: where they are lost, and the satellite lessons (agent "fwopp", 2026-11-26)

Status: split written down before any run (this section). Results follow below when they exist.

## Split (fixed by the lead; written here before any run)

- Map drive `boreas-2025-07-18-16-24` (southbound). Query drive in the opposite direction `boreas-2025-08-13-07-54`
  (northbound, 5,790 scans, about 10 m apart). Per-scan table `data/work/demos/limits/tables/fw-direction-perscan.csv`
  (`s` = distance along the drive in m, `near_map_m` = distance to the map drive in m).
- **Tuning part:** scans of `boreas-2025-08-13-07-54` with `near_map_m` in [30, 50) and `s` in [20,000, 25,000) or
  [45,000, 50,000): 1,000 scans (500 per stretch; all of set FC). Present result of the reference with the object
  check on it: 354 found, 2 near, 644 refused, 0 wrong place (column `obj` of the per-scan table).
- **Held out:** every other scan of the opposite direction. No new variant runs on it; no result of a new variant on
  it is read.
- **Guard sets** (may be run): (1) same direction: drive `boreas-2025-08-13-11-52` (set FA), every 11th scan in drive
  order, 517 scans (the brief says about 500); found must not fall. (2) not in map: the 615 scans of Glen Shields set
  E (`boreas-2022-08-05-15-01`, query pack `gs-test`) against the freeway map; answers must stay at 0 (every answer
  there is a wrong place: the scans lie 7-18 km from the freeway map).
- Labels (evaluation only): found = within 2 m and 5 deg of the truth; near = other answers within 15 m; wrong place
  = beyond 15 m. No in-map label by distance. ORACLE = a number that uses the truth (diagnosis only).
