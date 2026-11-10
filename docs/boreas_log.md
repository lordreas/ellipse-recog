# Boreas evaluation — implementation log

Running record required by section 14 of [boreas_plan.md](boreas_plan.md):
what is done and verified, deviations from the plan, and every change made
inside `tuplehash`. Newest entries at the end of each section.

## Milestones

### M0 — repository move (2026-11-10)

- Package reorganised as in plan section 11: `tuplehash/` (core),
  `synthetic/` and `synthetic/legacy2d/` (all study code), new `boreas/`.
  Tests moved to `tests/synthetic/`, study scripts to `scripts/synthetic/`.
- `tuplehash/quad2d.py` holds `HashingError`, `_quad_unit_square_coordinates`,
  `FeatureKernel`, `GaussianFeatureKernel`, `canonical_quad_batch`,
  `hash_ball_feasible`, `quad_query_variants`, moved byte-for-byte (AST line
  ranges) from `qpi.py` and `ellipse_matcher.py`, which re-import them.
  `import ellipse_recog.tuplehash.scheduling` loads no synthetic module.
- The top-level `ellipse_recog/__init__.py` no longer re-exports the legacy 2D
  API (it moved to `synthetic/legacy2d/__init__.py`), so importing the package
  does not pull in Dash/Plotly.
- Provenance path lists in the study scripts point at the new files; old
  study output directories will not resume (accepted in the plan).
- Optional dependency groups `boreas`, `lidar`, `viz`, `vision` in
  `pyproject.toml`. Install with `uv sync --all-extras`; syncing a subset
  uninstalls the others.
- Check: 107 tests pass; every `ellipse_recog` import in every study script
  resolves; the `ellipse-recog` CLI starts.

## Deviations from the plan

- Download order (section 4): files are fetched in priority order (poses and
  calibration, every 10th scan with its image, every 2nd scan, the rest, radar
  and videos) so development can start before a sequence is complete.
  `BOREAS_ALLOW_INCOMPLETE=1` lets the data layer use an incomplete sequence;
  runs made with it are marked in the manifest and must not be reported.
- Download bandwidth on this machine is about 10 MB/s in total (measured with
  1-64 parallel connections), so the two first sequences (217 GB) take about
  six hours.

## Changes inside `tuplehash`

None so far (M0 moved files without editing their code, apart from import lines).
