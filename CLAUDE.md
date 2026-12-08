# ellipse-recog

Geometry-first place recognition: local point tuples are hashed geometrically
for retrieval, appearance features are used only to select, prioritise and
verify. The synthetic studies are done; current work is the real-data
evaluation on Boreas.

**Current work since 2026-11-12: four demos on one shared engine** (LiDAR on
Boreas, visual-inertial on EuRoC with OKVIS2-X, satellite images on VIGOR,
floor plans on Hilti-Trimble). State and verdicts:
[docs/demo_status.md](docs/demo_status.md). The Boreas work follows
[docs/boreas_plan.md](docs/boreas_plan.md); read it before changing anything
there; it holds the scope, interface, methods, milestones and the facts
already verified about the dataset.

## Commands

- Always prefix Python with `env -u PYTHONPATH`: this machine exports a ROS
  `PYTHONPATH` that crashes `pytest` at plugin load and can shadow dependencies.
- Tests: `env -u PYTHONPATH uv run pytest -q`
- Environment and dependencies are managed with `uv`. Install with
  `env -u PYTHONPATH uv sync --all-extras`; syncing only some extras
  uninstalls the others.
- Implementation log (deviations, `tuplehash` changes, results):
  [docs/boreas_log.md](docs/boreas_log.md).

## Rules

- Ground truth never reaches a method's `localize`; only the map builder, the
  evaluator and the audit read it.
- Results are the poses of the method itself. Methods do no dense registration.
  From 2026-11-18 the common ICP is not run and not reported (user decision: it
  moved right answers away at 30 m and more from the map drive).
- No in-map label by distance: an answer within 2 m and 5 deg of the truth is
  found at every distance to the map; beyond 15 m it is a wrong place. Report the
  fall-off of recall with the distance to the map drive.
- Commit on the branch `devel`; never push unless the user asks. `devel` holds all work in one linear history
  (made linear on 2026-12-08; no merge commits: rebase side work onto it). `main` stays as it is. Commit ids
  written in the docs before that date: [docs/history_map_2026-12-08.tsv](docs/history_map_2026-12-08.tsv).
- Commit messages carry no trailer lines (no `Co-Authored-By`, no session link): the user is the only author.
- Data lives under `BOREAS_ROOT` (full sequences, no streaming) and
  `WORK_ROOT`; both are outside git. Check free disk space before downloads and
  large cache writes; never delete files outside the repo and those directories.
- Do not redesign the tuple-hash algorithm as part of the evaluation work; port
  it and record every change made to it.
- One engine (`src/ellipse_recog/core/`) does all matching for every demo. A
  demo adds only a front-end that produces landmarks (`core/types.py`), never
  matching logic of its own.
- New datasets live under `data/datasets/`, demo outputs under
  `data/work/demos/`. The VIGOR copy on the NAS is read-only.
- OKVIS2-X is the submodule `external/okvis2-x` on the local branch
  `wip/lf/localization`; custom OKVIS features go there. Never push it unless
  the user asks.
