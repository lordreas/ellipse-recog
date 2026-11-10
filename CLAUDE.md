# ellipse-recog

Geometry-first place recognition: local point tuples are hashed geometrically
for retrieval, appearance features are used only to select, prioritise and
verify. The synthetic studies are done; current work is the real-data
evaluation on Boreas.

**Current work: implement [docs/boreas_plan.md](docs/boreas_plan.md).** Read it
before changing anything; it holds the scope, interface, methods, milestones
and the facts already verified about the dataset.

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
- Every result is reported before and after the common ICP, never only after.
  Methods themselves do no dense registration; the runner applies the ICP.
- Commit on the branch `boreas-eval`; never push unless the user asks.
- Data lives under `BOREAS_ROOT` (full sequences, no streaming) and
  `WORK_ROOT`; both are outside git. Check free disk space before downloads and
  large cache writes; never delete files outside the repo and those directories.
- Do not redesign the tuple-hash algorithm as part of the evaluation work; port
  it and record every change made to it.
