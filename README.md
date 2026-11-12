# ellipse-recog

Geometry-first place recognition: local point tuples are hashed geometrically
for retrieval; appearance features only select, prioritise and verify. The
synthetic studies below are done; the current work is the real-data evaluation
on Boreas.

## Boreas evaluation (current work)

Single-frame place recognition without a prior: one LiDAR scan plus its
forward camera image in, a map pose out. Plan:
[docs/boreas_plan.md](docs/boreas_plan.md); log:
[docs/boreas_log.md](docs/boreas_log.md); first results:
[docs/boreas_results.md](docs/boreas_results.md).

Always run Python as `env -u PYTHONPATH uv run ...` on this machine (a ROS
`PYTHONPATH` breaks pytest).

```bash
env -u PYTHONPATH uv sync --all-extras
# data: full sequences under BOREAS_ROOT (default data/boreas); derived data under WORK_ROOT (default data/work)
env -u PYTHONPATH uv run python scripts/boreas/download.py --sequences boreas-2020-11-26-13-58 boreas-2020-12-01-13-26 \
    --first configs/splits/both/map.csv configs/splits/outbound/queries.csv --log data/work/logs/download.log
env -u PYTHONPATH uv run python scripts/boreas/make_splits.py           # map keyframes and query sets (committed)
scripts/boreas/run_main.sh m1                                          # all methods on sets A, B, B2, merged report
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml --methods btc --sets A --limit 20
env -u PYTHONPATH uv run python -m ellipse_recog.eval.audit --config configs/boreas/main.toml --method ours_l3_clip --sets A B
env -u PYTHONPATH uv run python -m ellipse_recog.viz.play data/work/runs/<run> --method <name> [--set B] [--only failures]
```

Every method implements `ellipse_recog.api.PlaceRecognizer` (`build_map`,
`load_map`, `localize(frame, budget_s)`); `Frame` carries no pose. The runner
applies one common ICP to a copy of every estimate and reports both. Methods:
`ours` (tuple hash, `tuplehash/`), `feature_first`, `association`,
`scan_context`, `btc`, `std` (released cores, `external/` submodules, built by
`scripts/native/build.sh`), `visual`, and the references `keyframe_oracle`,
`oracle`, `abstain`.

GPU methods (CUDA kernels through CuPy, extra `gpu`; an NVIDIA GPU is needed):

| config | methods | what |
|---|---|---|
| `configs/boreas/gpu.toml` | `ours_gpu_vote_live`, `ours_gpu_vote_dense`, `ours_gpu` | the whole query on the GPU: object extraction (`landmarks/objects_gpu.py`), candidates, pose votes, decision (`gpu/`) |
| `configs/boreas/vote.toml` | `ours_vote`, `ours_vote_dense`, `ours_vote_feat` | the same decision with PyTorch operations (reference) |
| `configs/boreas/twostage.toml` | `ours_two_stage`, `ours_two_stage_dense` | vote-first tuple hash, else a BEVPlace++ pose verified by the object count |
| `configs/boreas/bevplace.toml` | `bevplace`, `bevplace_top50` | BEVPlace++ baseline (`external/bevplace2`, released weights) |

Benchmarks: `scripts/bench/query_bench.py` (time per stage), `extract_bench.py`,
`lookup_bench.py`, `scale_bench.py` (map size), `scripts/boreas/run_timing_idle.sh`
(all methods, one process at a time). Camera landmark studies: `scripts/study/`.

The synthetic tools below live in `ellipse_recog.synthetic` (CLI
`ellipse-recog`); their scripts are in `scripts/synthetic/`.

## Synthetic studies


The project uses `uv` for environment and dependency management. 

```bash
uv sync
uv run ellipse-recog generate-map --out data/datasets/default
uv run ellipse-recog generate-queries --dataset data/datasets/default --out data/queries/default
uv run ellipse-recog build-index --dataset data/datasets/default --out data/indices/default --min-tuple-span-m 1 --max-tuple-span-m 8
uv run ellipse-recog recognize --dataset data/datasets/default --index data/indices/default --queries data/queries/default --min-tuple-span-m 1 --max-tuple-span-m 8 --out data/predictions/default.json
uv run ellipse-recog visualize --dataset data/datasets/default --queries data/queries/default --predictions data/predictions/default.json --out viewer.html
uv run ellipse-recog evaluate --dataset data/datasets/default --out data/evaluations/default --overwrite
```

Defaults generate a `1000 m x 1000 m` map at roughly `1 point / m^2`, so the first command writes about one million points. Queries default to `5 m` crop radius, dropout enabled, and no position or color noise. Use smaller values while testing:

```bash
uv run ellipse-recog generate-map --out data/datasets/tiny --width-m 20 --height-m 20 --rho 0.5 --overwrite
uv run ellipse-recog generate-queries --dataset data/datasets/tiny --out data/queries/tiny --count 5 --crop-radius-m 4 --overwrite
uv run ellipse-recog build-index --dataset data/datasets/tiny --out data/indices/tiny --gamma 1 --min-tuple-span-m 1 --max-tuple-span-m 6 --overwrite
uv run ellipse-recog recognize --dataset data/datasets/tiny --index data/indices/tiny --queries data/queries/tiny --min-tuple-span-m 1 --max-tuple-span-m 6
uv run ellipse-recog visualize --dataset data/datasets/tiny --queries data/queries/tiny --out tiny_viewer.html
```

Generated datasets live under `data/` by convention and are ignored by git.

## Colored-dot QPI ablation (static plots)

The final study compares Astrometry.net-style exhaustive hypothesis verification,
geometry-only voting, feature voting, and feature-guided selection + voting.
All methods use geometric QPI ball queries and additional-point acceptance.
The Astrometry-style baseline is a 2D adaptation, not upstream `solve-field`.

[Final plot gallery](data/benchmarks/qpi_final/figures/README.md) ·
[Protocol and interpretation](docs/qpi_benchmark.md) ·
[Related work](docs/qpi_related_work.md)

```bash
uv run python scripts/synthetic/run_final_qpi.py
uv run python scripts/synthetic/plot_final_qpi.py
uv run python scripts/synthetic/illustrate_final_qpi.py
```

The final run includes maps up to one million points, position and feature noise
sweeps, and separately timed early-exit queries. Figures are exported as PNG,
SVG and PDF. The appearance interface accepts arbitrary `(N, D)` feature arrays;
RGB is the current synthetic input. Retained selectors are `geometry` and
`joint_distance`; PCA and unsuccessful experimental selectors were removed.

For a smaller configurable two-method experiment:

```bash
uv run ellipse-recog benchmark-qpi --out data/benchmarks/qpi_quick \
  --map-sizes 1000,10000 --sample-budgets 1,4,8,16 \
  --seeds 10 --queries-per-seed 10 --negative-queries 5 \
  --calibration-queries 10 --calibration-negatives 5
```

## Forest surface benchmark (current evaluation)

The current comparison uses noise-free cylinder/sphere forests with persistent
random RGB patches. Query observations add pose changes, dropout and noise;
independent surface resampling and repeated geometry are separate stress tests.
All new controlled and native baseline evaluations use this world.

See the [forest protocol](docs/forest_benchmark.md) and
[forest measurements and plots](data/benchmarks/forest/README.md).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_study.py --stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_native.py --stress
uv run python scripts/synthetic/report_forest_study.py
```

Native BTC/STD require the standalone build described in the protocol. Reports
also require separate validation runs; run manifests record exact parameters.

## Compute-constrained 2D / 3D study (archived uniform/surface experiments)

The new shared evaluator compares three-, four-, and five-point descriptors in
2D and 3D under actual wall-clock deadlines. It includes uniform, surface and
repeated-geometry maps, feature-ranked verification, and explicitly labeled
literature-inspired controls.

Start with the [concise findings](data/benchmarks/spatial_compute/README.md),
[implementation and protocol](docs/spatial_compute.md), and
[matched feature-priority comparison](data/benchmarks/spatial_scheduling/report.md).

```bash
uv run python scripts/synthetic/run_budget_2d.py --queries 6
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_spatial_study.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/audit_spatial_retrieval.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_spatial_scheduling.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_queue_control.py
uv run python scripts/synthetic/report_spatial_study.py
uv run python scripts/synthetic/report_spatial_scheduling.py
```

Run timing studies serially. Native lookup calls can exceed a deadline; overruns
are recorded and late decisions are excluded. C2O/BTC-inspired controls use our
supplied point features and are not full upstream reproductions.

## Interactive workbench

The Dash workbench keeps all matching logic in Python and uses the browser for interaction and plotting. Build both indices first, then launch the local app:

```bash
uv run ellipse-recog build-index \
  --dataset data/datasets/small \
  --out data/indices/small_ellipse \
  --hash-kind ellipse5 \
  --gamma 5 \
  --min-tuple-span-m 1 \
  --max-tuple-span-m 8 \
  --overwrite

uv run ellipse-recog build-index \
  --dataset data/datasets/small \
  --out data/indices/small_quad \
  --hash-kind quad4 \
  --gamma 5 \
  --min-tuple-span-m 1 \
  --max-tuple-span-m 8 \
  --overwrite

uv run ellipse-recog app \
  --dataset data/datasets/small \
  --ellipse-index data/indices/small_ellipse \
  --quad-index data/indices/small_quad
```

Click the map to choose the place to recognize, adjust radius/dropout, right-click query points to remove or restore them, then press **Search**. The lower rows show ellipse and Astrometry candidates, candidate focus controls, tuple-vertex guide markers, transformed query points, and green consensus inlier rings.

## Hashing and recognition

The place-recognition path follows the same broad shape as Astrometry.net: sample tuples from the map, convert each tuple into a low-dimensional geometric hash, index those hashes in a KD tree, hash sampled query tuples, then use Procrustes alignment and geometric consensus to keep only transforms that agree across many query points.

Two tuple hashes are supported:

- `ellipse5`: five points fit an ellipse. The hash is either scale-aware, using focal distance plus ellipse shape and arc fractions, or scale-invariant, dropping focal distance.
- `quad4`: four points use the Astrometry.net quad hash, which is scale-invariant by construction.

Details live in:

- [Quintuple ellipse hash](docs/hashing/quintuple_ellipse.md)
- [Astrometry quad hash](docs/hashing/quad_astrometry.md)
- [Recognition pipeline](docs/recognition.md)

## Descriptor evaluation

Run the evaluator to compare the Astrometry.net-style quad descriptor against the ellipse quintuple descriptor over a shared query set. By default it generates `100` no-position-noise, no-color-noise queries, builds both indices, recognizes every query with both descriptors, and writes:

- `results.csv`: one row per descriptor/query pair
- `summary.json`: machine-readable precision, pose-error, consensus, coverage, and runtime statistics
- `report.md`: human-readable precision and runtime report
- `predictions/*.json`: compact best-match records for each descriptor

The evaluator prints phase messages and a small progress bar over descriptor/query recognition runs. Disable it with `--no-progress` for quiet batch jobs.

```bash
uv run ellipse-recog evaluate \
  --dataset data/datasets/default \
  --out data/evaluations/default \
  --query-count 100 \
  --position-noise-std-m 0 \
  --color-noise-std 0 \
  --overwrite
```

Evaluation precision is `correct predictions / predictions returned`. Recall is `correct predictions / total queries`. A match is counted as correct when both `--success-translation-error-m` and `--success-rotation-error-deg` are satisfied against the stored query ground-truth transform.

## Common parameters

| Area | Parameter | Default | Meaning |
| --- | --- | ---: | --- |
| Map | `--width-m`, `--height-m` | `1000`, `1000` | Metric map extent. |
| Map | `--rho` | `1.0` | Expected points per square meter. |
| Map | `--point-radius-m` | `0.05` | Stored point radius used for plotting/metadata. |
| Query | `--crop-radius-m` | `5.0` | Circular local observation radius. |
| Query | `--dropout-fraction` | `0.1` | Fraction of crop points removed before recognition. |
| Query | `--position-noise-std-m` | `0.0` | Gaussian metric noise applied to query point positions. |
| Query | `--color-noise-std` | `0.0` | Gaussian RGB jitter applied to query colors. |
| Index | `--hash-kind` | `ellipse5` | `ellipse5` or `quad4`. |
| Index | `--gamma` | `1.0` | Target mean point appearances in sampled tuples. With tuple size `k`, target tuple count is approximately `gamma * N / k`. |
| Index | `--min-tuple-span-m` | required | Reject tuples whose widest pair is smaller than this. |
| Index | `--max-tuple-span-m` | required | Reject tuples whose widest pair is larger than this. Also normalizes scale-aware focal distance. |
| Index | `--scale-invariant/--scale-aware` | scale-aware | For `ellipse5`, choose whether focal distance participates in the KD-tree hash. |
| Recognition | `--transform-model` | `se2` | `se2` estimates rotation+translation. `sim2` also estimates scale and is valid for `quad4` or scale-invariant `ellipse5`. |
| Recognition | `--query-tuple-samples` | `200` | Number of query tuples sampled for KD lookup. |
| Recognition | `--index-neighbors` | `5` | Number of nearest index tuples tested per query tuple. |
| Recognition | `--ransac-inlier-threshold-m` | `0.25` | A transformed query point is an inlier if its nearest map point is within this distance. |
| Recognition | `--success-inlier-fraction` | `0.25` | Candidate tuple ellipses at or above this inlier fraction are marked successful for visualization. |
| Visualization | `--query-id` | `0` | Query shown in the local crop panel and highlighted in the ground-truth panel. |
| Visualization | `--max-map-points` | `100000` | Maximum globally sampled map points shown for context. The selected crop is still plotted at full resolution. |
| Visualization | `--margin-m` | `20.0` | Margin around the ground-truth map axes. |
| Visualization | `--predictions` | unset | Optional prediction JSON. When present, the viewer draws successful candidate hashes in green, failed hashes in red, and best transformed query points as blue open circles. |
| Visualization | `--max-candidate-hashes` | `120` | Maximum successful/failed candidate hashes to draw from the prediction file. The old `--max-candidate-ellipses` alias is still accepted. |
| App | `--ellipse-index`, `--quad-index` | required | Prebuilt indices used by the Dash workbench. They must reference the selected dataset. |
| App | `--initial-radius-m`, `--radius-min-m`, `--radius-max-m` | `5`, `1`, `20` | Query crop radius slider settings. |
| App | `--max-plot-map-points` | `250000` | Maximum map points shown in the browser. Recognition still uses the full map and full indices. |
| App | `--query-tuple-samples`, `--index-neighbors` | `500`, `20` | Interactive recognition sampling and KD-neighbor search budget. |
| App | `--max-candidate-hashes` | `120` | Maximum candidate records retained for interactive plotting. |
| Evaluation | `--query-count` | `100` | Number of generated queries used for the descriptor comparison. |
| Evaluation | `--ellipse-gamma`, `--quad-gamma` | `5.0`, `5.0` | Separate index density controls for the ellipse and quad descriptors. |
| Evaluation | `--success-translation-error-m` | `1.0` | Maximum translation error for a prediction to count as correct. |
| Evaluation | `--success-rotation-error-deg` | `10.0` | Maximum rotation error for a prediction to count as correct. |
| Evaluation | `--ellipse-scale-invariant/--ellipse-scale-aware` | scale-aware | Whether the ellipse descriptor comparison includes focal distance in the hash. |
| Evaluation | `--ellipse-transform-model`, `--quad-transform-model` | `se2`, `se2` | Procrustes model used by each descriptor during evaluation. |
| Evaluation | `--progress/--no-progress` | progress | Show or hide evaluator phase messages and the descriptor/query progress bar. |

Every CLI command prints a hierarchical timing table. Repeated blocks, such as tuple hash calls, report call count, mean, median, standard deviation, minimum, maximum, and total runtime.

For `ellipse5`, many random five-point tuples do not fit a valid ellipse. The index builder therefore keeps sampling in rounds until valid hashed tuple appearances reach the requested budget or `--max-sampling-rounds` is reached. If recognition returns a visually wrong place with a moderate inlier fraction, increase `--gamma`, `--max-sampling-rounds`, `--query-tuple-samples`, and `--index-neighbors`; sparse quintuple coverage can otherwise produce random nearest-neighbor false positives.
