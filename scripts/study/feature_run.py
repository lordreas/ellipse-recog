"""Scale plan S5, step 4: the standard runner with the prototype method ``ours_engine_feat`` registered.

``feature_method.py`` defines and registers the method; this script then calls
``python -m ellipse_recog.eval.run`` with the same arguments. ``--write-config`` writes
``configs/boreas/scale_features.toml`` from the key designs chosen on Glen Shields validation
(``data/work/demos/scale/features/designs_gs_validation.json``).

  env -u PYTHONPATH uv run python scripts/study/feature_run.py --write-config
  scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/feature_run.py \\
      --config configs/boreas/scale_features.toml --methods feat_top90_key --split validation --run-id scale-f-val-top90-key
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_method  # noqa: E402,F401  (registers ours_engine_feat)
from feature_method import FEAT, REPO  # noqa: E402

HEADER = '''# Scale plan S5, step 4 (agent "features", 2026-11-17): prototype of an object class key on the frozen
# triples `ours_engine_tri`. Method `ours_engine_feat` (scripts/study/feature_method.py, registered by
# scripts/study/feature_run.py, which then calls the standard runner). Same map, objects, tuples and engine values
# as `ours_engine_tri` in engine.toml; only the class test is added. Key designs (features, class borders, query
# margin) were chosen on Glen Shields validation only (scripts/study/feature_study.py); nothing here is chosen on
# test or on the freeway. Modes: "key" removes lookup rows whose object pairs disagree in class before the cap
# (as a key in the lookup would; the count is unchanged); "cos" uses the engine option feat_min_cos (after the
# cap, on candidates and on the count).
#   env -u PYTHONPATH uv run python scripts/study/feature_run.py --config configs/boreas/scale_features.toml \\
#       --methods <name> --split validation --run-id scale-f-val-<name>

[run]
name = "scale_features"
map_split = "outbound"
sets = ["A", "B", "B2", "C", "D", "E"]
split = "validation"
budget_s = 2.0
refine = true
'''

BASE = '''landmarks = "objects"
feature = "geom"
record_bytes_per_point = 4000
map_tuples = "keyframe"
query_pool = "map_rule"
[methods.{n}.landmark_params]
max_footprint = 4.0
min_extent_z = 0.25
min_points = 6
max_range = 100.0
[methods.{n}.spatial]
neighborhood_radius = 25.0
min_span = 4.0
max_span = 40.0
hash_radius = 0.8
fit_radius = 0.5
verification_radius = 0.8
min_fraction = 0.15
min_extra = 4
[methods.{n}.engine]
take = 8
vote_dof = "gravity"
accept_count = 24.0
accept_slope = 0.13
[methods.{n}.engine.extra]
tuple = "triple_gravity"
regroup = 1.5
'''

# designs of feature_study.py (Glen Shields validation) carried to the prototype; see docs/scale_features.md
CHOSEN = (('hmean', 'd90'), ('hmean', 'd95'), ('top', 'd90'), ('top', 'd95'), ('density', 'd90'), ('pair', 'd90'),
          ('pair', 'd95'))


def write_config():
    D = json.loads((FEAT / 'designs_gs_validation.json').read_text())
    parts = [HEADER]
    for f, t in CHOSEN:
        c = D['_pairs'][t] if f == 'pair' else D[f][t]
        feats = c['features'] if f == 'pair' else [f]
        k = c['k'] if f == 'pair' else [c['k']]
        margin = c['margin'] if f == 'pair' else [c['margin']]
        borders = c['borders'] if f == 'pair' else [c['borders']]
        tag = '_'.join(feats) + t[1:]
        for mode in ('key', 'cos'):
            n = f'feat_{tag}_{mode}'
            parts.append(f'# ---- {n}: {" + ".join(feats)}, {" x ".join(map(str, k))} classes, query margin '
                         f'{", ".join(f"{m:.4g}" for m in margin)}; Glen Shields validation pairs: agreement '
                         f'{100 * c["agree"]:.1f}%, random pass {100 * c["pass_"]:.0f}% ----')
            parts.append(f'[methods.{n}]\nmethod = "ours_engine_feat"\nmode = "{mode}"\n' + BASE.format(n=n))
            parts.append(f'[methods.{n}.key]\nfeatures = {json.dumps(feats)}\nmargin = {json.dumps(margin)}\n'
                         f'borders = {json.dumps(borders)}\n')
    (REPO / 'configs' / 'boreas' / 'scale_features.toml').write_text('\n'.join(parts))
    print('written configs/boreas/scale_features.toml')


if __name__ == '__main__':
    if sys.argv[1:] == ['--write-config']:
        write_config()
    else:
        from ellipse_recog.eval.run import main
        sys.exit(main(sys.argv[1:]))
