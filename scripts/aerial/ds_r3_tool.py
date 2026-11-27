"""Round 3 of the agent "desc": run a map tool with the denser detectors and this study's own map folders
(``ds_r3_reg.register``).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_tool.py front --half-km 12.5 --detectors harris05_d30k_ow4 --shard 0/6
    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_tool.py pieces --tag build-r3 --map big_d_harris05_d30k_ow4_z19 \
        --half 12500 --size 5000 --overlap 200 --config configs/aerial/standard/single.toml --build-only
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
tool = sys.argv.pop(1)
if tool == 'front':
    import bigmap_frontend
    bigmap_frontend.main()
elif tool == 'pieces':
    import pc_run
    pc_run.main()
else:
    raise SystemExit(f'unknown tool {tool}')
