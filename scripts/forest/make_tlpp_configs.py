"""Write TreeLoc++ inter configurations (copies of its config/inter_v03_v04.yaml, changed lines marked)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
F = REPO / 'data/work/demos/forest'
BASE = (F / 'ext/TreeLoc-plusplus/config/inter_v03_v04.yaml').read_text().splitlines()


def make(name, query, map_, edges):
    out = ['# TreeLoc++ inter configuration (copy of its config/inter_v03_v04.yaml); CHANGED lines are marked.',
           '# Relative paths are relative to the TreeLoc++ folder.']
    for line in BASE[1:]:
        s = line.strip()
        if s.startswith('query_root:'):
            line = f'  query_root: {query}  # CHANGED'
        elif s.startswith('map_root:'):
            line = f'  map_root: {map_}  # CHANGED'
        elif s.startswith('test_region_family:'):
            line = '  test_region_family: wild_v  # CHANGED: explicit (map roots may be renamed)'
        elif s.startswith('enabled: false  # Whether GTSAM'):
            line = '  enabled: true  # CHANGED: ranked pairs also for queries without a true map frame'
        elif s.startswith('output_dir:'):
            line = f'  output_dir: {edges}  # CHANGED'
        out.append(line)
    (REPO / 'configs/forest' / f'{name}.yaml').write_text('\n'.join(out) + '\n')


R = '../../runs/treelocpp'     # relative to the TreeLoc++ folder (data/work/demos/forest/ext/TreeLoc-plusplus)
S = '../../shifted'
make('tlpp_inter_q04_m03', 'data/Wild_V04', 'data/Wild_V03', f'{R}/edges_q04_m03')
make('tlpp_inter_q03_m04', 'data/Wild_V03', 'data/Wild_V04', f'{R}/edges_q03_m04')
make('tlpp_inter_q04_m03_shift', 'data/Wild_V04', f'{S}/Wild_V03', f'{R}/edges_q04_m03_shift')
make('tlpp_inter_q03_m04_shift', 'data/Wild_V03', f'{S}/Wild_V04', f'{R}/edges_q03_m04_shift')


def make_intra(name, seq, edges):
    base = (F / f'ext/TreeLoc-plusplus/config/full_v{seq[1:]}.yaml').read_text().splitlines()
    out = [f'# TreeLoc++ intra configuration (copy of its config/full_v{seq[1:]}.yaml); CHANGED lines are marked.',
           '# Relative paths are relative to the TreeLoc++ folder.']
    for line in base[1:]:
        s = line.strip()
        if s.startswith('enabled: false  # Whether GTSAM'):
            line = '  enabled: true  # CHANGED: ranked pairs also for queries without a true map frame'
        elif s.startswith('output_dir:'):
            line = f'  output_dir: {edges}  # CHANGED'
        out.append(line)
    (REPO / 'configs/forest' / f'{name}.yaml').write_text('\n'.join(out) + '\n')


make_intra('tlpp_intra_v03', 'V03', f'{R}/edges_intra_v03')
make_intra('tlpp_intra_v04', 'V04', f'{R}/edges_intra_v04')
