"""Identity check of a kernel method against the PyTorch engine on the same queries (docs/scale_submap.md, section
"On the kernel methods"): per query the status (answered or not) and, where both answered, the difference of the
positions and headings; the rows of both are the runs of ``lidar_submap_run.py``.

  env -u PYTHONPATH uv run python scripts/study/lidar_submap_kernels.py \
      --a scale-s-val-2x2:scan__scan__nfa --b scale-s-k-val-id:scan@ours_gpu_tri_k_noline__scan__nfa
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402
from ellipse_recog.geometry import rotation_angle_deg  # noqa: E402


def rows(spec: str):
    rid, _, method = spec.partition(':')
    d = load_results(work_root() / 'runs' / rid)
    return d[d['method'] == method].drop_duplicates('uid').set_index('uid')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs='+', required=True, help='run:method of the reference (PyTorch)')
    ap.add_argument('--b', nargs='+', required=True, help='run:method of the kernel method, same order')
    o = ap.parse_args()
    for sa, sb in zip(o.a, o.b):
        A, B = rows(sa), rows(sb)
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        ans_a, ans_b = A['est'].notna(), B['est'].notna()
        both = ans_a & ans_b
        dpos, dang = [], []
        for u in common[both.to_numpy()]:
            Ta = np.asarray(A.at[u, 'est'], float).reshape(4, 4)
            Tb = np.asarray(B.at[u, 'est'], float).reshape(4, 4)
            dpos.append(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
            dang.append(rotation_angle_deg(Ta[:3, :3].T @ Tb[:3, :3]))
        diff = common[(ans_a != ans_b).to_numpy()]
        print(f'{sa} vs {sb}: {len(common)} queries, same status {int((ans_a == ans_b).sum())}, '
              f'answered {int(ans_a.sum())} / {int(ans_b.sum())}, largest difference of both answered '
              f'{max(dpos, default=0):.2e} m, {max(dang, default=0):.2e} deg')
        for u in diff:
            print(f'  differs: {u} set {A.at[u, "set"]} count {A.at[u, "count"]} / {B.at[u, "count"]} '
                  f'n {A.at[u, "n_obj"]} / {B.at[u, "n_obj"]} log10_nfa {A.at[u, "log10_nfa"]:.2f} / '
                  f'{B.at[u, "log10_nfa"]:.2f} tuples {A.at[u, "tuples"]} / {B.at[u, "tuples"]}')


if __name__ == '__main__':
    main()
