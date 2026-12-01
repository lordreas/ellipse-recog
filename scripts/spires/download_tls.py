"""Download of the Oxford Spires files of the TLS bench (docs/spires_tls_bench.md); anonymous, no token is sent.

  env -u PYTHONPATH HF_HUB_DISABLE_TELEMETRY=1 uv run python scripts/spires/download_tls.py <main checkout>/data/datasets/oxford_spires

Hugging Face repository ``ori-drs/oxford_spires_dataset`` (licence CC BY-NC-SA 4.0). Development sites only:
Christ Church, Keble College, Observatory Quarter. The sites Blenheim Palace, Bodleian Library and New College are
LOCKED: no pattern names them. Files: the terrestrial laser scanner (TLS) cloud of each site (merged, 1 cm) and its
registration report; the raw LiDAR clouds and the IMU of every development sequence with ground truth that is not
on disk yet. No images, no ROS bags. About 28.5 GB. Resumable: a second call fetches only what is missing.
The Christ Church TLS cloud comes first (the bench starts on it).
"""
from __future__ import annotations

import shutil
import sys

STAGES = [
    ['ground_truth_map/christ-church/merged-cloud-1cm.pcd',
     'ground_truth_map/christ-church/FinalizeReport.pdf',
     'ground_truth_map/keble-college/FinalizeReport.pdf',
     'ground_truth_map/observatory-quarter/FinalizeReport.pdf'],
    ['sequences/2024-03-20-christ-church-05/raw/lidar-clouds.zip',
     'sequences/2024-03-20-christ-church-05/raw/imu.csv',
     'ground_truth_map/keble-college/merged-cloud-1cm.pcd',
     'ground_truth_map/observatory-quarter/merged-clouds-1cm-no-colour.pcd'],
    ['sequences/2024-03-12-keble-college-0[2345]/raw/lidar-clouds.zip',
     'sequences/2024-03-12-keble-college-0[2345]/raw/imu.csv',
     'sequences/2024-03-13-observatory-quarter-0[12]/raw/lidar-clouds.zip',
     'sequences/2024-03-13-observatory-quarter-0[12]/raw/imu.csv'],
]
LOCKED = ('blenheim', 'bodleian', 'new-college')


def main():
    from huggingface_hub import snapshot_download
    root = sys.argv[1]
    free = shutil.disk_usage(root).free / 1e9
    if free < 60:
        raise SystemExit(f'only {free:.0f} GB free under {root}')
    for pats in STAGES:
        assert not any(k in p for p in pats for k in LOCKED)
        print('stage', pats, flush=True)
        snapshot_download('ori-drs/oxford_spires_dataset', repo_type='dataset', allow_patterns=pats,
                          local_dir=root, token=False, max_workers=2)
    print('done', flush=True)


if __name__ == '__main__':
    main()
