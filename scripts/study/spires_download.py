"""Download of the Oxford Spires files used by docs/extractor_planes.md (anonymous; no token is sent).

  env -u PYTHONPATH uv run python scripts/study/spires_download.py <main checkout>/data/datasets/oxford_spires

Hugging Face repository ``ori-drs/oxford_spires_dataset`` (licence CC BY-NC-SA 4.0), selected by file patterns
as the dataset's own ``scripts/dataset_download.py`` does: calibration, the ground-truth trajectories of every
sequence (to choose a pair), and for Christ Church 02 and 03 the raw LiDAR clouds, the IMU and the trajectories.
No camera images, no ROS bags. About 7.6 GB. Check the free disk space first.
"""
from __future__ import annotations

import shutil
import sys

PATTERNS = [
    'README.md', 'LICENSE.md', 'CHANGELOG.md', 'calibration/*.yaml', 'calibration/*.md', 'calibration/*.txt',
    'sequences/*/processed/trajectory/gt-tum.txt',
    'sequences/2024-03-18-christ-church-0[23]/processed/trajectory/*',
    'sequences/2024-03-18-christ-church-0[23]/processed/vilens-slam/slam-poses.csv',
    'sequences/2024-03-18-christ-church-0[23]/raw/imu.csv',
    'sequences/2024-03-18-christ-church-0[23]/raw/lidar-clouds.zip',
]


def main():
    from huggingface_hub import snapshot_download
    root = sys.argv[1]
    free = shutil.disk_usage(root).free / 1e9
    if free < 30:
        raise SystemExit(f'only {free:.0f} GB free under {root}')
    snapshot_download('ori-drs/oxford_spires_dataset', repo_type='dataset', allow_patterns=PATTERNS,
                      local_dir=root, token=False, max_workers=4)


if __name__ == '__main__':
    main()
