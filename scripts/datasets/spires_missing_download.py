"""Download the Oxford Spires sequences of the published benchmark (Table 3 of the dataset paper) that are not
complete on disk, and the TLS maps of the sites that have none on disk. Anonymous (token=False), 2 workers.

  HF_HUB_DISABLE_TELEMETRY=1 python -I spires_missing_download.py <oxford_spires_dir>

Hugging Face repository ``ori-drs/oxford_spires_dataset`` (CC BY-NC-SA 4.0). Same content as the complete
sequence folders of the TLS bench: raw LiDAR clouds, IMU, trajectories (ground truth and SLAM), VILENS poses.
Blenheim Palace and Bodleian Library are LOCKED sites: the files are only downloaded and checksummed here.
Afterwards every file is checked against the SHA-256 of the repository (LFS) or its size.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

SEQS = ['2024-03-14-blenheim-palace-01', '2024-03-14-blenheim-palace-02', '2024-03-14-blenheim-palace-05',
        '2024-03-18-christ-church-01', '2024-05-20-bodleian-library-02']
PATTERNS = [f'sequences/{s}/{p}' for s in SEQS for p in
            ('raw/lidar-clouds.zip', 'raw/imu.csv', 'processed/trajectory/*', 'processed/vilens-slam/slam-poses.csv')]
PATTERNS += ['ground_truth_map/blenheim-palace/merged-cloud-1cm.pcd',
             'ground_truth_map/blenheim-palace/FinalizeReport.pdf',
             'ground_truth_map/bodleian-library/merged-cloud-1cm.e57',
             'ground_truth_map/bodleian-library/FinalizeReport.pdf']
REPO = 'ori-drs/oxford_spires_dataset'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, snapshot_download
    root = Path(sys.argv[1])
    free = shutil.disk_usage(root).free / 1e9
    if free < 130:
        raise SystemExit(f'only {free:.0f} GB free under {root}')
    snapshot_download(REPO, repo_type='dataset', allow_patterns=PATTERNS, local_dir=root, token=False,
                      max_workers=2)
    tree = HfApi().list_repo_tree(REPO, repo_type='dataset', recursive=True, token=False)
    for f in tree:
        if getattr(f, 'size', None) is None or not any(fnmatch(f.path, p) for p in PATTERNS):
            continue
        local = root / f.path
        lfs = getattr(f, 'lfs', None)
        if not local.exists():
            print('MISSING', f.path, flush=True)
            continue
        ok = local.stat().st_size == f.size and (lfs is None or sha256(local) == lfs.sha256)
        print('OK' if ok else 'BAD', f.size, lfs.sha256 if lfs else '-', f.path, flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
