"""Locations of the dataset and of the working directory.

``BOREAS_ROOT`` holds the sequences exactly as laid out in the public bucket;
``WORK_ROOT`` holds everything this project derives from them (caches, maps,
runs, model weights). Both default to folders under ``data/`` in the repository.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

MAP_SEQUENCE = 'boreas-2020-11-26-13-58'
SAME_SEASON = 'boreas-2020-12-01-13-26'
SNOW = 'boreas-2021-01-26-11-22'
RAIN = 'boreas-2021-04-29-15-55'
SUMMER = 'boreas-2021-07-20-17-33'
NIGHT = 'boreas-2021-09-14-20-00'
OFF_ROUTE = 'boreas-2022-08-05-15-01'
CONDITIONS = (SNOW, RAIN, SUMMER, NIGHT)
PLANNED = (MAP_SEQUENCE, SAME_SEASON, SNOW, RAIN, SUMMER, NIGHT, OFF_ROUTE)


def boreas_root() -> Path:
    return Path(os.environ.get('BOREAS_ROOT', REPO / 'data' / 'boreas'))


def work_root() -> Path:
    return Path(os.environ.get('WORK_ROOT', REPO / 'data' / 'work'))


def sequence_dir(sequence: str, root: Path | None = None) -> Path:
    return (root or boreas_root()) / sequence


def allow_incomplete() -> bool:
    """Development switch: use sequences whose download has not finished.

    Runs made with it set are marked in their manifest and must not be reported.
    """
    return os.environ.get('BOREAS_ALLOW_INCOMPLETE', '') == '1'
