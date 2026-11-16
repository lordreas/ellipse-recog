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
# Hold-out sessions (added 2026-11-11): never used for any design or parameter choice; frozen configurations only.
HOLDOUT = ('boreas-2021-02-02-14-07', 'boreas-2021-08-05-13-34', 'boreas-2021-11-23-14-27')
# Boreas Road Trip, freeway route (added 2026-11-16; arXiv 2602.16870): about 57 km one way between the
# north end and Glen Shields, same ENU frame as the sequences above. Southbound twice, northbound once.
FREEWAY_MAP = 'boreas-2025-07-18-16-24'        # southbound, first drive (map, as in the paper's benchmark)
FREEWAY_SAME = 'boreas-2025-08-13-11-52'       # southbound
FREEWAY_OPPOSITE = 'boreas-2025-08-13-07-54'   # northbound
FREEWAY = (FREEWAY_MAP, FREEWAY_SAME, FREEWAY_OPPOSITE)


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
