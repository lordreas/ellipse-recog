"""One colour per role for every demo, in the rerun player and in the static figures.

The rerun colours are those of the Boreas viewer ``viz/play.py``. The figure colours are the
colour-blind-safe Okabe-Ito colours of the same hues; a second cue (marker shape) separates matched
from unmatched landmarks in the figures.
"""
from __future__ import annotations

# rerun (RGB 0-255), as in viz/play.py
RR = dict(
    map=(150, 150, 150),        # map landmarks
    matched=(40, 220, 40),      # query landmarks with a match
    unmatched=(230, 50, 50),    # query landmarks without a match
    estimate=(255, 150, 30),    # estimated pose, query placed by the estimate
    truth=(70, 130, 255),       # true pose, query placed by the truth
    trajectory=(90, 90, 220),   # map trajectory
    tuple=(255, 220, 0),        # winning tuple
    vote=(120, 120, 120),       # votes outside every group
)

# figures (matplotlib), Okabe-Ito
MPL = dict(
    map='#8c8c8c',
    matched='#009E73',
    unmatched='#D55E00',
    estimate='#E69F00',
    truth='#0072B2',
    trajectory='#56B4E9',
    vote='#bdbdbd',
    found='#009E73',
    wrong='#D55E00',
    none='#d9d9d9',
    text='#222222',
)

# groups of votes: the group of the answer takes the estimate colour; the others these, in order
GROUP_RR = [(204, 121, 167), (86, 180, 233), (240, 228, 66), (0, 158, 115), (160, 100, 220), (170, 120, 50),
            (110, 200, 200), (230, 170, 200), (120, 160, 90), (200, 200, 120)]
GROUP_MPL = ['#CC79A7', '#56B4E9', '#F0E442', '#7A4FB5', '#A6761D', '#66C2A5', '#E7A6C8', '#7F9F5A', '#C8C878',
             '#5C5C5C']

ROLE_LABEL = dict(map='map landmarks', matched='query, matched', unmatched='query, not matched',
                  estimate='estimate', truth='ground truth', vote='votes outside groups')

# fallback titles: the modality only; the dataset name comes from the demo (``demo.json`` or the map file)
MODALITY = dict(boreas='LiDAR objects', euroc='Visual-inertial landmarks', vigor='Satellite images',
                floorplan='Floor plans', forest='Forest (trees)')


def rgba(c, a=255):
    return (*c[:3], a)


def group_rr(g: int, answer: int | None):
    if answer is not None and g == answer:
        return RR['estimate']
    k = g if answer is None or g < answer else g - 1
    return GROUP_RR[k % len(GROUP_RR)]


def group_mpl(g: int, answer: int | None):
    if answer is not None and g == answer:
        return MPL['estimate']
    k = g if answer is None or g < answer else g - 1
    return GROUP_MPL[k % len(GROUP_MPL)]
