"""Submaps of several LiDAR scans for the query and for the map (scale plan S6 C and decision D4).

A **query submap** is the set of scans over a travel distance ``length`` before the query scan, at least
``spacing`` metres apart, expressed in the query frame (the frame of the last scan at its reference time, the
paired camera time, as ``Sequence.deskewed_scan``). The answer of a method is then the pose of the last scan.
A **map submap** (window) is the set of map keyframes over ``length`` metres of the map drive, one window
every ``length / 2`` metres (half overlap), expressed in the frame of the keyframe nearest the window centre.

Undistortion. Every scan is motion-compensated to the middle of its sweep (point time 0 of the scan clock)
with the body rate of the motion source, then moved with the relative pose of that source into the query
frame; the last step from the query scan's time 0 to the query reference time uses the query scan's body rate
(so the last scan of an oracle submap equals the runner's query frame exactly; ``tests/test_submap.py``).

Motion sources (:mod:`.motion`):

- ``oracle``: relative poses and body rates of ``applanix/lidar_poses.csv``. **Oracle odometry**: ground
  truth is used only for the motion inside the submap, never for the place.
- ``odometry``: a scan-to-local-map ICP odometry (:mod:`.odometry`, ``small_gicp``) that sees no pose file;
  its own velocity estimate also de-skews the scans.

Two forms (:mod:`.build`):

- ``points`` (form i): accumulate the de-skewed points, extract objects once;
- ``objects`` (form ii): extract objects per scan, move the centroids, merge them as the map does
  (``landmarks.map.merge``: merge radius, an object must be seen in ``min_obs`` scans of the submap).

The map side uses the map keyframes (2 m apart on Glen Shields, about 2.6 m on the freeway, the only scans
on disk there) and the map poses (the map builder may read ground truth).
"""
from .build import MapWindows, QuerySubmap, SubmapSpec, select_scans  # noqa: F401
from .motion import OracleMotion, rate_transform  # noqa: F401
