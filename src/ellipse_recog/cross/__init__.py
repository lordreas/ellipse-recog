"""Cross-dataset localisation (docs/cross_dataset.md): one joint map of several LiDAR datasets.

- :mod:`.data`: the datasets on disk as (map workdir, query pack); one landmark extractor with one set of values
  (today's ``objects`` with the frozen Boreas values) for every dataset;
- :mod:`.joint`: the joint map builder (every dataset moved by a fixed yaw and offset to its own place in one frame)
  and the region lookup that names the dataset of an answer from its position (evaluation only).

No dataset label reaches a method: a query is its landmarks only, and the map is one landmark map.
"""
