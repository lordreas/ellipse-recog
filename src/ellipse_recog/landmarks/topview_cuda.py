"""Extractor kind ``topview_cuda``: the corners of ``topview_corners.TopviewCorners`` with the GPU steps of
frontend_cuda.py (input: a levelled cloud)."""
from .frontend_cuda import TopviewCuda

EXTRACTOR = TopviewCuda
