"""Extractor kind ``objects_cuda``: the objects of ``objects.Objects`` on the GPU with CuPy only (frontend_cuda.py)."""
from .frontend_cuda import ObjectsCuda

EXTRACTOR = ObjectsCuda
