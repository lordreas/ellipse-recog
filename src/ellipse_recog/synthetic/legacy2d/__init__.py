"""Synthetic colored point-map datasets for place recognition."""

from ellipse_recog.synthetic.legacy2d.config import (
    EllipseMatcherConfig,
    EvaluationConfig,
    IndexConfig,
    MapConfig,
    QueryConfig,
    RecognitionConfig,
)
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import compute_tuple_hash
from ellipse_recog.synthetic.legacy2d.evaluation import run_descriptor_evaluation
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.indexing import build_index
from ellipse_recog.synthetic.legacy2d.queries import generate_query_set
from ellipse_recog.synthetic.legacy2d.recognition import recognize_query

__all__ = [
    "EllipseMatcherConfig",
    "EvaluationConfig",
    "IndexConfig",
    "MapConfig",
    "QueryConfig",
    "RecognitionConfig",
    "build_index",
    "compute_tuple_hash",
    "generate_ground_truth_map",
    "generate_query_set",
    "recognize_query",
    "run_descriptor_evaluation",
]
