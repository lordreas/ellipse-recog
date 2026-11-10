"""Synthetic colored point-map datasets for place recognition."""

from ellipse_recog.config import (
    EllipseMatcherConfig,
    EvaluationConfig,
    IndexConfig,
    MapConfig,
    QueryConfig,
    RecognitionConfig,
)
from ellipse_recog.ellipse_matcher import compute_tuple_hash
from ellipse_recog.evaluation import run_descriptor_evaluation
from ellipse_recog.generation import generate_ground_truth_map
from ellipse_recog.indexing import build_index
from ellipse_recog.queries import generate_query_set
from ellipse_recog.recognition import recognize_query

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
