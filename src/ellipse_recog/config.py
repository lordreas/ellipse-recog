from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MapConfig:
    """Configuration for a synthetic ground-truth point map."""

    width_m: float = 1000.0
    height_m: float = 1000.0
    rho: float = 1.0
    point_radius_m: float = 0.05
    tile_size_m: float = 50.0
    seed: int = 0

    def validate(self) -> None:
        if self.width_m <= 0:
            raise ValueError("width_m must be positive")
        if self.height_m <= 0:
            raise ValueError("height_m must be positive")
        if self.rho < 0:
            raise ValueError("rho must be non-negative")
        if self.point_radius_m <= 0:
            raise ValueError("point_radius_m must be positive")
        if self.tile_size_m <= 0:
            raise ValueError("tile_size_m must be positive")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryConfig:
    """Configuration for local place-recognition query crops."""

    count: int = 100
    crop_radius_m: float = 5.0
    dropout_fraction: float = 0.1
    position_noise_std_m: float = 0.0
    color_noise_std: float = 0.0
    keep_fully_inside: bool = True
    seed: int = 1

    def validate(self) -> None:
        if self.count < 0:
            raise ValueError("count must be non-negative")
        if self.crop_radius_m <= 0:
            raise ValueError("crop_radius_m must be positive")
        if not 0.0 <= self.dropout_fraction <= 1.0:
            raise ValueError("dropout_fraction must be between 0 and 1")
        if self.position_noise_std_m < 0:
            raise ValueError("position_noise_std_m must be non-negative")
        if self.color_noise_std < 0:
            raise ValueError("color_noise_std must be non-negative")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EllipseMatcherConfig:
    """Options specific to quintuple ellipse hashing."""

    scale_invariant: bool = False

    @property
    def hash_dimensions(self) -> list[str]:
        if self.scale_invariant:
            return [
                "log_axis_ratio",
                "arc_fraction_0",
                "arc_fraction_1",
                "arc_fraction_2",
                "arc_fraction_3",
                "arc_fraction_4",
            ]
        return [
            "focal_distance_m",
            "log_axis_ratio",
            "arc_fraction_0",
            "arc_fraction_1",
            "arc_fraction_2",
            "arc_fraction_3",
            "arc_fraction_4",
        ]

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["hash_dimensions"] = self.hash_dimensions
        return payload


@dataclass(frozen=True)
class IndexConfig:
    """Configuration for sampling map tuples and writing a KD-searchable index."""

    hash_kind: str = "ellipse5"
    gamma: float = 1.0
    min_tuple_span_m: float = 1.0
    max_tuple_span_m: float = 8.0
    seed: int = 2
    ensure_coverage: bool = True
    max_sample_attempts: int = 100
    max_sampling_rounds: int = 5
    ellipse: EllipseMatcherConfig = field(default_factory=EllipseMatcherConfig)

    def validate(self) -> None:
        if self.hash_kind not in {"ellipse5", "quad4"}:
            raise ValueError("hash_kind must be 'ellipse5' or 'quad4'")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
        if self.ensure_coverage and self.gamma < 1:
            raise ValueError("gamma must be at least 1 when ensure_coverage is enabled")
        if self.min_tuple_span_m <= 0:
            raise ValueError("min_tuple_span_m must be positive")
        if self.max_tuple_span_m <= self.min_tuple_span_m:
            raise ValueError("max_tuple_span_m must be greater than min_tuple_span_m")
        if self.max_sample_attempts <= 0:
            raise ValueError("max_sample_attempts must be positive")
        if self.max_sampling_rounds <= 0:
            raise ValueError("max_sampling_rounds must be positive")

    @property
    def tuple_size(self) -> int:
        return 5 if self.hash_kind == "ellipse5" else 4

    @property
    def hash_dimensions(self) -> list[str]:
        if self.hash_kind == "ellipse5":
            return self.ellipse.hash_dimensions
        return ["x_c", "y_c", "x_d", "y_d"]

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tuple_size"] = self.tuple_size
        payload["hash_dimensions"] = self.hash_dimensions
        return payload


@dataclass(frozen=True)
class RecognitionConfig:
    """Configuration for tuple lookup, Procrustes alignment, and consensus scoring."""

    hash_kind: str = "ellipse5"
    scale_invariant: bool = False
    transform_model: str = "se2"
    min_tuple_span_m: float = 1.0
    max_tuple_span_m: float = 8.0
    query_tuple_samples: int = 200
    index_neighbors: int = 5
    ransac_inlier_threshold_m: float = 0.25
    success_inlier_fraction: float = 0.25
    seed: int = 3

    def validate(self) -> None:
        if self.hash_kind not in {"ellipse5", "quad4"}:
            raise ValueError("hash_kind must be 'ellipse5' or 'quad4'")
        if self.transform_model not in {"se2", "sim2"}:
            raise ValueError("transform_model must be 'se2' or 'sim2'")
        if self.hash_kind == "ellipse5" and self.transform_model == "sim2" and not self.scale_invariant:
            raise ValueError("Sim2 is only valid for ellipse5 when scale_invariant=True")
        if self.min_tuple_span_m <= 0:
            raise ValueError("min_tuple_span_m must be positive")
        if self.max_tuple_span_m <= self.min_tuple_span_m:
            raise ValueError("max_tuple_span_m must be greater than min_tuple_span_m")
        if self.query_tuple_samples <= 0:
            raise ValueError("query_tuple_samples must be positive")
        if self.index_neighbors <= 0:
            raise ValueError("index_neighbors must be positive")
        if self.ransac_inlier_threshold_m <= 0:
            raise ValueError("ransac_inlier_threshold_m must be positive")
        if not 0.0 <= self.success_inlier_fraction <= 1.0:
            raise ValueError("success_inlier_fraction must be between 0 and 1")

    @property
    def tuple_size(self) -> int:
        return 5 if self.hash_kind == "ellipse5" else 4

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tuple_size"] = self.tuple_size
        return payload


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for comparing descriptor families across a query set."""

    query_count: int = 100
    crop_radius_m: float = 5.0
    dropout_fraction: float = 0.1
    position_noise_std_m: float = 0.0
    color_noise_std: float = 0.0
    keep_fully_inside: bool = True
    ellipse_gamma: float = 5.0
    quad_gamma: float = 5.0
    min_tuple_span_m: float = 1.0
    max_tuple_span_m: float = 8.0
    max_sample_attempts: int = 100
    max_sampling_rounds: int = 5
    query_tuple_samples: int = 500
    index_neighbors: int = 20
    ransac_inlier_threshold_m: float = 0.25
    success_inlier_fraction: float = 0.25
    success_translation_error_m: float = 1.0
    success_rotation_error_deg: float = 10.0
    ellipse_scale_invariant: bool = False
    ellipse_transform_model: str = "se2"
    quad_transform_model: str = "se2"
    show_progress: bool = True
    seed: int = 10

    def validate(self) -> None:
        if self.query_count <= 0:
            raise ValueError("query_count must be positive")
        QueryConfig(
            count=self.query_count,
            crop_radius_m=self.crop_radius_m,
            dropout_fraction=self.dropout_fraction,
            position_noise_std_m=self.position_noise_std_m,
            color_noise_std=self.color_noise_std,
            keep_fully_inside=self.keep_fully_inside,
            seed=self.seed,
        ).validate()
        if self.ellipse_gamma <= 0:
            raise ValueError("ellipse_gamma must be positive")
        if self.quad_gamma <= 0:
            raise ValueError("quad_gamma must be positive")
        if self.min_tuple_span_m <= 0:
            raise ValueError("min_tuple_span_m must be positive")
        if self.max_tuple_span_m <= self.min_tuple_span_m:
            raise ValueError("max_tuple_span_m must be greater than min_tuple_span_m")
        if self.max_sample_attempts <= 0:
            raise ValueError("max_sample_attempts must be positive")
        if self.max_sampling_rounds <= 0:
            raise ValueError("max_sampling_rounds must be positive")
        if self.query_tuple_samples <= 0:
            raise ValueError("query_tuple_samples must be positive")
        if self.index_neighbors <= 0:
            raise ValueError("index_neighbors must be positive")
        if self.ransac_inlier_threshold_m <= 0:
            raise ValueError("ransac_inlier_threshold_m must be positive")
        if not 0.0 <= self.success_inlier_fraction <= 1.0:
            raise ValueError("success_inlier_fraction must be between 0 and 1")
        if self.success_translation_error_m <= 0:
            raise ValueError("success_translation_error_m must be positive")
        if self.success_rotation_error_deg <= 0:
            raise ValueError("success_rotation_error_deg must be positive")
        if self.ellipse_transform_model not in {"se2", "sim2"}:
            raise ValueError("ellipse_transform_model must be 'se2' or 'sim2'")
        if self.quad_transform_model not in {"se2", "sim2"}:
            raise ValueError("quad_transform_model must be 'se2' or 'sim2'")
        if self.ellipse_transform_model == "sim2" and not self.ellipse_scale_invariant:
            raise ValueError("ellipse Sim2 evaluation requires ellipse_scale_invariant=True")

    def query_config(self) -> QueryConfig:
        return QueryConfig(
            count=self.query_count,
            crop_radius_m=self.crop_radius_m,
            dropout_fraction=self.dropout_fraction,
            position_noise_std_m=self.position_noise_std_m,
            color_noise_std=self.color_noise_std,
            keep_fully_inside=self.keep_fully_inside,
            seed=self.seed,
        )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)
