"""Cooperative wall-clock budgets; late answers never count as on-time."""
from dataclasses import dataclass, field
from time import perf_counter
import math


@dataclass
class ComputeBudget:
    seconds: float | None = None
    started: float = field(default_factory=perf_counter)

    def __post_init__(self):
        if self.seconds is not None and (not math.isfinite(self.seconds) or self.seconds < 0):
            raise ValueError("time budget must be finite and nonnegative")

    @property
    def elapsed(self):
        return perf_counter() - self.started

    @property
    def expired(self):
        return self.seconds is not None and self.elapsed >= self.seconds

    @property
    def overrun(self):
        return 0.0 if self.seconds is None else max(0.0, self.elapsed - self.seconds)
