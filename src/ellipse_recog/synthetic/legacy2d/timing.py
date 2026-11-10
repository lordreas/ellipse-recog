from __future__ import annotations

import contextlib
import contextvars
import statistics
import time
from dataclasses import dataclass, field
from typing import Iterator


_CURRENT_PROFILER: contextvars.ContextVar[TimingProfiler | None] = contextvars.ContextVar(
    "ellipse_recog_timing_profiler",
    default=None,
)


@dataclass
class TimingNode:
    """Aggregated timing samples for one named node in a timing tree."""

    name: str
    samples_s: list[float] = field(default_factory=list)
    children: dict[str, TimingNode] = field(default_factory=dict)

    def child(self, name: str) -> TimingNode:
        if name not in self.children:
            self.children[name] = TimingNode(name)
        return self.children[name]


class TimingProfiler:
    """Small hierarchical profiler for CLI-visible runtime summaries."""

    def __init__(self, root_name: str) -> None:
        self.root = TimingNode(root_name)
        self._stack = [self.root]
        self._token: contextvars.Token[TimingProfiler | None] | None = None

    def __enter__(self) -> TimingProfiler:
        self._token = _CURRENT_PROFILER.set(self)
        self._root_start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.root.samples_s.append(time.perf_counter() - self._root_start)
        if self._token is not None:
            _CURRENT_PROFILER.reset(self._token)

    @contextlib.contextmanager
    def time(self, name: str) -> Iterator[None]:
        node = self._stack[-1].child(name)
        self._stack.append(node)
        start = time.perf_counter()
        try:
            yield
        finally:
            node.samples_s.append(time.perf_counter() - start)
            self._stack.pop()

    def format(self, *, title: str = "Timings") -> str:
        lines = [title, "section                                   calls      mean    median       std       min       max     total"]
        lines.extend(self._format_node(self.root, prefix="1", depth=0))
        return "\n".join(lines)

    def _format_node(self, node: TimingNode, *, prefix: str, depth: int) -> list[str]:
        lines = [_format_stats_line(prefix, node, depth)]
        for index, child in enumerate(node.children.values(), start=1):
            lines.extend(self._format_node(child, prefix=f"{prefix}.{index}", depth=depth + 1))
        return lines


@contextlib.contextmanager
def timed(name: str) -> Iterator[None]:
    """Time a block when a CLI profiler is active; otherwise do nothing."""

    profiler = _CURRENT_PROFILER.get()
    if profiler is None:
        yield
    else:
        with profiler.time(name):
            yield


def _format_stats_line(prefix: str, node: TimingNode, depth: int) -> str:
    samples = node.samples_s
    count = len(samples)
    total = sum(samples)
    mean = total / count if count else 0.0
    median = statistics.median(samples) if count else 0.0
    std = statistics.pstdev(samples) if count > 1 else 0.0
    minimum = min(samples) if count else 0.0
    maximum = max(samples) if count else 0.0
    label = f"{prefix} {'  ' * depth}{node.name}"
    return (
        f"{label:<40} {count:>5d} "
        f"{_format_duration(mean):>9} {_format_duration(median):>9} {_format_duration(std):>9} "
        f"{_format_duration(minimum):>9} {_format_duration(maximum):>9} {_format_duration(total):>9}"
    )


def _format_duration(seconds: float) -> str:
    if seconds < 1e-6:
        return f"{seconds * 1e9:.1f}ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f}us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f}ms"
    return f"{seconds:.3f}s"
