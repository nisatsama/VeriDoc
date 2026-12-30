"""Zero-dependency thread-safe metrics registry with Prometheus 0.0.4 text rendering."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

_DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label_value(v)}"' for k, v in labels)
    return f"{{{inner}}}"


@dataclass(slots=True)
class _HistogramState:
    buckets: tuple[float, ...]
    counts: list[int] = field(init=False)
    total_count: int = 0
    total_sum: float = 0.0

    def __post_init__(self) -> None:
        self.counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        safe_val = max(0.0, float(value))
        self.total_count += 1
        self.total_sum += safe_val
        for idx, bound in enumerate(self.buckets):
            if safe_val <= bound:
                self.counts[idx] += 1


class MetricsRegistry:
    """In-process metrics store for HTTP, retrieval, LLM, upload, and error telemetry."""

    def __init__(self, *, latency_buckets: tuple[float, ...] = _DEFAULT_LATENCY_BUCKETS) -> None:
        self._buckets = latency_buckets
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._counter_help: dict[str, str] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _HistogramState] = {}
        self._histogram_help: dict[str, str] = {}

    def inc(
        self,
        name: str,
        *,
        labels: dict[str, str] | None = None,
        amount: float = 1.0,
        help_text: str = "",
    ) -> None:
        """Increment a monotonic counter metric."""
        label_tuple = tuple(sorted((labels or {}).items()))
        with self._lock:
            if help_text and name not in self._counter_help:
                self._counter_help[name] = help_text
            key = (name, label_tuple)
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def observe(
        self, name: str, value: float, *, labels: dict[str, str] | None = None, help_text: str = ""
    ) -> None:
        """Record an observation in a latency histogram metric."""
        label_tuple = tuple(sorted((labels or {}).items()))
        with self._lock:
            if help_text and name not in self._histogram_help:
                self._histogram_help[name] = help_text
            key = (name, label_tuple)
            state = self._histograms.get(key)
            if state is None:
                state = _HistogramState(buckets=self._buckets)
                self._histograms[key] = state
            state.observe(value)

    def reset(self) -> None:
        """Clear all recorded metrics (used by unit tests)."""
        with self._lock:
            self._counters.clear()
            self._histograms.clear()

    def render_prometheus(self) -> str:
        """Render all registered counters and histograms in Prometheus text format."""
        lines: list[str] = []
        with self._lock:
            counter_names = sorted({name for name, _ in self._counters})
            for name in counter_names:
                help_text = self._counter_help.get(name, f"{name} counter")
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} counter")
                for (m_name, labels), value in sorted(self._counters.items()):
                    if m_name == name:
                        lines.append(f"{name}{_format_labels(labels)} {value:g}")

            hist_names = sorted({name for name, _ in self._histograms})
            for name in hist_names:
                help_text = self._histogram_help.get(name, f"{name} histogram")
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} histogram")
                for (m_name, labels), state in sorted(self._histograms.items()):
                    if m_name != name:
                        continue
                    for bound, count in zip(state.buckets, state.counts, strict=True):
                        b_labels = tuple(sorted((*labels, ("le", f"{bound:g}"))))
                        lines.append(f"{name}_bucket{_format_labels(b_labels)} {count}")
                    inf_labels = tuple(sorted((*labels, ("le", "+Inf"))))
                    lines.append(f"{name}_bucket{_format_labels(inf_labels)} {state.total_count}")
                    lines.append(f"{name}_sum{_format_labels(labels)} {state.total_sum:.6f}")
                    lines.append(f"{name}_count{_format_labels(labels)} {state.total_count}")

        return "\n".join(lines) + ("\n" if lines else "")


metrics = MetricsRegistry()
