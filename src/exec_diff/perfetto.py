"""Dual-track Perfetto Chrome-Trace exporter for symmetric A vs B visual inspection.

Generates `.json.gz` files directly openable at https://ui.perfetto.dev showing aligned
Execution A and Execution B canonical CUDA Runtime API timelines (full span or zoom window).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters.nsys import (
    DEFAULT_NSYS_LIBRARY_FILTER,
    NsysLibraryFilter,
    _CanonicalTrace,
    _common_libraries,
    _read_canonical_trace,
)


@dataclass(frozen=True)
class PerfettoExportSummary:
    """Summary metadata for an exported Perfetto dual-track trace."""

    output_path: str
    a_events: int
    b_events: int
    a_span_ms: float
    b_span_ms: float
    zoom_start_idx: int | None = None
    zoom_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "a_events": self.a_events,
            "b_events": self.b_events,
            "a_span_ms": round(self.a_span_ms, 3),
            "b_span_ms": round(self.b_span_ms, 3),
            "zoom_start_idx": self.zoom_start_idx,
            "zoom_count": self.zoom_count,
        }


def _relative_events(trace: _CanonicalTrace, libraries: set[str]) -> list[tuple[float, float, str]]:
    events = trace.selected(libraries)
    if not events:
        return []
    t0 = events[0][0]
    return [((st - t0) / 1000.0, dur / 1000.0, name) for st, dur, _tid, name in events]


def export_perfetto_comparison(
    trace_a_path: str | Path,
    trace_b_path: str | Path,
    output_path: str | Path,
    *,
    label_a: str = "Execution A",
    label_b: str = "Execution B",
    zoom_start_idx: int | None = None,
    zoom_count: int | None = None,
    min_visual_dur_us: float = 20.0,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> PerfettoExportSummary:
    """Export paired A and B traces into a dual-track Perfetto `.json.gz`."""
    if (zoom_start_idx is None) != (zoom_count is None):
        raise ValueError("zoom_start_idx and zoom_count must be provided together")
    if zoom_start_idx is not None:
        if (
            not isinstance(zoom_start_idx, int)
            or isinstance(zoom_start_idx, bool)
            or zoom_start_idx < 0
        ):
            raise ValueError("zoom_start_idx must be a non-negative integer")
        if not isinstance(zoom_count, int) or isinstance(zoom_count, bool) or zoom_count <= 0:
            raise ValueError("zoom_count must be a positive integer")

    a = _read_canonical_trace(Path(trace_a_path), nsys_library_filter)
    b = _read_canonical_trace(Path(trace_b_path), nsys_library_filter)
    common = _common_libraries([a, b]) if nsys_library_filter == "on" else set()
    ev_a = _relative_events(a, common)
    ev_b = _relative_events(b, common)

    if zoom_start_idx is not None and zoom_count is not None:
        end_idx = zoom_start_idx + zoom_count
        ev_a = ev_a[zoom_start_idx:end_idx]
        ev_b = ev_b[zoom_start_idx:end_idx]
        if ev_a:
            t0_a = ev_a[0][0]
            ev_a = [(t - t0_a, d, n) for t, d, n in ev_a]
        if ev_b:
            t0_b = ev_b[0][0]
            ev_b = [(t - t0_b, d, n) for t, d, n in ev_b]

    trace_events: list[dict[str, Any]] = [
        {"ph": "M", "pid": 1, "tid": 10, "name": "process_name", "args": {"name": label_a}},
        {
            "ph": "M",
            "pid": 1,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(ev_a):,} calls)"},
        },
        {"ph": "M", "pid": 2, "tid": 10, "name": "process_name", "args": {"name": label_b}},
        {
            "ph": "M",
            "pid": 2,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(ev_b):,} calls)"},
        },
    ]

    for pid, seq in ((1, ev_a), (2, ev_b)):
        for ts_us, dur_us, name in seq:
            trace_events.append(
                {
                    "ph": "X",
                    "pid": pid,
                    "tid": 10,
                    "ts": round(ts_us, 1),
                    "dur": round(max(dur_us, min_visual_dur_us), 1),
                    "name": name,
                    "cat": "cuda_runtime",
                }
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"traceEvents": trace_events}, separators=(",", ":")).encode("utf-8")
    if out.name.lower().endswith(".gz"):
        with gzip.open(out, "wb") as gz:
            gz.write(payload)
    else:
        out.write_bytes(payload)

    a_span_ms = (ev_a[-1][0] / 1000.0) if ev_a else 0.0
    b_span_ms = (ev_b[-1][0] / 1000.0) if ev_b else 0.0
    return PerfettoExportSummary(
        output_path=str(out),
        a_events=len(ev_a),
        b_events=len(ev_b),
        a_span_ms=a_span_ms,
        b_span_ms=b_span_ms,
        zoom_start_idx=zoom_start_idx,
        zoom_count=zoom_count,
    )
