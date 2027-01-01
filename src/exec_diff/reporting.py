"""Human-readable Markdown reporting and A/B directory auto-discovery for `exec_diff`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .adapters.nsys import (
    DEFAULT_NSYS_LIBRARY_FILTER,
    NsysLibraryFilter,
    NsysParseMode,
    _prepare_executions,
)
from .evaluation_report import EvaluationOutcome, EvaluationReport
from .execution_data import EvaluatorSpec, ExecResult, MultiExecution

DEFAULT_METRIC_IDS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
)

_GROUP_A_PATTERN = re.compile(r"^(?:group_)?a[_-]?(?P<idx>\d+)(?=[_.-]|$)", re.IGNORECASE)
_GROUP_B_PATTERN = re.compile(r"^(?:group_)?b[_-]?(?P<idx>\d+)(?=[_.-]|$)", re.IGNORECASE)


def _nsys_priority(lower_name: str) -> int:
    if lower_name.endswith((".sqlite", ".db")):
        return 0
    if lower_name.endswith(".nsys-rep"):
        return 1
    if lower_name.endswith(("_nsys.json", ".nsys.json")):
        return 2
    return 3


def _discover_group_files(
    root: Path,
    *,
    pattern: re.Pattern[str],
) -> tuple[dict[int, Path], dict[int, Path]]:
    """Auto-discover callwatch and nsys files indexed by execution integer."""
    cw_files: dict[int, Path] = {}
    nsys_files: dict[int, Path] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        lower = name.lower()

        m = pattern.match(name)
        if not m:
            continue
        idx = int(m.group("idx"))

        if lower.endswith(("_cw.json", "_callwatch.json", ".callwatch.json")):
            cw_files.setdefault(idx, path)
        elif lower.endswith(
            (".nsys-rep", ".sqlite", ".db", "_nsys.json", ".nsys.json", ".jsonl", ".jsonl.gz")
        ):
            prev = nsys_files.get(idx)
            if prev is None or _nsys_priority(lower) < _nsys_priority(prev.name.lower()):
                nsys_files[idx] = path

    return cw_files, nsys_files


def discover_request_from_dir(
    data_dir: str | Path,
    *,
    metric_ids: tuple[str, ...] = DEFAULT_METRIC_IDS,
    weights: tuple[float, ...] | None = None,
    nsys_mode: NsysParseMode | None = None,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> tuple[MultiExecution[ExecResult], EvaluatorSpec, NsysParseMode]:
    """Load raw `a_i` / `b_i` traces in a directory into prepared `MultiExecution` groups."""
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    a_cw, a_nsys = _discover_group_files(root, pattern=_GROUP_A_PATTERN)
    b_cw, b_nsys = _discover_group_files(root, pattern=_GROUP_B_PATTERN)

    for group_name, cw_files, nsys_files in (
        ("A", a_cw, a_nsys),
        ("B", b_cw, b_nsys),
    ):
        incomplete = sorted(set(cw_files) ^ set(nsys_files))
        if incomplete:
            raise ValueError(
                f"Group {group_name} has incomplete callwatch/nsys execution pairs at indices "
                f"{incomplete}"
            )

    a_indices = sorted(a_cw)
    b_indices = sorted(b_cw)
    if len(a_indices) != len(b_indices):
        raise ValueError(
            f"Group A and B must contain the same number of complete executions, "
            f"got {len(a_indices)} and {len(b_indices)}"
        )
    n = len(a_indices)
    if n < 2:
        raise ValueError(
            f"Need at least N=2 complete executions for both group A "
            f"(indices {a_indices}) and group B (indices {b_indices}) in {root}"
        )

    resolved_mode: NsysParseMode
    if nsys_mode is not None:
        resolved_mode = nsys_mode
    else:
        all_json = all(
            p.name.lower().endswith(".json") for p in (*a_nsys.values(), *b_nsys.values())
        )
        resolved_mode = "raw_threads" if all_json else "canonical_cuda"

    pairs = [(a_cw[i], a_nsys[i]) for i in a_indices] + [(b_cw[i], b_nsys[i]) for i in b_indices]
    execs = _prepare_executions(pairs, resolved_mode, nsys_library_filter)
    a_execs, b_execs = execs[:n], execs[n:]

    resolved_weights = (
        weights if weights is not None else tuple(1.0 / len(metric_ids) for _ in metric_ids)
    )
    spec = EvaluatorSpec(metric_ids=metric_ids, weights=resolved_weights)
    return MultiExecution(a=a_execs, b=b_execs), spec, resolved_mode


def format_report_markdown(
    outcome: EvaluationOutcome,
    *,
    title: str = "ExecDiff Evaluation",
) -> str:
    """Format an `EvaluationOutcome` as a clean, low-density symmetric A/B Markdown report."""
    if not outcome.is_ok or outcome.report is None:
        return f"### {title}\n\n**Status**: `ERROR`\n\n> {outcome.error}\n"

    report: EvaluationReport = outcome.report
    n_execs = len(report.matched_threads.thread_id_matrix.a)
    k_cols = report.matched_threads.num_columns
    pairs_str = ", ".join(
        f"(A{p.first}, B{p.second})" for p in report.matched_executions.assignment.execution_pairs
    )
    totals = report.total_scores

    lines: list[str] = [
        f"### {title}",
        "",
        (
            f"- **Executions**: `N = {n_execs}` (A vs B) | **Threads (K)**: `{k_cols}`"
            f" | **Assignment**: `{pairs_str}`"
        ),
        (
            f"- **A Total**: `{totals.a_total_score:.6f}`"
            f" | **B Total**: `{totals.b_total_score:.6f}`"
            f" | **A/B Total**: `{totals.ab_total_score:.6f}`"
        ),
        "",
        "| Metric | Weight | Tag | A Intrinsic | B Intrinsic | A/B Diff |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]

    for mid, weight in zip(report.spec.metric_ids, report.spec.weights, strict=True):
        m = report.metrics[mid]
        lines.append(
            f"| `{mid}` | {weight:.2f} | `{m.a_value.tag}` "
            f"| {m.a_value.value:.6f} "
            f"| {m.b_value.value:.6f} "
            f"| **{m.ab_value.value:.6f}** |"
        )

    lines.append("")
    return "\n".join(lines)


def write_request_json(
    output_path: str | Path,
    *,
    result: MultiExecution[ExecResult],
    spec: EvaluatorSpec,
    thread_matcher: str | None = None,
    execution_matcher: str | None = None,
) -> Path:
    """Serialize a self-contained prepared `exec-diff` request JSON to disk."""
    payload: dict[str, Any] = {
        "spec": spec.to_dict(),
        "result": result.to_dict(lambda r: r.to_dict()),
    }
    if thread_matcher is not None:
        payload["thread_matcher"] = thread_matcher
    if execution_matcher is not None:
        payload["execution_matcher"] = execution_matcher
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
