"""Thread-aware NSYS timeline parser and `NsysData` preparation adapter.

Partitions events strictly by `(pid, tid)` (`NsysRowId.thread_id(pid, tid)`), never merging
unrelated threads. Supports `.json` (prepared `NsysData` or `nsys-timeline/1`), `.jsonl(.gz)`
(structured CUDA runtime traces), `.sqlite`, and `.nsys-rep` (auto-exported via `nsys`).
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import warnings
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..execution_data import (
    CallwatchData,
    CallwatchThreadData,
    ExecResult,
    NsysData,
    NsysRowId,
    ThreadId,
    is_strict_int,
    parse_thread_id,
)
from .callwatch import ParsedCallwatchReport, parse_callwatch_report

NsysParseMode = Literal["raw_threads", "canonical_cuda"]
VALID_NSYS_PARSE_MODES: frozenset[str] = frozenset({"raw_threads", "canonical_cuda"})

NsysLibraryFilter = Literal["off", "on", "legacy"]
DEFAULT_NSYS_LIBRARY_FILTER: NsysLibraryFilter = "off"
_LIBRARY_PREFIXES = ("cublas", "cudnn", "nccl")


def _check_library_filter(policy: NsysLibraryFilter) -> None:
    if policy not in ("off", "on", "legacy"):
        raise ValueError(f"Unsupported nsys library filter {policy!r} (expected off, on, legacy)")


_CUDA_VER_SUFFIX = re.compile(r"_v\d+$")

CANONICAL_CUDA_RUNTIME_APIS: frozenset[str] = frozenset(
    {
        "cudaMalloc",
        "cudaFree",
        "cudaMemcpyAsync",
        "cudaMemcpy",
        "cudaMemsetAsync",
        "cudaMemset",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
    }
)


def canonicalize_cuda_api_name(raw_name: str) -> str:
    """Normalize CUPTI/nsys versioned runtime API names (`cudaMalloc_v3020` -> `cudaMalloc`)."""
    name = _CUDA_VER_SUFFIX.sub("", raw_name.strip())
    if name in ("cudaLaunchKernelExC", "cudaLaunchKernelEx", "cuLaunchKernel", "cuLaunchKernelEx"):
        return "cudaLaunchKernel"
    if name == "cudaMemcpyAsync_ptsz":
        return "cudaMemcpyAsync"
    if name == "cudaMemsetAsync_ptsz":
        return "cudaMemsetAsync"
    if name == "cudaStreamSynchronize_ptsz":
        return "cudaStreamSynchronize"
    if name in (
        "cudaEventRecord_ptsz",
        "cudaEventRecordWithFlags",
        "cudaEventRecordWithFlags_ptsz",
    ):
        return "cudaEventRecord"
    if name == "cudaStreamWaitEvent_ptsz":
        return "cudaStreamWaitEvent"
    if name in ("cublasLtTSTMatmul", "cublasLtSSSMatmul", "cublasLtMatmul", "cublasGemmEx"):
        return "cublasLtMatmul"
    return name


def export_nsys_rep_to_sqlite(
    rep_path: str | Path,
    *,
    output_sqlite: str | Path | None = None,
) -> Path:
    """Export an `.nsys-rep` capture to SQLite via `nsys export --type=sqlite`."""
    src = Path(rep_path)
    if not src.is_file():
        raise FileNotFoundError(f"nsys report file not found: {src}")

    if output_sqlite is not None:
        dst = Path(output_sqlite)
    else:
        sibling = src.with_suffix(".sqlite")
        if sibling.is_file() and sibling.stat().st_mtime >= src.stat().st_mtime:
            return sibling
        dst = sibling

    nsys_bin = shutil.which("nsys")
    if nsys_bin is None:
        raise RuntimeError(
            f"Cannot parse {src.name}: `nsys` CLI is not installed in PATH. "
            "Export externally with `nsys export --type=sqlite` and pass the `.sqlite` path."
        )

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        probe = dst.parent / f".{src.stem}.write_check"
        probe.touch()
        probe.unlink(missing_ok=True)
    except OSError:
        tmp_dir = Path(tempfile.mkdtemp(prefix="exec_diff_nsys_"))
        dst = tmp_dir / f"{src.stem}.sqlite"

    cmd = [
        nsys_bin,
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        "-o",
        str(dst),
        str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dst.is_file():
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"`nsys export --type=sqlite` failed for {src} (rc={proc.returncode}): {err_msg}"
        )
    return dst


@dataclass(frozen=True)
class NsysThreadTimelines:
    """Per-thread ordered event sequences extracted from a JSON, JSONL, or SQLite trace."""

    source: str
    threads: dict[str, tuple[str, ...]]
    thread_ids: dict[ThreadId, tuple[str, ...]] | None = None
    raw_rows: dict[int, tuple[str, ...]] | None = None

    def select_thread(self, thread_name: str | None = None) -> tuple[str, ...]:
        """Select one logical thread's event sequence without merging unrelated threads."""
        if thread_name is not None:
            if thread_name not in self.threads:
                available = sorted(self.threads.keys())
                raise ValueError(
                    f"Requested nsys thread {thread_name!r} not found; "
                    f"available threads: {available}"
                )
            return self.threads[thread_name]

        if "execute" in self.threads:
            return self.threads["execute"]
        if len(self.threads) == 1:
            return next(iter(self.threads.values()))
        available = sorted(self.threads.keys())
        raise ValueError(
            "Multiple nsys threads present without an explicit thread_name selector "
            f"(refusing to merge unrelated threads): {available}"
        )

    def to_nsys_data(self) -> NsysData:
        """Convert to prepared `NsysData` preserving physical `(pid, tid)` and raw rows."""
        rows: dict[NsysRowId, tuple[str, ...]] = {}
        if self.thread_ids is not None:
            for tid, seq in self.thread_ids.items():
                rows[NsysRowId.from_thread_id(tid)] = seq
        else:
            for idx, name in enumerate(sorted(self.threads)):
                try:
                    tid = parse_thread_id(name)
                except ValueError:
                    tid = (0, idx)
                rows[NsysRowId.from_thread_id(tid)] = self.threads[name]
        if self.raw_rows:
            for uid, seq in self.raw_rows.items():
                rows[NsysRowId.raw_row_uid(uid)] = seq
        return NsysData(row2timeline_data=rows)


def parse_nsys_timeline_json(file_path: str | Path) -> NsysThreadTimelines:
    """Parse a normalized `nsys-timeline/1` or prepared `NsysData` JSON file."""
    path = Path(file_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"nsys JSON {path} must be an object")

    if "row2timeline_data" in raw:
        ndata = NsysData.from_dict(raw)
        tids = ndata.thread_timelines()
        raw_rows = {
            int(rid.value): seq
            for rid, seq in ndata.row2timeline_data.items()
            if rid.tag == "raw_row_uid" and isinstance(rid.value, int)
        }
        named = {f"{pid}:{tid}": seq for (pid, tid), seq in sorted(tids.items())}
        return NsysThreadTimelines(
            source="nsys_prepared_json",
            threads=named,
            thread_ids=tids,
            raw_rows=raw_rows or None,
        )

    if raw.get("format") != "nsys-timeline/1":
        raise ValueError(
            f"nsys JSON {path} must have format='nsys-timeline/1' or 'row2timeline_data', "
            f"got {raw.get('format')!r}"
        )

    has_threads = "threads" in raw
    has_events = "events" in raw
    if has_threads == has_events:
        raise ValueError(f"nsys JSON {path} must specify exactly one of 'threads' or 'events'")

    raw_rows_out: dict[int, tuple[str, ...]] = {}
    if "raw_rows" in raw:
        rr = raw["raw_rows"]
        if not isinstance(rr, Mapping):
            raise ValueError(f"nsys JSON {path}: 'raw_rows' must be an object")
        for k, ev_list in rr.items():
            try:
                uid = int(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"nsys JSON {path}: raw_rows key {k!r} must be int") from exc
            raw_rows_out[uid] = _validate_event_list(ev_list, location=f"{path}:raw_rows[{k!r}]")

    if has_events:
        events = _validate_event_list(raw["events"], location=f"{path}:events")
        return NsysThreadTimelines(
            source="nsys_timeline_json",
            threads={"default": events},
            thread_ids={(0, 0): events},
            raw_rows=raw_rows_out or None,
        )

    threads_raw = raw["threads"]
    if not isinstance(threads_raw, Mapping) or not threads_raw:
        raise ValueError(f"nsys JSON {path}: 'threads' must be a non-empty object")
    threads: dict[str, tuple[str, ...]] = {}
    tid_map: dict[ThreadId, tuple[str, ...]] = {}
    fallback_tid = 0
    for name, ev_list in threads_raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"nsys JSON {path}: thread names must be non-empty strings")
        seq = _validate_event_list(ev_list, location=f"{path}:threads[{name!r}]")
        threads[name] = seq
        try:
            tid = parse_thread_id(name)
        except ValueError:
            tid = (0, fallback_tid)
            fallback_tid += 1
        tid_map[tid] = seq
    return NsysThreadTimelines(
        source="nsys_timeline_json",
        threads=threads,
        thread_ids=tid_map,
        raw_rows=raw_rows_out or None,
    )


def parse_nsys_sqlite_threads(
    sqlite_path: str | Path,
    *,
    target_pid: int | None = None,
    all_processes: bool = False,
    include_sources: Sequence[str] = ("nvtx", "cuda_runtime", "osrt"),
    execute_marker: str = "nvtx:05 execute",
) -> NsysThreadTimelines:
    """Read per-thread event timelines from an `nsys export --type=sqlite` database."""
    path = Path(sqlite_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys sqlite file not found: {path}")

    allowed_sources = set(include_sources)
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        has_string_ids = "StringIds" in tables
        per_pid_tid: dict[tuple[int, int], list[tuple[int, int, str]]] = {}

        def _append(global_tid: int, start_ns: int, source_rank: int, label: str) -> None:
            pid = (int(global_tid) >> 24) & 0xFFFFFF
            tid = int(global_tid) & 0xFFFFFF
            per_pid_tid.setdefault((pid, tid), []).append((int(start_ns), source_rank, label))

        if "nvtx" in allowed_sources and "NVTX_EVENTS" in tables:
            if has_string_ids:
                rows = conn.execute(
                    """
                    SELECT n.globalTid, n.start, COALESCE(n.text, s.value)
                    FROM NVTX_EVENTS n
                    LEFT JOIN StringIds s ON n.textId = s.id
                    WHERE n.globalTid IS NOT NULL AND n.start IS NOT NULL
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT globalTid, start, text
                    FROM NVTX_EVENTS
                    WHERE globalTid IS NOT NULL AND start IS NOT NULL
                    """
                ).fetchall()
            for gtid, start_ns, text in rows:
                if text:
                    _append(gtid, start_ns, 0, f"nvtx:{text}")

        if (
            "cuda_runtime" in allowed_sources
            and "CUPTI_ACTIVITY_KIND_RUNTIME" in tables
            and has_string_ids
        ):
            rows = conn.execute(
                """
                SELECT r.globalTid, r.start, s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId = s.id
                WHERE r.globalTid IS NOT NULL AND r.start IS NOT NULL
                """
            ).fetchall()
            for gtid, start_ns, name in rows:
                if name:
                    _append(gtid, start_ns, 1, f"cuda:{name}")

        if "osrt" in allowed_sources and "OSRT_API" in tables and has_string_ids:
            rows = conn.execute(
                """
                SELECT o.globalTid, o.start, s.value
                FROM OSRT_API o
                JOIN StringIds s ON o.nameId = s.id
                WHERE o.globalTid IS NOT NULL AND o.start IS NOT NULL
                """
            ).fetchall()
            for gtid, start_ns, name in rows:
                if name:
                    _append(gtid, start_ns, 2, f"osrt:{name}")
    finally:
        conn.close()

    if not per_pid_tid:
        return NsysThreadTimelines(source="nsys_sqlite", threads={}, thread_ids={})

    pid_event_totals: dict[int, int] = {}
    for (pid, _tid), events in per_pid_tid.items():
        pid_event_totals[pid] = pid_event_totals.get(pid, 0) + len(events)

    selected_pids: set[int]
    if all_processes and target_pid is None:
        selected_pids = set(pid_event_totals.keys())
    else:
        selected_pid = target_pid
        if selected_pid is None:
            selected_pid = max(
                pid_event_totals.items(),
                key=lambda item: (item[1], -item[0]),
            )[0]
        elif selected_pid not in pid_event_totals:
            raise ValueError(
                f"target_pid={selected_pid} not found in nsys sqlite {path}; "
                f"available pids: {sorted(pid_event_totals.keys())}"
            )
        selected_pids = {selected_pid}

    named_threads: dict[str, tuple[str, ...]] = {}
    tid_map: dict[ThreadId, tuple[str, ...]] = {}
    execute_assigned = False
    for (pid, tid), events in sorted(per_pid_tid.items()):
        if pid not in selected_pids:
            continue
        events.sort(key=lambda item: (item[0], item[1]))
        seq = tuple(item[2] for item in events)
        tid_map[(pid, tid)] = seq
        if len(selected_pids) == 1:
            if tid == pid and "main" not in named_threads:
                key = "main"
            elif not execute_assigned and execute_marker in seq:
                key = "execute"
                execute_assigned = True
            else:
                key = f"tid:{tid}"
        else:
            key = f"{pid}:{tid}"
        named_threads[key] = seq

    return NsysThreadTimelines(source="nsys_sqlite", threads=named_threads, thread_ids=tid_map)


def parse_nsys_sqlite_canonical_cuda(
    sqlite_path: str | Path,
    *,
    target_pid: int | None = None,
    rank_index: int = 0,
    allowed_apis: frozenset[str] = CANONICAL_CUDA_RUNTIME_APIS,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> NsysThreadTimelines:
    """Extract canonical CUDA calls per thread.

    With "on", use every marked library in this file. Use discover_request_from_dir
    for comparisons: it limits filtering to libraries marked in every execution.
    """
    path = Path(sqlite_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys sqlite file not found: {path}")

    trace = _read_timed_sqlite(
        path,
        target_pid=target_pid,
        rank_index=rank_index,
        allowed_apis=allowed_apis,
        nsys_library_filter=nsys_library_filter,
    )
    return trace.timelines()


def _select_worker_pid(
    pid_counts: list[tuple[int, int]],
    *,
    min_activity: int,
    target_pid: int | None,
    rank_index: int,
    source_desc: str,
) -> int | None:
    if not pid_counts:
        return None
    if target_pid is not None:
        known = {pid for pid, _ in pid_counts}
        if target_pid not in known:
            raise ValueError(
                f"target_pid={target_pid} not found in {source_desc}; "
                f"available pids: {sorted(known)}"
            )
        return target_pid
    active = sorted(pid for pid, cnt in pid_counts if cnt > min_activity)
    if not active:
        active = [pid_counts[0][0]]
    return active[min(max(rank_index, 0), len(active) - 1)]


# Start and duration in nanoseconds. Use integer timestamps for SQLite containment.
_TimedEvent = tuple[float, float, ThreadId, str]


@dataclass
class _CanonicalTrace:
    source: str
    events: list[_TimedEvent]
    # A key records that a library was instrumented, even if it had no child
    # CUDA calls. Decide *which* libraries to exclude only after reading all runs.
    internal: dict[str, list[int]]

    def selected(self, libraries: set[str]) -> list[_TimedEvent]:
        if not libraries:
            return self.events
        skip = {i for lib in libraries for i in self.internal[lib]}
        return [event for i, event in enumerate(self.events) if i not in skip]

    def timelines(self, libraries: set[str] | None = None) -> NsysThreadTimelines:
        events = self.selected(set(self.internal) if libraries is None else libraries)
        # Keep real threads whose last CUDA call was filtered. A zero-length
        # sequence must not turn into a missing thread during matching.
        per_tid: dict[ThreadId, list[str]] = {}
        if self.internal:
            for _, _, key, _ in self.events:
                per_tid.setdefault(key, [])
        for _ts, _dur, key, api in events:
            per_tid.setdefault(key, []).append(api)
        tids = {key: tuple(v) for key, v in sorted(per_tid.items())}
        named: dict[str, tuple[str, ...]] = {}
        if tids or self.source == "cuda_trace_jsonl":
            named["cuda_runtime"] = tuple(event[3] for event in events)
        ordered = sorted(tids, key=lambda key: (-len(tids[key]), key))
        if self.source == "cuda_trace_jsonl":
            main = ordered[0] if ordered else None
        else:
            main = next((key for key in ordered if key[0] == key[1]), None)
        worker = next((key for key in ordered if key != main), None)
        for key, seq in tids.items():
            if key == main:
                named["main"] = seq
            elif key == worker:
                named["autograd"] = seq
            else:
                named[f"tid:{key[1]}"] = seq
        return NsysThreadTimelines(source=self.source, threads=named, thread_ids=tids)


def _common_libraries(traces: Sequence[_CanonicalTrace]) -> set[str]:
    """Use metadata coverage, never scores or A/B membership, to select ranges."""
    if not traces:
        return set()
    common = set(traces[0].internal)
    seen: set[str] = set()
    for trace in traces:
        common.intersection_update(trace.internal)
        seen.update(trace.internal)
    if not seen:
        warnings.warn(
            "No explicit library markers found. Keeping all canonical calls.", stacklevel=2
        )
    elif missing := seen - common:
        warnings.warn(
            "Keeping calls for libraries not marked in every trace: " + ", ".join(sorted(missing)),
            stacklevel=2,
        )
    return common


def _read_timed_sqlite(
    path: Path,
    *,
    target_pid: int | None,
    rank_index: int,
    allowed_apis: frozenset[str],
    nsys_library_filter: NsysLibraryFilter,
) -> _CanonicalTrace:
    """One ingestion path for canonical timelines and Perfetto."""
    _check_library_filter(nsys_library_filter)
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        cupti = (
            "CUPTI_ACTIVITY_KIND_RUNTIME" in tables
            and "StringIds" in tables
            and conn.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_RUNTIME LIMIT 1").fetchone()
            is not None
        )
        if not cupti and "NVTX_EVENTS" not in tables:
            return _CanonicalTrace("nsys_canonical_empty", [], {})
        source = "nsys_cupti_canonical" if cupti else "nsys_nvtx_canonical"
        table = "CUPTI_ACTIVITY_KIND_RUNTIME" if cupti else "NVTX_EVENTS"
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        typed_nvtx = not cupti and "eventType" in cols
        event_filter = "AND eventType = 59" if typed_nvtx else ""
        pid_rows = [
            (int(r[0]), int(r[1]))
            for r in conn.execute(
                f"""
                SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
                FROM {table}
                WHERE globalTid IS NOT NULL AND start IS NOT NULL {event_filter}
                GROUP BY pid ORDER BY cnt DESC
                """
            )
        ]
        pid = _select_worker_pid(
            pid_rows,
            min_activity=100 if cupti else 5,
            target_pid=target_pid,
            rank_index=rank_index,
            source_desc=f"nsys {table}",
        )
        if pid is None:
            return _CanonicalTrace(source, [], {})
        if cupti and nsys_library_filter == "legacy":
            legacy = _legacy_cupti_events(conn, tables, pid, allowed_apis)
            return _CanonicalTrace(source, [(t, d, (pid, tid), n) for t, d, tid, n in legacy], {})

        ranges = _library_ranges(conn, tables, pid) if nsys_library_filter == "on" else {}
        internal: dict[str, list[int]] = {lib: [] for lib in ranges}
        if cupti:
            label, join = "s.value", "JOIN StringIds s ON n.nameId = s.id"
        else:
            label, join = _nvtx_label_sql(cols, tables)
        end = "n.end" if "end" in cols else "NULL"
        events: list[_TimedEvent] = []
        for start, stop, gtid, raw in conn.execute(
            f"""
            SELECT n.start, {end}, n.globalTid, {label}
            FROM {table} n {join}
            WHERE ((n.globalTid >> 24) & 16777215) = ? AND n.start IS NOT NULL {event_filter}
            ORDER BY n.start
            """,
            (pid,),
        ):
            if not raw:
                continue
            api = canonicalize_cuda_api_name(str(raw))
            if api not in allowed_apis:
                continue
            if ranges and stop is not None and stop >= start:
                for lib, threads in ranges.items():
                    if gtid not in threads:
                        continue
                    starts, ends = threads[gtid]
                    i = bisect_right(starts, start) - 1
                    if i >= 0 and start < ends[i] and stop <= ends[i]:
                        internal[lib].append(len(events))
            duration = max(stop - start, 1000) if stop is not None else 1000
            events.append((start, duration, (pid, gtid & 0xFFFFFF), api))
        return _CanonicalTrace(source, events, internal)
    finally:
        conn.close()


def _nvtx_label_sql(cols: set[str], tables: set[str]) -> tuple[str, str]:
    if "textId" in cols and "StringIds" in tables:
        label = "COALESCE(NULLIF(n.text, ''), s.value)" if "text" in cols else "s.value"
        return label, "LEFT JOIN StringIds s ON n.textId = s.id"
    return "n.text", ""


_ThreadRanges = dict[int, tuple[list[int], list[int]]]


def _library_ranges(
    conn: sqlite3.Connection, tables: set[str], pid: int
) -> dict[str, _ThreadRanges]:
    """Index explicit library calls by global thread, never by wall time alone.

    The prefix maximum end answers whether *one* range covers the entire API.
    Joining partially overlapping ranges would incorrectly remove calls that
    span their boundary. Nested ranges need no fixed look-ahead limit.
    """
    if "NVTX_EVENTS" not in tables:
        return {}
    cols = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
    has_labels = "text" in cols or ("textId" in cols and "StringIds" in tables)
    if "end" not in cols or not has_labels:
        return {}
    label, join = _nvtx_label_sql(cols, tables)
    event_filter = "AND n.eventType IN (59, 60)" if "eventType" in cols else ""
    same_thread = (
        "AND (n.endGlobalTid IS NULL OR n.endGlobalTid = n.globalTid)"
        if "endGlobalTid" in cols
        else ""
    )
    ranges: dict[str, _ThreadRanges] = {}
    for gtid, start, end, text in conn.execute(
        f"""
        SELECT n.globalTid, n.start, n.end, {label}
        FROM NVTX_EVENTS n {join}
        WHERE ((n.globalTid >> 24) & 16777215) = ? AND n.end > n.start
          {event_filter} {same_thread}
        ORDER BY n.start
        """,
        (pid,),
    ):
        if not text:
            continue
        name = str(text).strip().lower()
        if not name.startswith(_LIBRARY_PREFIXES):
            continue
        lib = next(prefix for prefix in _LIBRARY_PREFIXES if name.startswith(prefix))
        starts, ends = ranges.setdefault(lib, {}).setdefault(gtid, ([], []))
        if not ends or end > ends[-1]:
            starts.append(start)
            ends.append(end)
    return ranges


def _legacy_cupti_events(
    conn: sqlite3.Connection, tables: set[str], selected_pid: int, allowed_apis: frozenset[str]
) -> list[tuple[int, int, int, str]]:
    """Reproduce pre-switch CUPTI scores, including the cuDNN-only heuristics."""
    r_cols = {row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")}
    has_end = "end" in r_cols
    has_corr = "correlationId" in r_cols
    end_expr = "r.end" if has_end else "r.start + 1000"
    corr_expr = "r.correlationId" if has_corr else "-1"

    rt_rows = [
        (int(r[0]), int(r[1]), int(r[2]), str(r[3]), int(r[4]))
        for r in conn.execute(
            f"""
            SELECT r.start, {end_expr}, r.globalTid & 16777215, s.value, {corr_expr}
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId = s.id
            WHERE ((r.globalTid >> 24) & 16777215) = ? AND r.start IS NOT NULL
            ORDER BY r.start ASC
            """,
            (selected_pid,),
        ).fetchall()
        if r[3]
    ]

    lib_nvtx_ranges: list[tuple[int, int]] = []
    if "NVTX_EVENTS" in tables:
        nv_cols = {row[1] for row in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
        if "end" in nv_cols:
            nv_rows = conn.execute(
                """
                SELECT n.start, n.end, COALESCE(n.text, s.value)
                FROM NVTX_EVENTS n
                LEFT JOIN StringIds s ON n.textId = s.id
                WHERE ((n.globalTid >> 24) & 16777215) = ?
                  AND n.start IS NOT NULL AND n.end IS NOT NULL AND n.end > n.start
                ORDER BY n.start ASC
                """,
                (selected_pid,),
            ).fetchall()
            for ns_s, ns_e, lbl in nv_rows:
                if not lbl:
                    continue
                ls = str(lbl)
                ll = ls.lower()
                if ls.startswith(("nccl", "cublas", "cudnn")) or "cublas" in ll or "nccl" in ll:
                    lib_nvtx_ranges.append((int(ns_s), int(ns_e)))

    cudnn_kernel_corrs: set[int] = set()
    small_memset_corrs: set[int] = set()
    if has_corr:
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            k_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
            }
            if "correlationId" in k_cols and "globalPid" in k_cols:
                name_col = "demangledName" if "demangledName" in k_cols else "shortName"
                if name_col in k_cols:
                    for cid, kname in conn.execute(
                        f"""
                        SELECT k.correlationId, s.value
                        FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON k.{name_col} = s.id
                        WHERE ((k.globalPid >> 24) & 16777215) = ?
                        """,
                        (selected_pid,),
                    ).fetchall():
                        if kname and "cudnn" in str(kname).lower():
                            cudnn_kernel_corrs.add(int(cid))
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            ms_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMSET)")
            }
            if "correlationId" in ms_cols and "bytes" in ms_cols and "globalPid" in ms_cols:
                for cid, nbytes in conn.execute(
                    """
                    SELECT correlationId, bytes
                    FROM CUPTI_ACTIVITY_KIND_MEMSET
                    WHERE ((globalPid >> 24) & 16777215) = ?
                    """,
                    (selected_pid,),
                ).fetchall():
                    if nbytes is not None and int(nbytes) <= 16384:
                        small_memset_corrs.add(int(cid))

    n_rt = len(rt_rows)
    is_lib_internal = [False] * n_rt
    nv_idx = 0
    n_nv = len(lib_nvtx_ranges)
    for idx_r, (start_ns, end_ns, _tid, _raw_name, corr_id) in enumerate(rt_rows):
        while nv_idx < n_nv and lib_nvtx_ranges[nv_idx][1] < start_ns:
            nv_idx += 1
        in_lib = False
        for k_idx in range(nv_idx, min(nv_idx + 8, n_nv)):
            rs_i, re_i = lib_nvtx_ranges[k_idx]
            if rs_i <= start_ns and end_ns <= re_i:
                in_lib = True
                break
            if rs_i > start_ns:
                break
        if in_lib or (corr_id >= 0 and corr_id in cudnn_kernel_corrs):
            is_lib_internal[idx_r] = True

    # Strip library-internal cuDNN init allocations while preserving CUDACachingAllocator
    # cudaMalloc calls (which follow cudaStreamIsCapturing on the same thread).
    cudnn_init_markers = (
        "cuModuleLoadData",
        "cuLibraryLoadData",
        "cudaStreamCreateWithFlags",
        "cudaHostAlloc",
    )
    if cudnn_kernel_corrs:
        for idx_r, (_st, _en, tid, _raw_name, corr_id) in enumerate(rt_rows):
            if corr_id not in cudnn_kernel_corrs:
                continue
            j = idx_r - 1
            saw_cudnn_init = False
            while j >= 0:
                if rt_rows[j][2] != tid:
                    j -= 1
                    continue
                if is_lib_internal[j]:
                    j -= 1
                    continue
                raw_j = rt_rows[j][3]
                if any(raw_j.startswith(m) for m in cudnn_init_markers):
                    saw_cudnn_init = True
                    j -= 1
                    continue
                prev_cname = canonicalize_cuda_api_name(raw_j)
                prev_corr = rt_rows[j][4]
                if prev_cname not in allowed_apis:
                    j -= 1
                    continue
                if prev_cname == "cudaMemsetAsync" and prev_corr in small_memset_corrs:
                    is_lib_internal[j] = True
                    j -= 1
                    continue
                if prev_cname in ("cudaMalloc", "cudaFree"):
                    if not saw_cudnn_init:
                        break
                    preceded_by_capture = False
                    seen_same_tid = 0
                    k = j - 1
                    while k >= 0 and seen_same_tid < 2:
                        if rt_rows[k][2] == tid:
                            seen_same_tid += 1
                            if rt_rows[k][3].startswith("cudaStreamIsCapturing"):
                                preceded_by_capture = True
                                break
                        k -= 1
                    if preceded_by_capture:
                        break
                    is_lib_internal[j] = True
                    j -= 1
                    continue
                break

    timed_events: list[tuple[int, int, int, str]] = []
    for idx_r, (start_ns, end_ns, tid, raw_name, _corr_id) in enumerate(rt_rows):
        if is_lib_internal[idx_r]:
            continue
        cname = canonicalize_cuda_api_name(raw_name)
        if cname in allowed_apis:
            timed_events.append((start_ns, max(end_ns - start_ns, 1000), tid, cname))

    return timed_events


def parse_cuda_trace_jsonl(
    file_path: str | Path,
    *,
    mode: NsysParseMode = "canonical_cuda",
    allowed_apis: frozenset[str] = CANONICAL_CUDA_RUNTIME_APIS,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> NsysThreadTimelines:
    """Parse a structured CUDA Runtime JSONL trace (`.jsonl` or `.jsonl.gz`) per `(pid, tid)`."""
    _check_library_filter(nsys_library_filter)
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {path}")

    if mode != "canonical_cuda" and nsys_library_filter == "on":
        raise ValueError("Library filtering requires canonical_cuda mode")
    trace = _read_jsonl(path, mode, allowed_apis, nsys_library_filter)
    if mode == "canonical_cuda":
        return trace.timelines()
    raw_per_tid: dict[ThreadId, list[str]] = {}
    for _ts, _dur, tid_key, api in trace.events:
        raw_per_tid.setdefault(tid_key, []).append(f"cuda:{api}")
    tid_map = {k: tuple(v) for k, v in sorted(raw_per_tid.items())}
    named = {f"{p}:{t}": seq for (p, t), seq in tid_map.items()}
    return NsysThreadTimelines(source="cuda_trace_jsonl", threads=named, thread_ids=tid_map)


def _read_jsonl(
    path: Path, mode: NsysParseMode, allowed_apis: frozenset[str], policy: NsysLibraryFilter
) -> _CanonicalTrace:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    indexed_events: list[tuple[float, float, ThreadId, str, str | None]] = []
    has_cuda_runtime_stream = False
    with opener(path, "rt", encoding="utf-8") as fh:
        for seq_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                continue
            raw_api = obj.get("api") or obj.get("name")
            if not isinstance(raw_api, str) or not raw_api:
                continue
            t_val = obj.get("t_us", obj.get("ts", float(seq_idx)))
            ts = float(t_val) if isinstance(t_val, (int, float)) else float(seq_idx)
            pid_raw = obj.get("pid", 0)
            tid_raw = obj.get("tid", pid_raw)
            pid = pid_raw if is_strict_int(pid_raw) else 0
            tid = tid_raw if is_strict_int(tid_raw) else pid
            stream_raw = obj.get("stream")
            stream_name = str(stream_raw) if isinstance(stream_raw, str) else None
            if stream_name == "cuda_runtime":
                has_cuda_runtime_stream = True
            duration = obj.get("dur_us", obj.get("dur", 5))
            dur = max(float(duration), 1.0) if isinstance(duration, (int, float)) else 5.0
            indexed_events.append((ts * 1000, dur * 1000, (pid, tid), raw_api, stream_name))

    indexed_events.sort(key=lambda item: item[0])
    events: list[_TimedEvent] = []
    internal: dict[str, list[int]] = {}
    streams = {f"{lib}_internal": lib for lib in _LIBRARY_PREFIXES}
    for ts, dur, key, raw_api, stream in indexed_events:
        if mode != "canonical_cuda":
            events.append((ts, dur, key, raw_api))
            continue
        lib = streams.get(stream or "") if policy != "legacy" else None
        if lib is None and has_cuda_runtime_stream and stream != "cuda_runtime":
            continue
        if lib and policy == "on":
            internal.setdefault(lib, [])
        api = canonicalize_cuda_api_name(raw_api)
        if api in allowed_apis:
            if lib and policy == "on":
                internal[lib].append(len(events))
            events.append((ts, dur, key, api))
    return _CanonicalTrace("cuda_trace_jsonl", events, internal)


def _read_canonical_trace(
    path: Path,
    policy: NsysLibraryFilter,
    target_pid: int | None = None,
    rank_index: int = 0,
) -> _CanonicalTrace:
    _check_library_filter(policy)
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {path}")
    if path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        return _read_jsonl(path, "canonical_cuda", CANONICAL_CUDA_RUNTIME_APIS, policy)
    if path.suffix.lower() == ".nsys-rep":
        path = export_nsys_rep_to_sqlite(path)
    if path.suffix.lower() not in (".sqlite", ".db"):
        raise ValueError("Library filtering needs a canonical CUDA trace with timing or streams")
    return _read_timed_sqlite(
        path,
        target_pid=target_pid,
        rank_index=rank_index,
        allowed_apis=CANONICAL_CUDA_RUNTIME_APIS,
        nsys_library_filter=policy,
    )


def load_nsys_timelines(
    file_path: str | Path,
    *,
    mode: NsysParseMode = "raw_threads",
    target_pid: int | None = None,
    rank_index: int = 0,
    all_processes: bool = False,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> NsysThreadTimelines:
    """Load NSYS event timelines from `.json`, `.jsonl(.gz)`, `.sqlite`, or `.nsys-rep`."""
    _check_library_filter(nsys_library_filter)
    if mode not in VALID_NSYS_PARSE_MODES:
        raise ValueError(
            f"Unsupported nsys parse mode {mode!r}; expected one of "
            f"{sorted(VALID_NSYS_PARSE_MODES)}"
        )
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys data file not found: {path}")
    lower_name = path.name.lower()
    if nsys_library_filter == "on" and (mode != "canonical_cuda" or path.suffix.lower() == ".json"):
        raise ValueError("Library filtering needs a canonical CUDA trace with timing or streams")
    if lower_name.endswith((".jsonl", ".jsonl.gz")):
        return parse_cuda_trace_jsonl(path, mode=mode, nsys_library_filter=nsys_library_filter)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return parse_nsys_timeline_json(path)
    if suffix == ".nsys-rep":
        path = export_nsys_rep_to_sqlite(path)
        suffix = ".sqlite"
    if suffix in (".sqlite", ".db"):
        if mode == "canonical_cuda":
            return parse_nsys_sqlite_canonical_cuda(
                path,
                target_pid=target_pid,
                rank_index=rank_index,
                nsys_library_filter=nsys_library_filter,
            )
        return parse_nsys_sqlite_threads(
            path,
            target_pid=target_pid,
            all_processes=all_processes,
        )
    raise ValueError(
        f"Unsupported nsys file extension {suffix!r} for {path}; "
        "expected '.json' (nsys-timeline/1), '.jsonl(.gz)', '.sqlite', or '.nsys-rep'"
    )


def load_nsys_data(
    file_path: str | Path,
    *,
    mode: NsysParseMode = "raw_threads",
    target_pid: int | None = None,
    rank_index: int = 0,
    all_processes: bool = False,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> NsysData:
    """Load an nsys file directly into prepared `NsysData` (`row2timeline_data`)."""
    timelines = load_nsys_timelines(
        file_path,
        mode=mode,
        target_pid=target_pid,
        rank_index=rank_index,
        all_processes=all_processes,
        nsys_library_filter=nsys_library_filter,
    )
    return timelines.to_nsys_data()


def prepare_exec_result_from_files(
    callwatch_path: str | Path,
    nsys_path: str | Path,
    *,
    nsys_mode: NsysParseMode = "canonical_cuda",
    target_pid: int | None = None,
    rank_index: int = 0,
    align_single_thread_callwatch: bool = True,
    nsys_library_filter: NsysLibraryFilter = DEFAULT_NSYS_LIBRARY_FILTER,
) -> ExecResult:
    """Prepare a single-execution `ExecResult` on a shared `(pid, tid)` domain from raw files."""
    return _prepare_executions(
        [(callwatch_path, nsys_path)],
        nsys_mode,
        nsys_library_filter,
        target_pid=target_pid,
        rank_index=rank_index,
        align_single_thread_callwatch=align_single_thread_callwatch,
    )[0]


def _prepare_executions(
    pairs: Sequence[tuple[str | Path, str | Path]],
    mode: NsysParseMode,
    policy: NsysLibraryFilter,
    *,
    target_pid: int | None = None,
    rank_index: int = 0,
    align_single_thread_callwatch: bool = True,
) -> tuple[ExecResult, ...]:
    """Resolve process selection first, then apply one filter across the whole cohort."""
    inputs = []
    for cw_path, nsys_path in pairs:
        cw = parse_callwatch_report(cw_path)
        trace = _read_for_callwatch(cw, nsys_path, mode, policy, target_pid, rank_index)
        inputs.append((cw, trace))
    common = _common_libraries([t for _, t in inputs if isinstance(t, _CanonicalTrace)])
    return tuple(
        _align_threads(
            cw,
            t.timelines(common).to_nsys_data() if isinstance(t, _CanonicalTrace) else t,
            align_single_thread_callwatch,
        )
        for cw, t in inputs
    )


def _read_for_callwatch(
    parsed_cw: ParsedCallwatchReport,
    nsys_path: str | Path,
    nsys_mode: NsysParseMode,
    nsys_library_filter: NsysLibraryFilter,
    target_pid: int | None,
    rank_index: int,
) -> NsysData | _CanonicalTrace:
    def read(pid: int | None) -> NsysData | _CanonicalTrace:
        # Defer only the coverage-dependent policy. Keep the other paths
        # compact by releasing their timed events as each file is processed.
        if nsys_library_filter == "on" and nsys_mode == "canonical_cuda":
            return _read_canonical_trace(Path(nsys_path), nsys_library_filter, pid, rank_index)
        return load_nsys_data(
            nsys_path,
            mode=nsys_mode,
            target_pid=pid,
            rank_index=rank_index,
            nsys_library_filter=nsys_library_filter,
        )

    cw_pids = {pid for pid, _tid in parsed_cw.per_thread if pid > 0}
    if target_pid is None and parsed_cw.has_explicit_thread_ids and len(cw_pids) == 1:
        try:
            probe = read(next(iter(cw_pids)))
        except ValueError:
            probe = None
        if isinstance(probe, _CanonicalTrace):
            if probe.events:
                return probe
        elif probe is not None and probe.thread_timelines():
            return probe
    return read(target_pid)


def _align_threads(
    parsed_cw: ParsedCallwatchReport, nsys_data: NsysData, align_single_thread_callwatch: bool
) -> ExecResult:
    nsys_threads = nsys_data.thread_timelines()
    if (
        align_single_thread_callwatch
        and not parsed_cw.has_explicit_thread_ids
        and len(parsed_cw.per_thread) == 1
        and nsys_threads
    ):
        only_tdata = next(iter(parsed_cw.per_thread.values()))
        main_candidates = [tid for tid in sorted(nsys_threads) if tid[0] == tid[1]]
        if main_candidates:
            primary_tid = max(main_candidates, key=lambda t: (len(nsys_threads[t]), -t[0], -t[1]))
        else:
            primary_tid = max(nsys_threads, key=lambda t: (len(nsys_threads[t]), -t[0], -t[1]))
        aligned_cw: dict[ThreadId, CallwatchThreadData] = {primary_tid: only_tdata}
        for other_tid in sorted(nsys_threads):
            if other_tid != primary_tid:
                aligned_cw[other_tid] = CallwatchThreadData.empty()
        cw_data = CallwatchData(thread_id2stack_sets=aligned_cw)
    else:
        cw_map: dict[ThreadId, CallwatchThreadData] = dict(parsed_cw.per_thread)
        for tid in sorted(nsys_threads):
            cw_map.setdefault(tid, CallwatchThreadData.empty())
        cw_data = CallwatchData(thread_id2stack_sets=cw_map)

        missing_nsys_tids = [tid for tid in sorted(cw_map) if tid not in nsys_threads]
        if missing_nsys_tids:
            nsys_rows = dict(nsys_data.row2timeline_data)
            for tid in missing_nsys_tids:
                nsys_rows[NsysRowId.from_thread_id(tid)] = ()
            nsys_data = NsysData(row2timeline_data=nsys_rows)

    return ExecResult(callwatch=cw_data, nsys=nsys_data)


def _validate_event_list(raw: Any, *, location: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{location} must be a list of event name strings")
    result: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item:
            raise ValueError(f"{location}[{idx}] must be a non-empty event string")
        result.append(item)
    return tuple(result)
