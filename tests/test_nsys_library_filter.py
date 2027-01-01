"""The canonical CUDA adapter must make the same choice for either capture source."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from exec_diff import (
    discover_request_from_dir,
    is_rp_expr_available,
    load_nsys_data,
    parse_cuda_trace_jsonl,
    parse_nsys_sqlite_canonical_cuda,
)
from exec_diff.cli import main, run_from_json

PID, TID = 13, 19
THREAD = (PID << 24) | TID
ALL = ("cudaMalloc", "cudaMemsetAsync", "cudaLaunchKernel", "cudaMemcpyAsync", "cudaFree")
DIRECT = ("cudaMalloc", "cudaMemcpyAsync", "cudaFree")


def _trace(path: Path, *, cupti: bool, extra_dnn: bool = False) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS (
                start, end, globalTid, text, textId, eventType, endGlobalTid
            );
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value);
        """)
        db.execute("INSERT INTO StringIds VALUES (1, 'cuBLASLtMatmul')")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (20, 60, ?, NULL, 1, 59, NULL)", (THREAD,))
        if extra_dnn:
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (70, 90, ?, 'cudnnBackendExecute', NULL, 60, NULL)",
                (THREAD,),
            )
        apis = [
            (0, 10, "cudaMalloc"),
            (21, 35, "cudaMemsetAsync_ptsz"),
            (40, 60, "cuLaunchKernelEx"),
            (72, 85, "cudaMemcpyAsync"),
            (90, 95, "cudaGetDevice"),  # outside the API allowlist even with filtering off
            (100, 120, "cudaFree"),
        ]
        if cupti:
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, nameId)")
            for name_id, (start, end, api) in enumerate(apis, 2):
                db.execute("INSERT INTO StringIds VALUES (?, ?)", (name_id, api + "_v3020"))
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
                    (start, end, THREAD, name_id),
                )
        else:
            db.executemany(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, NULL, 59, NULL)",
                [(start, end, THREAD, api) for start, end, api in apis],
            )


@pytest.mark.parametrize("cupti", [True, False])
def test_scope_is_thread_local_and_requires_one_enclosing_range(tmp_path, cupti) -> None:
    path = tmp_path / "trace.sqlite"
    _trace(path, cupti=cupti)
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, NULL, 59, ?)",
            [
                (0, 200, THREAD + 1, "ncclAllReduce", None),
                (0, 200, THREAD + (1 << 24), "cuBLASLtMatmul", None),
                (0, 200, THREAD, "cudnnBackendExecute", THREAD + 1),
                (0, 200, THREAD, "my_cublas_step", None),
                (70, 80, THREAD, "cublasGemmEx", None),
                (78, 89, THREAD, "cublasGemmEx", None),
                (95, 110, THREAD, "cudnnBackendExecute", None),
                (100, None, THREAD, "cublasLtMatmul", None),
            ],
        )
    for policy, expected in [("off", ALL), ("on", DIRECT)]:
        result = load_nsys_data(path, mode="canonical_cuda", nsys_library_filter=policy)
        assert result.thread_timelines() == {(PID, TID): expected}
    assert parse_nsys_sqlite_canonical_cuda(path).thread_ids == {(PID, TID): ALL}


def _cohort(root: Path, swap: bool = False) -> None:
    # One capture lacks a cuDNN annotation. No execution should lose its copy.
    for group in ("a", "b"):
        cupti = (group == "a") != swap
        for i in (0, 1):
            tag = f"{group}_{i}"
            _trace(root / f"{tag}.sqlite", cupti=cupti, extra_dnn=not cupti or i == 1)
            hit = {"pid": PID, "tid": TID, "count": 1, "frames": [{"function": "run"}]}
            (root / f"{tag}_cw.json").write_text(
                json.dumps({"format": "callwatch/1", "hits": [hit]})
            )


@pytest.mark.parametrize("swap", [False, True])
def test_scope_is_common_to_every_execution_and_both_groups(tmp_path, swap) -> None:
    _cohort(tmp_path, swap)
    with pytest.warns(UserWarning, match="cudnn"):
        filtered, _, _ = discover_request_from_dir(tmp_path, nsys_library_filter="on")
    unfiltered, _, _ = discover_request_from_dir(tmp_path)
    for f, u in zip(filtered.a + filtered.b, unfiltered.a + unfiltered.b, strict=True):
        assert f.nsys.thread_timelines() == {(PID, TID): DIRECT}
        assert u.nsys.thread_timelines() == {(PID, TID): ALL}
        assert f.callwatch == u.callwatch


@pytest.mark.skipif(not is_rp_expr_available(), reason="rp_expr is required for CLI scoring")
@pytest.mark.parametrize("policy, expected", [("off", ALL), ("on", DIRECT)])
def test_cli_request_and_perfetto_select_the_same_events(tmp_path, policy, expected) -> None:
    _cohort(tmp_path)
    req = tmp_path / "request.json"
    view = tmp_path / "view.json"
    flag = ["--nsys-library-filter", policy]

    def warning():
        return pytest.warns(UserWarning, match="cudnn") if policy == "on" else nullcontext()

    with warning():
        assert main(["from-dir", str(tmp_path), *flag, "--save-request", str(req)]) == 0
    saved = json.loads(req.read_text())["result"]
    for run in saved["a"] + saved["b"]:
        assert run["nsys"]["row2timeline_data"] == {f"thread:{PID}:{TID}": list(expected)}
    assert run_from_json(req).is_ok
    a, b = (str(tmp_path / f"{side}_0.sqlite") for side in ("a", "b"))
    with warning():
        assert main(["perfetto", a, b, *flag, "-o", str(view)]) == 0
    events = json.loads(view.read_text())["traceEvents"]
    for pid in [1, 2]:
        assert tuple(e["name"] for e in events if e["ph"] == "X" and e["pid"] == pid) == expected


def test_nvtx_only_no_string_ids_and_nested_ranges(tmp_path) -> None:
    path = tmp_path / "plain.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE NVTX_EVENTS (start, end, globalTid, text)")
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, 'ncclAllReduce')",
            [(i, 30 + i, THREAD) for i in range(16)],
        )
        db.execute("INSERT INTO NVTX_EVENTS VALUES (18, 43, ?, 'cudaLaunchKernel')", (THREAD,))
        db.execute("INSERT INTO NVTX_EVENTS VALUES (45, 55, ?, 'cudaFree')", (THREAD,))
    t = parse_nsys_sqlite_canonical_cuda(path, nsys_library_filter="on")
    assert t.thread_ids == {(PID, TID): ("cudaFree",)}


def test_missing_end_is_not_evidence_of_containment(tmp_path) -> None:
    path = tmp_path / "flat.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE NVTX_EVENTS (start, globalTid, text)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1, ?, 'cublasGemmEx')", (THREAD,))
        db.execute("INSERT INTO NVTX_EVENTS VALUES (2, ?, 'cudaMemsetAsync')", (THREAD,))
    t = parse_nsys_sqlite_canonical_cuda(path, nsys_library_filter="on")
    assert t.thread_ids == {(PID, TID): ("cudaMemsetAsync",)}


def test_jsonl_preserves_stream_selection_and_explicit_library_calls(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    rows = [
        {"stream": "cuda_runtime", "api": "cudaFree"},
        {"stream": "nccl_internal", "api": "cudaMemsetAsync"},
        {"stream": "unrelated", "api": "cudaMalloc"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert parse_cuda_trace_jsonl(path).threads["main"] == ("cudaFree", "cudaMemsetAsync")
    assert parse_cuda_trace_jsonl(path, nsys_library_filter="on").threads["main"] == ("cudaFree",)


def test_filter_rejects_prepared_or_invalid_inputs(tmp_path) -> None:
    path = tmp_path / "prepared.json"
    path.write_text('{"format":"nsys-timeline/1","events":["cudaFree"]}')
    with pytest.raises(ValueError, match="ibrary filtering"):
        load_nsys_data(path, mode="canonical_cuda", nsys_library_filter="on")
    with pytest.raises(ValueError, match="Unsupported nsys library filter"):
        load_nsys_data(path, nsys_library_filter="invalid")
    with pytest.raises(SystemExit):
        main(["from-dir", str(tmp_path), "--nsys-library-filter", "invalid"])


def test_all_filtered_thread_does_not_fall_back_to_another_pid(tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    _trace(path, cupti=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (-1, 150, ?, 'ncclSend', NULL, 59, NULL)", (THREAD,)
        )
        db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (2, 3, ?, 'cudaFree', NULL, 59, NULL)",
            (THREAD + (1 << 24),),
        )
    result = load_nsys_data(path, mode="canonical_cuda", target_pid=PID, nsys_library_filter="on")
    assert result.thread_timelines() == {(PID, TID): ()}


def test_rep_export_and_swapped_perfetto_use_shared_markers(tmp_path, monkeypatch) -> None:
    rep = tmp_path / "profile.nsys-rep"
    rep.touch()
    db = tmp_path / "profile.sqlite"
    _trace(db, cupti=True)
    monkeypatch.setattr("exec_diff.adapters.nsys.export_nsys_rep_to_sqlite", lambda _: db)
    other = tmp_path / "profile.jsonl"
    other.write_text(
        '{"api":"cudaMalloc","stream":"cuda_runtime"}\n'
        '{"api":"cudaMemsetAsync","stream":"cublas_internal"}\n'
    )
    assert load_nsys_data(
        rep, mode="canonical_cuda", nsys_library_filter="on"
    ).thread_timelines() == {(PID, TID): DIRECT}
    for i, pair in enumerate(((rep, other), (other, rep))):
        out = tmp_path / f"paired{i}.json"
        assert (
            main(["perfetto", *map(str, pair), "--nsys-library-filter", "on", "-o", str(out)]) == 0
        )
        seq = json.loads(out.read_text())["traceEvents"]
        expected = [DIRECT, ("cudaMalloc",)]
        if i:
            expected.reverse()
        for pid, events in enumerate(expected, start=1):
            assert tuple(e["name"] for e in seq if e["ph"] == "X" and e["pid"] == pid) == events
