"""Tests for trace adapters (callwatch/nsys/SQLite/JSONL), reporting, Perfetto, and CLI."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest

from exec_diff import (
    CallwatchThreadData,
    canonicalize_cuda_api_name,
    discover_request_from_dir,
    export_perfetto_comparison,
    format_report_markdown,
    is_rp_expr_available,
    load_callwatch_data,
    load_nsys_data,
    parse_cuda_trace_jsonl,
    parse_nsys_sqlite_canonical_cuda,
    prepare_exec_result_from_files,
)
from exec_diff.cli import main, run_from_dir, run_from_json


def _create_cupti_sqlite(path: Path, *, pid: int = 500, tid: int = 500) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER, correlationId INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                correlationId INTEGER, globalPid INTEGER, demangledName INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
                correlationId INTEGER, globalPid INTEGER, bytes INTEGER
            )
            """
        )
        strings = [
            (1, "cudaStreamIsCapturing_v10000"),
            (2, "cudaMalloc_v3020"),
            (3, "cudaMemsetAsync_v3020"),
            (4, "cudaLaunchKernel_v7000"),
            (5, "cudnn_sdpa_fwd_kernel"),
            (6, "cuModuleLoadData"),
            (7, "cudaFree_v3020"),
        ]
        conn.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)
        gtid = (pid << 24) | tid
        gpid = pid << 24
        # Sequence:
        #   1) PyTorch allocator cudaMalloc preceded by cudaStreamIsCapturing -> MUST BE PRESERVED
        #   2) cuDNN internal small memset + cuDNN kernel -> MUST BE STRIPPED
        #   3) cuDNN init cudaMalloc followed by cuModuleLoadData + cuDNN kernel -> MUST BE STRIPPED
        #   4) Direct user cudaLaunchKernel + cudaFree -> MUST BE PRESERVED
        rt_rows = [
            (1000, 1100, gtid, 1, 10),  # cudaStreamIsCapturing
            (1200, 1300, gtid, 2, 11),  # allocator cudaMalloc (keep!)
            (1400, 1500, gtid, 3, 12),  # small cudnn memset (strip!)
            (1600, 1700, gtid, 4, 13),  # cudnn kernel launch (strip!)
            (2000, 2100, gtid, 2, 14),  # cudnn init cudaMalloc (strip!)
            (2200, 2300, gtid, 6, 15),  # cuModuleLoadData
            (2400, 2500, gtid, 4, 16),  # cudnn kernel launch (strip!)
            (3000, 3100, gtid, 4, 17),  # direct launch (keep!)
            (3200, 3300, gtid, 7, 18),  # direct free (keep!)
        ]
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", rt_rows)
        conn.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)",
            [(13, gpid, 5), (16, gpid, 5)],
        )
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?)", (12, gpid, 4))
        conn.commit()
    finally:
        conn.close()


def _create_nvtx_sqlite(path: Path, *, pid: int = 600, tid: int = 600) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        conn.execute(
            """
            CREATE TABLE NVTX_EVENTS (
                start INTEGER, end INTEGER, globalTid INTEGER, textId INTEGER,
                text TEXT, eventType INTEGER
            )
            """
        )
        gtid = (pid << 24) | tid
        rows = [
            (1000, 1200, gtid, None, "cudaMalloc", 59),
            (2000, 2200, gtid, None, "cudaLaunchKernel", 59),
            (3000, 3200, gtid, None, "cudaFree", 59),
            (4000, 4200, gtid, None, "wrapper_ignored", 59),
        ]
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()


class TestAdapters:
    def test_canonicalize_cuda_api_name(self) -> None:
        assert canonicalize_cuda_api_name("cudaMalloc_v3020") == "cudaMalloc"
        assert canonicalize_cuda_api_name("cudaLaunchKernelExC") == "cudaLaunchKernel"
        assert canonicalize_cuda_api_name("cudaMemcpyAsync_ptsz") == "cudaMemcpyAsync"

    def test_legacy_cupti_and_nvtx_sqlite_canonical_parity(self, tmp_path: Path) -> None:
        cupti_db = tmp_path / "a.sqlite"
        nvtx_db = tmp_path / "b.sqlite"
        _create_cupti_sqlite(cupti_db, pid=500, tid=500)
        _create_nvtx_sqlite(nvtx_db, pid=600, tid=600)

        a_tl = parse_nsys_sqlite_canonical_cuda(cupti_db, nsys_library_filter="legacy")
        b_tl = parse_nsys_sqlite_canonical_cuda(nvtx_db, nsys_library_filter="legacy")
        assert a_tl.thread_ids == {(500, 500): ("cudaMalloc", "cudaLaunchKernel", "cudaFree")}
        assert b_tl.thread_ids == {(600, 600): ("cudaMalloc", "cudaLaunchKernel", "cudaFree")}

    @pytest.mark.parametrize("policy", ["off", "on"])
    def test_cupti_only_activity_does_not_remove_calls(self, tmp_path, policy) -> None:
        path = tmp_path / "cupti.sqlite"
        _create_cupti_sqlite(path)
        trace = parse_nsys_sqlite_canonical_cuda(path, nsys_library_filter=policy)
        assert trace.threads["cuda_runtime"] == (
            "cudaMalloc",
            "cudaMemsetAsync",
            "cudaLaunchKernel",
            "cudaMalloc",
            "cudaLaunchKernel",
            "cudaLaunchKernel",
            "cudaFree",
        )

    def test_jsonl_trace_mixed_stream_filtering_and_perfetto(self, tmp_path: Path) -> None:
        trace_a = tmp_path / "a.jsonl.gz"
        trace_b = tmp_path / "b.jsonl"
        lines_a = [
            {
                "t_us": 10.0,
                "dur_us": 5.0,
                "pid": 1,
                "tid": 1,
                "stream": "cuda_runtime",
                "api": "cudaMalloc_v3020",
            },
            {
                "t_us": 20.0,
                "dur_us": 5.0,
                "pid": 1,
                "tid": 1,
                "stream": "cublas_internal",
                "api": "cudaLaunchKernel",
            },
            {
                "t_us": 30.0,
                "dur_us": 5.0,
                "pid": 1,
                "tid": 1,
                "stream": "cuda_runtime",
                "api": "cudaLaunchKernel",
            },
            {
                "t_us": 40.0,
                "dur_us": 5.0,
                "pid": 1,
                "tid": 1,
                "stream": "cuda_runtime",
                "api": "cudaFree",
            },
        ]
        with gzip.open(trace_a, "wt", encoding="utf-8") as fh:
            for item in lines_a:
                fh.write(json.dumps(item) + "\n")
        trace_b.write_text(
            "\n".join(json.dumps(item) for item in lines_a if item["stream"] == "cuda_runtime")
            + "\n",
            encoding="utf-8",
        )

        tl_a = parse_cuda_trace_jsonl(trace_a, nsys_library_filter="legacy")
        assert tl_a.thread_ids == {(1, 1): ("cudaMalloc", "cudaLaunchKernel", "cudaFree")}

        perfetto_out = tmp_path / "compare.perfetto.json.gz"
        summary = export_perfetto_comparison(
            trace_a,
            trace_b,
            perfetto_out,
            nsys_library_filter="legacy",
            label_a="Config A",
            label_b="Config B",
            zoom_start_idx=1,
            zoom_count=2,
        )
        assert summary.a_events == 2
        assert summary.b_events == 2
        assert perfetto_out.is_file()
        with gzip.open(perfetto_out, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        names = [ev["name"] for ev in payload["traceEvents"] if ev.get("ph") == "X"]
        assert names == ["cudaLaunchKernel", "cudaFree", "cudaLaunchKernel", "cudaFree"]

    def test_prepare_exec_result_shared_pid_tid_union(self, tmp_path: Path) -> None:
        cw_path = tmp_path / "a_0_callwatch.json"
        nsys_path = tmp_path / "a_0_nsys.json"
        cw_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
                    "hits": [
                        {"pid": 100, "tid": 100, "count": 2, "frames": [{"function": "step"}]},
                        {"pid": 100, "tid": 102, "count": 1, "frames": [{"function": "py_bg"}]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        nsys_path.write_text(
            json.dumps(
                {
                    "format": "nsys-timeline/1",
                    "threads": {
                        "100:100": ["cudaMalloc", "cudaFree"],
                        "100:101": ["cudaLaunchKernel"],
                    },
                }
            ),
            encoding="utf-8",
        )
        cw = load_callwatch_data(cw_path)
        nsys = load_nsys_data(nsys_path)
        assert (100, 100) in cw.thread_id2stack_sets
        assert (100, 101) in nsys.thread_timelines()

        prepared = prepare_exec_result_from_files(cw_path, nsys_path, nsys_mode="raw_threads")
        # Shared union: (100, 100), (100, 101) [empty callwatch], (100, 102) [empty nsys]
        assert prepared.candidate_thread_ids() == ((100, 100), (100, 101), (100, 102))
        assert prepared.callwatch.thread_id2stack_sets[(100, 101)] == CallwatchThreadData.empty()
        assert prepared.nsys.thread_timelines()[(100, 102)] == ()

    def test_prepare_exec_result_mismatched_pid_falls_back_cleanly(self, tmp_path: Path) -> None:
        cw_path = tmp_path / "a_0_callwatch.json"
        nsys_db = tmp_path / "a_0.sqlite"
        cw_path.write_text(
            json.dumps(
                {
                    "format": "callwatch/1",
                    "hits": [
                        {"pid": 999, "tid": 999, "count": 1, "frames": [{"function": "step"}]}
                    ],
                }
            ),
            encoding="utf-8",
        )
        _create_cupti_sqlite(nsys_db, pid=500, tid=500)

        prepared = prepare_exec_result_from_files(cw_path, nsys_db, nsys_mode="canonical_cuda")
        assert (500, 500) in prepared.nsys.thread_timelines()
        assert (999, 999) in prepared.callwatch.thread_id2stack_sets
        assert prepared.callwatch.thread_id2stack_sets[(500, 500)] == CallwatchThreadData.empty()
        assert prepared.nsys.thread_timelines()[(999, 999)] == ()

    def test_discover_request_symmetric_nsys_mode_detection(self, tmp_path: Path) -> None:
        cw_payload = json.dumps(
            {
                "format": "callwatch/1",
                "pid": 500,
                "tid": 500,
                "hits": [{"index": 1, "count": 1, "frames": [{"function": "step"}]}],
            }
        )
        nsys_json = json.dumps(
            {"format": "nsys-timeline/1", "threads": {"500:500": ["cudaMalloc", "cudaFree"]}}
        )
        for i in range(2):
            (tmp_path / f"a_{i}_callwatch.json").write_text(cw_payload, encoding="utf-8")
            (tmp_path / f"a_{i}_nsys.json").write_text(nsys_json, encoding="utf-8")
            (tmp_path / f"b_{i}_callwatch.json").write_text(cw_payload, encoding="utf-8")
            _create_nvtx_sqlite(tmp_path / f"b_{i}.sqlite", pid=600 + i, tid=600 + i)

        _multi, _spec, mode = discover_request_from_dir(tmp_path)
        assert mode == "canonical_cuda"


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
class TestCliAndReporting:
    def test_cli_json_and_markdown_on_sample_input(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sample = Path(__file__).resolve().parents[1] / "examples" / "sample_input.json"
        outcome = run_from_json(sample)
        assert outcome.is_ok and outcome.report is not None

        md = format_report_markdown(outcome, title="A vs B Check")
        assert "### A vs B Check" in md
        assert "A Intrinsic" in md and "B Intrinsic" in md and "A/B Diff" in md

        out_file = tmp_path / "report.md"
        rc = main([str(sample), "--format", "markdown", "--output", str(out_file)])
        assert rc == 0
        assert out_file.is_file()
        captured = capsys.readouterr()
        assert "callwatch_stack_distance" in captured.out

    def test_from_dir_and_save_request(self, tmp_path: Path) -> None:
        sample_dir = Path(__file__).resolve().parents[1] / "examples" / "sample_data"
        multi, spec, mode = discover_request_from_dir(sample_dir)
        assert mode == "raw_threads"
        assert len(multi.a) == 2 and len(multi.b) == 2
        assert len(spec.metric_ids) == 3

        saved_req = tmp_path / "saved_request.json"
        outcome = run_from_dir(
            sample_dir,
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
            save_request_path=saved_req,
        )
        assert outcome.is_ok and outcome.report is not None
        assert saved_req.is_file()

        replayed = run_from_json(saved_req)
        assert replayed.is_ok and replayed.report is not None
        assert replayed.report.total_scores == outcome.report.total_scores

    def test_cli_perfetto_subcommand(self, tmp_path: Path) -> None:
        a_db = tmp_path / "a.sqlite"
        b_db = tmp_path / "b.sqlite"
        _create_cupti_sqlite(a_db)
        _create_nvtx_sqlite(b_db)
        out_gz = tmp_path / "out.perfetto.json.gz"
        rc = main(["perfetto", str(a_db), str(b_db), "-o", str(out_gz)])
        assert rc == 0
        assert out_gz.is_file()
