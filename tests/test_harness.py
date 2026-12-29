"""Harness statistics and the simulated dry-run end-to-end path
(PLAN sections 6.1, 6.4)."""
import json

from src import harness, trace_gen


def test_percentiles_small_case():
    p = harness._percentiles([0.1, 0.2, 0.3, 0.4])
    assert abs(p["mean"] - 0.25) < 1e-9
    assert abs(p["p50"] - 0.25) < 1e-9
    assert p["p95"] > 0.38


def test_dry_run_end_to_end(tmp_path):
    trace = trace_gen.build_trace(bucket=80, sessions=8, seed=5)
    trace_path = tmp_path / "trace.jsonl"
    trace_gen.write_trace(trace, trace_path)
    records, events = harness.run_simulated(
        harness.load_trace(trace_path), l1_tokens=20000, l2_tokens=60000)
    summary = harness.summarize(records, simulated=True)
    out = tmp_path / "results.jsonl"
    harness.write_results(records, events, out, summary)
    # Records and summary are explicitly marked simulated.
    assert summary["simulated"] is True
    assert all(r["simulated"] for r in records)
    assert summary["requests"] == 64
    assert 0.0 < summary["token_hit_rate"] < 1.0
    saved = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(saved) == 64
    sfile = out.with_suffix(".summary.json")
    assert json.loads(sfile.read_text())["simulated"] is True


def test_dry_run_small_cache_forces_evictions():
    trace = trace_gen.build_trace(bucket=80, sessions=16, seed=5)
    records, events = harness.run_simulated(
        trace_as_dicts(trace), l1_tokens=8000, l2_tokens=16000)
    assert any(e["type"].startswith("evict") for e in events)
    hit = harness.summarize(records, simulated=True)["token_hit_rate"]
    assert hit < trace.theoretical_hit_rate  # pressure must cost something


def trace_as_dicts(trace):
    return [{
        "request_id": r.request_id, "session_id": r.session_id,
        "turn_idx": r.turn_idx, "arrival_idx": i,
        "prompt_tokens": r.prompt_tokens, "output_tokens": 128,
        "theoretical_cached_tokens": r.theoretical_cached_tokens,
        "segments": r.segment_map(),
    } for i, r in enumerate(trace.requests)]


def test_http_unreachable_fails_loudly():
    import pytest
    trace = trace_gen.build_trace(bucket=0, sessions=1, seed=5)
    with pytest.raises(harness.HarnessError):
        harness.run_http(trace_as_dicts(trace), "http://127.0.0.1:59999",
                         timeout_s=2)


def test_assert_server_cached_guard():
    from src.harness import assert_server_cached, HarnessError
    good = [{"request_id": "r1", "cached_source": "server"}]
    assert_server_cached(good)  # must not raise
    bad = [{"request_id": "r2", "cached_source": "segment_map_estimate"}]
    try:
        assert_server_cached(bad)
    except HarnessError:
        pass
    else:
        raise AssertionError("guard did not fire on estimated records")
