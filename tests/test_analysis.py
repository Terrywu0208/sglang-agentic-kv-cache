"""Knee rule, statistics, and M0-M3 attribution (PLAN sections 6.3, 7.3)."""
from src.analysis import (cell_metrics, classify_miss, find_knee, stats)


def test_stats_percentiles():
    s = stats([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5
    assert abs(s["p50"] - 2.5) < 1e-9
    assert s["p95"] > 3.8


def test_knee_basic():
    points = [(0.25, 0.80), (0.5, 0.79), (0.75, 0.78), (1.0, 0.65), (1.5, 0.40)]
    # ceiling 0.80: first drop >10 points is at ratio 1.0 (0.80-0.65=0.15)
    assert find_knee(points, ceiling=0.80) == 1.0


def test_knee_never_crossed():
    points = [(0.25, 0.80), (0.5, 0.78), (1.0, 0.75)]
    assert find_knee(points, ceiling=0.80) is None


def test_knee_ttft_misalignment_case():
    """PLAN 7.3: hit-rate knee and TTFT knee need not coincide; the finder
    only applies the pre-written hit-rate rule regardless."""
    points = [(0.5, 0.80), (1.0, 0.795), (2.0, 0.60)]
    assert find_knee(points, ceiling=0.80) == 2.0


def _record(**kw):
    base = {"request_id": "s0-t2", "session_id": "s0", "turn_idx": 2,
            "arrival_idx": 1, "prompt_tokens": 1000, "cached_tokens": 600,
            "l1_hits": 400, "l2_hits": 200,
            "first_appearance_tokens": 100,
            "theoretical_cached_tokens": 900,
            "ttft_s": 0.01, "itl_mean_s": 0.01, "itl_p95_s": 0.014,
            "output_tokens": 128, "start_ts": 0.0, "end_ts": 1.0,
            "status": "ok", "simulated": True}
    base.update(kw)
    return base


def test_classify_merged_when_no_events():
    out = classify_miss([_record()], None, {})
    # denom = 1000-400=600; M0=100; M1=200; pool = (1000-100)-400-200=300
    assert out["M0"] == 100 and out["M1"] == 200
    assert out["m3_merged"] is True
    assert out["M2M3_merged"] == 300
    assert abs(out["shares"]["M0"] - 100 / 600) < 1e-9


def test_classify_m3_separated_by_late_events():
    events = [{"type": "loadback_late", "request_id": "s0-t2", "tokens": 120}]
    out = classify_miss([_record()], events, {})
    assert out["m3_merged"] is False
    assert out["M3"] == 120
    assert out["M2"] == 180  # pool 300 - late 120


def test_cell_metrics_cuts():
    trace_req = {"request_id": "s0-t2", "session_id": "s0", "turn_idx": 2,
                 "arrival_idx": 1,
                 "segments": [
                     {"kind": "shared", "seg_id": "shared", "size": 600},
                     {"kind": "core", "seg_id": "s0-core1", "size": 400}]}
    m = cell_metrics([_record()], {"s0-t2": trace_req})
    assert abs(m["hit_rate_overall"] - 0.6) < 1e-9
    # prefix allocation: 600 cached fills shared (600) first, core gets 0
    assert m["hit_rate_shared"] == 1.0
    assert m["hit_rate_private"] == 0.0
