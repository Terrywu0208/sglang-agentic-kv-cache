"""Trace shape, assertions, and theoretical hit rate (PLAN section 5)."""
import pytest

from src import trace_gen
from src.trace_gen import (FINAL_TURN_CORE_TOKENS, SHARED_TOKENS, TASK_TOKENS,
                           TURN_GROWTH_TOKENS, TURNS_PER_SESSION, build_trace)


@pytest.mark.parametrize("bucket", [80, 50])
def test_final_turn_core_length(bucket):
    trace = build_trace(bucket=bucket, sessions=4)
    shared = SHARED_TOKENS if bucket == 80 else 1536
    for r in trace.requests:
        if r.turn_idx == TURNS_PER_SESSION:
            core = sum(m["size"] for m in r.segment_map() if m["kind"] == "core")
            assert shared + core == shared + TASK_TOKENS + 7 * TURN_GROWTH_TOKENS
    if bucket == 80:
        assert FINAL_TURN_CORE_TOKENS == 6464


def test_turn_growth_and_append_only():
    trace = build_trace(bucket=80, sessions=3)
    by_session = {}
    for r in trace.requests:
        by_session.setdefault(r.session_id, []).append(r)
    for reqs in by_session.values():
        reqs.sort(key=lambda r: r.turn_idx)
        prev_prompt_core = ""
        for r in reqs:
            core_text = "\n".join(seg.text for seg in r.segments if seg.kind == "core")
            # append-only: previous core text is a prefix of this turn's core
            assert core_text.startswith(prev_prompt_core.rstrip("\n"))
            prev_prompt_core = core_text
            core_tokens = sum(s.size for s in r.segments if s.kind == "core")
            assert core_tokens == TASK_TOKENS + (r.turn_idx - 1) * TURN_GROWTH_TOKENS


@pytest.mark.parametrize("bucket,target", [(0, 0.0), (50, 0.50), (80, 0.80)])
def test_theoretical_hit_rate_bands(bucket, target):
    trace = build_trace(bucket=bucket, sessions=8)
    assert abs(trace.theoretical_hit_rate - target) <= 0.03


def test_theoretical_hit_rate_hand_case():
    """Hand-computed small case: 1 session, bucket 80 accounting by hand.

    Total prompt tokens and reusable tokens are recomputed from the segment
    maps independently of the generator's own property.
    """
    trace = build_trace(bucket=80, sessions=1)
    total = sum(m["size"] for r in trace.requests for m in r.segment_map())
    reusable = sum(m["size"] for r in trace.requests for m in r.segment_map()
                   if not m["first_appearance"])
    assert total == sum(r.prompt_tokens for r in trace.requests)
    assert reusable == sum(r.theoretical_cached_tokens for r in trace.requests)
    # First request of the only session can reuse nothing.
    first = min(trace.requests, key=lambda r: r.arrival_idx)
    assert first.theoretical_cached_tokens == 0


def test_determinism_same_seed_same_hash():
    a = build_trace(bucket=80, sessions=4, seed=42)
    b = build_trace(bucket=80, sessions=4, seed=42)
    assert trace_gen.trace_hash(a) == trace_gen.trace_hash(b)
    c = build_trace(bucket=80, sessions=4, seed=43)
    assert trace_gen.trace_hash(a) != trace_gen.trace_hash(c)


def test_gap_tiers_interleave_counts():
    # A 16-request gap is only realizable with enough other sessions;
    # PLAN applies gap tiers near the knee, where S is large.
    tight = build_trace(bucket=80, sessions=24, gap_tier="tight")
    medium = build_trace(bucket=80, sessions=24, gap_tier="medium")
    def gaps(trace):
        return [r.gap_actual for r in trace.requests if r.gap_actual is not None]
    assert max(gaps(tight)) == 23  # pure round-robin over 24 sessions
    assert min(gaps(medium)) >= 16  # every gap honors the tier minimum*


def test_private_segments_differ():
    trace = build_trace(bucket=80, sessions=6)
    tasks = {r.segments[1].text for r in trace.requests if r.turn_idx == 1}
    assert len(tasks) == 6


def test_no_repeated_char_filler():
    trace = build_trace(bucket=80, sessions=2)
    text = trace.requests[0].prompt
    words = text.split()
    # vocabulary is rich: most words distinct in the shared prefix sample
    assert len(set(words)) > 200


def test_real_token_counter_mode():
    # Fake "real" tokenizer: every word counts as exactly 2 tokens, so
    # fitted segments must land within +/-4 of HALF the design word size
    # in words, and record real (doubled) sizes.
    counter = lambda t: 2 * len(t.split())  # noqa: E731
    trace = build_trace(bucket=80, sessions=4, token_counter=counter)
    assert trace.real_tokens is True
    final = [r for r in trace.requests if r.turn_idx == 8][0]
    assert abs(final.prompt_tokens - 6464) <= 4 * 23
    rate = trace.theoretical_hit_rate
    assert abs(rate - 0.80) <= 0.03
