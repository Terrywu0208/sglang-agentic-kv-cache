"""Increment B policy behavior (PLAN section 9): trigger, ordering
guarantee, failure-keeps-L1, cap, and ablation switches."""
from src.demote_policy import DemoteConfig, DemotePolicy
from src.simcache import SimulatedCache


def _cache_with_session(l1=100_000, l2=200_000, fail_write=False):
    cache = SimulatedCache(l1, l2)
    # Insert two private segments for session s0 directly.
    cache.owner["s0-core1"] = "s0"
    cache.owner["s0-core2"] = "s0"
    cache.l1["s0-core1"] = 1000
    cache.l1["s0-core2"] = 2000
    if fail_write:
        def failing_write(seg_id):
            return False
        cache.write_through = failing_write  # type: ignore[method-assign]
    return cache


def test_trigger_fires_at_threshold():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(threshold_n=4, cap_fraction=1.0))
    pol.register_session("s0")
    pol.register_session("s1")
    triggered = []
    for _ in range(4):
        triggered = pol.observe_request("s1")  # s1's requests idle s0
    assert triggered == ["s0"]
    demoted = [e for e in pol.events if e.type == "demoted"]
    assert {e.seg_id for e in demoted} == {"s0-core1", "s0-core2"}
    # L1 released, L2 copies exist.
    assert "s0-core1" not in cache.l1 and "s0-core1" in cache.l2


def test_no_trigger_before_threshold():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(threshold_n=4, cap_fraction=1.0))
    pol.register_session("s0")
    for _ in range(3):
        assert pol.observe_request("s1") == []
    assert not [e for e in pol.events if e.type == "demoted"]


def test_write_failure_keeps_l1():
    cache = _cache_with_session(fail_write=True)
    pol = DemotePolicy(cache, DemoteConfig(threshold_n=1, cap_fraction=1.0))
    pol.demote_session("s0")
    failed = [e for e in pol.events if e.type == "demote_failed_kept_l1"]
    assert len(failed) == 2
    assert "s0-core1" in cache.l1 and "s0-core2" in cache.l1  # nothing released


def test_write_happens_before_release():
    cache = _cache_with_session()
    order = []
    orig_write, orig_release = cache.write_through, cache.release_l1
    def write(seg):
        order.append(("write", seg))
        return orig_write(seg)
    def release(seg):
        order.append(("release", seg))
        return orig_release(seg)
    cache.write_through, cache.release_l1 = write, release  # type: ignore[method-assign]
    pol = DemotePolicy(cache, DemoteConfig(cap_fraction=1.0))
    pol.demote_session("s0")
    for seg in ("s0-core1", "s0-core2"):
        assert order.index(("write", seg)) < order.index(("release", seg))


def test_cap_blocks_and_cap_zero_degenerates():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(cap_fraction=0.0))
    pol.demote_session("s0")
    assert [e.type for e in pol.events] == ["cap_blocked", "cap_blocked"]
    assert "s0-core1" in cache.l1  # degenerate == baseline arm C behavior

    cache2 = _cache_with_session()
    pol2 = DemotePolicy(cache2, DemoteConfig(cap_fraction=0.015))  # cap 1500 tokens
    pol2.demote_session("s0")
    types = [e.type for e in pol2.events]
    assert types.count("demoted") == 1 and types.count("cap_blocked") == 1


def test_ablation_full_off_does_nothing():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(threshold_n=1, enabled=False))
    pol.register_session("s0")
    assert pol.observe_request("s1") == []
    assert pol.events == []
    assert "s0-core1" in cache.l1


def test_ablation_trigger_only_moves_nothing():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(trigger_only=True))
    pol.demote_session("s0")
    assert [e.type for e in pol.events] == ["would_demote", "would_demote"]
    assert "s0-core1" in cache.l1 and "s0-core1" not in cache.l2


def test_ablation_action_only_uses_eviction_hook():
    cache = _cache_with_session()
    pol = DemotePolicy(cache, DemoteConfig(action_only=True, cap_fraction=1.0))
    pol.register_session("s0")
    # Idle trigger must NOT fire in action-only mode.
    for _ in range(20):
        assert pol.observe_request("s1") == []
    assert not pol.events
    pol.on_eviction_candidate("s0", "s0-core1")
    assert [e.type for e in pol.events] == ["demoted"]
    assert "s0-core1" not in cache.l1 and "s0-core1" in cache.l2
