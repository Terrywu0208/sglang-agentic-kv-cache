"""Simulated two-tier (L1/L2) segment cache (PLAN sections 3 and 6).

This is a *simulation* backend used by the harness dry-run mode and by the
demote-policy behavior tests. It is not SGLang and its timings are synthetic
(deterministic functions of token counts); every record it produces is
marked ``simulated`` so its numbers can never enter a formal table
(PLAN section 6.4 rule 9).

Model, deliberately segment-granular (the trace's segment map is the unit
the real radix tree would share):
- L1 and L2 are LRU stores keyed by segment id, capacities in tokens.
- A request walks its segments in prompt order. A segment hits in L1, or in
  L2 (a load-back: the segment is copied into L1, evicting LRU entries; the
  L2 copy stays), or misses (recomputed, then inserted into L1 and -- the
  project's locked write policy is write-through -- into L2 as well).
- Evictions from both tiers and load-backs are emitted as events, in the
  shape the M0-M3 attribution (PLAN section 6.3) consumes.

The class also implements the cache interface the demote policy
(PLAN section 9) needs: ``write_through`` (ensure an L2 copy; False on
failure) and ``release_l1`` (free the L1 copy only).
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class SimResult:
    l1_hits: int = 0
    l2_hits: int = 0
    recomputed: int = 0
    ttft_s: float = 0.0
    itl_mean_s: float = 0.0
    itl_p95_s: float = 0.0
    events: list[dict] = field(default_factory=list)


class SimulatedCache:
    """Two-tier LRU segment cache with write-through insertion."""

    def __init__(self, l1_capacity: int, l2_capacity: int, seed: int = 7,
                 base_ttft_s: float = 0.005, recompute_ms_per_token: float = 0.02,
                 loadback_ms_per_token: float = 0.004, itl_s: float = 0.012):
        self.l1_capacity = l1_capacity
        self.l2_capacity = l2_capacity
        self.l1: OrderedDict[str, int] = OrderedDict()   # seg_id -> size
        self.l2: OrderedDict[str, int] = OrderedDict()
        self.owner: dict[str, str | None] = {}           # seg_id -> session_id
        self.demoted: set[str] = set()                   # seg_ids demoted by policy
        self._rng = random.Random(seed)
        self.base_ttft_s = base_ttft_s
        self.recompute_ms_per_token = recompute_ms_per_token
        self.loadback_ms_per_token = loadback_ms_per_token
        self.itl_s = itl_s
        self.events: list[dict] = []

    # -- internal helpers ---------------------------------------------------
    @staticmethod
    def _used(store: OrderedDict[str, int]) -> int:
        return sum(store.values())

    def _evict_until(self, store: OrderedDict[str, int], capacity: int,
                     need: int, tier: str, events: list[dict]) -> None:
        while store and self._used(store) + need > capacity:
            seg_id, size = store.popitem(last=False)  # LRU first
            self.demoted.discard(seg_id)
            events.append({"type": f"evict_{tier}", "seg_id": seg_id,
                           "session_id": self.owner.get(seg_id), "tokens": size})

    def _insert(self, store: OrderedDict[str, int], capacity: int,
                seg_id: str, size: int, tier: str, events: list[dict]) -> bool:
        if size > capacity:
            return False
        if seg_id in store:
            store.move_to_end(seg_id)
            return True
        self._evict_until(store, capacity, size, tier, events)
        store[seg_id] = size
        return True

    # -- demote-policy interface (PLAN section 9) ----------------------------
    def resident_l1_segments(self, session_id: str) -> list[str]:
        return [seg for seg in self.l1 if self.owner.get(seg) == session_id]

    def segment_size(self, seg_id: str) -> int:
        return self.l1.get(seg_id) or self.l2.get(seg_id) or 0

    def write_through(self, seg_id: str) -> bool:
        """Ensure an L2 copy of the segment exists. False if it cannot be made."""
        if seg_id in self.l2:
            self.l2.move_to_end(seg_id)
            return True
        if seg_id not in self.l1:
            return False
        ok = self._insert(self.l2, self.l2_capacity, seg_id,
                          self.l1[seg_id], "l2", [])
        return ok

    def release_l1(self, seg_id: str) -> bool:
        if seg_id in self.l1:
            del self.l1[seg_id]
            self.demoted.add(seg_id)
            return True
        return False

    def managed_tokens(self) -> int:
        """Tokens currently held under demote management (in L2, demoted)."""
        return sum(self.l2[s] for s in self.demoted if s in self.l2)

    def is_demoted(self, seg_id: str) -> bool:
        return seg_id in self.demoted and seg_id not in self.l1

    # -- main entry -----------------------------------------------------------
    def process(self, request: dict) -> SimResult:
        """Process one trace request record; returns hits and synthetic timing."""
        events: list[dict] = []
        res = SimResult(events=events)
        sid = request["session_id"]
        for seg in request["segments"]:
            seg_id, size = seg["seg_id"], seg["size"]
            if seg["kind"] == "ephemeral":
                # Never reused by construction; a real engine would insert
                # and quickly evict it. Modelled as always recomputed and
                # not inserted, which keeps the dry-run cache state focused
                # on reusable segments. (Documented simplification.)
                res.recomputed += size
                continue
            self.owner.setdefault(seg_id, None if seg_id == "shared" else sid)
            if seg_id in self.l1:
                self.l1.move_to_end(seg_id)
                res.l1_hits += size
            elif seg_id in self.l2:
                self.l2.move_to_end(seg_id)
                res.l2_hits += size
                events.append({"type": "loadback", "seg_id": seg_id,
                               "session_id": sid, "tokens": size,
                               "request_id": request["request_id"]})
                self._insert(self.l1, self.l1_capacity, seg_id, size, "l1", events)
            else:
                res.recomputed += size
                self._insert(self.l1, self.l1_capacity, seg_id, size, "l1", events)
                self._insert(self.l2, self.l2_capacity, seg_id, size, "l2", events)
        jitter = self._rng.uniform(0.95, 1.05)
        res.ttft_s = (self.base_ttft_s
                      + res.recomputed * self.recompute_ms_per_token / 1000.0
                      + res.l2_hits * self.loadback_ms_per_token / 1000.0) * jitter
        itl_jitter = self._rng.uniform(0.9, 1.3)
        res.itl_mean_s = self.itl_s * itl_jitter
        res.itl_p95_s = self.itl_s * itl_jitter * 1.4
        res.events = events
        self.events.extend(events)
        return res
