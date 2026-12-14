"""Increment B: idle-triggered demote policy (PLAN section 9).

This module is deliberately decoupled from SGLang: it implements the
policy's core logic against a small cache interface, so the logic can be
behavior-tested locally against the simulated cache (src/simcache.py).
docs/increment-b-integration.md describes how the same logic attaches to
the pinned SGLang UnifiedRadixCache eviction path in Week 3, and which
symbols must be verified against the pinned source first (Appendix A).

The design, per PLAN section 9.1:
- Trigger: a per-session idle counter counts *other sessions' requests*
  admitted since this session's last request. Crossing threshold N marks
  the session idle.
- Action, in strict order: (1) write the session's L1-resident private
  segments through to L2 and confirm success; (2) only then release L1.
  (3) If the write fails, the L1 copy is kept -- demote must never be a
  path to data loss.
- Cap: the total volume held under demote management is capped at a fixed
  fraction of L1 capacity. cap = 0 degenerates to the baseline (no demote
  ever happens), which is the PLAN section 9.3 degeneracy ablation cell.
- Ablation switches (PLAN section 9.3): full on; full off; trigger-only
  (idle detection recorded, no data movement); action-only (demote applied
  to eviction candidates instead of on the idle trigger).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class CacheInterface(Protocol):
    """The only cache surface the policy is allowed to touch."""

    l1_capacity: int

    def resident_l1_segments(self, session_id: str) -> list[str]: ...
    def segment_size(self, seg_id: str) -> int: ...
    def write_through(self, seg_id: str) -> bool: ...
    def release_l1(self, seg_id: str) -> bool: ...
    def managed_tokens(self) -> int: ...


@dataclass
class DemoteConfig:
    threshold_n: int = 16          # idle counter trigger (interleaved requests)
    cap_fraction: float = 0.25     # max share of L1 under demote management
    enabled: bool = True           # full off when False
    trigger_only: bool = False     # ablation: detect idle, move nothing
    action_only: bool = False      # ablation: demote on eviction, not on idle

    def __post_init__(self) -> None:
        if self.trigger_only and self.action_only:
            raise ValueError("trigger_only and action_only are mutually exclusive")


@dataclass
class DemoteEvent:
    type: str                      # demoted | would_demote | demote_failed_kept_l1 | cap_blocked
    session_id: str
    seg_id: str
    tokens: int


@dataclass
class DemotePolicy:
    cache: CacheInterface
    config: DemoteConfig = field(default_factory=DemoteConfig)
    idle_counters: dict[str, int] = field(default_factory=dict)
    events: list[DemoteEvent] = field(default_factory=list)

    # -- session lifecycle ----------------------------------------------------
    def register_session(self, session_id: str) -> None:
        self.idle_counters.setdefault(session_id, 0)

    def close_session(self, session_id: str) -> None:
        self.idle_counters.pop(session_id, None)

    # -- core action ------------------------------------------------------------
    def _demote_segment(self, session_id: str, seg_id: str) -> None:
        size = self.cache.segment_size(seg_id)
        if self.config.trigger_only:
            self.events.append(DemoteEvent("would_demote", session_id, seg_id, size))
            return
        cap_tokens = int(self.config.cap_fraction * self.cache.l1_capacity)
        if self.cache.managed_tokens() + size > cap_tokens:
            self.events.append(DemoteEvent("cap_blocked", session_id, seg_id, size))
            return
        # Order guarantee (PLAN 9.1): write-through first, confirmed;
        # release L1 only on success; failure keeps the L1 copy.
        if self.cache.write_through(seg_id):
            self.cache.release_l1(seg_id)
            self.events.append(DemoteEvent("demoted", session_id, seg_id, size))
        else:
            self.events.append(DemoteEvent("demote_failed_kept_l1", session_id, seg_id, size))

    def demote_session(self, session_id: str) -> None:
        for seg_id in self.cache.resident_l1_segments(session_id):
            self._demote_segment(session_id, seg_id)

    # -- hooks ------------------------------------------------------------------
    def observe_request(self, session_id: str) -> list[str]:
        """Call when a request from ``session_id`` is admitted/completes.

        Increments every other live session's idle counter, resets the
        caller's, and fires the demote action for sessions crossing the
        threshold. Returns the session ids that triggered.
        """
        self.register_session(session_id)
        triggered: list[str] = []
        for sid in list(self.idle_counters):
            if sid == session_id:
                self.idle_counters[sid] = 0
            else:
                self.idle_counters[sid] += 1
                if (self.config.enabled and not self.config.action_only
                        and self.idle_counters[sid] == self.config.threshold_n):
                    triggered.append(sid)
        for sid in triggered:
            self.demote_session(sid)
        return triggered

    def on_eviction_candidate(self, session_id: str, seg_id: str) -> None:
        """Action-only ablation hook: demote a segment the base policy was
        about to evict, instead of waiting for the idle trigger."""
        if not (self.config.enabled and self.config.action_only):
            return
        self._demote_segment(session_id, seg_id)
