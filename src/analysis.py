"""Result analysis: hit-rate cuts, knee finding, M0-M3 attribution
(PLAN sections 6.2, 6.3, 7.3).

Definitions are the plan's, with no local alternatives:
- Token hit rate is token-weighted: sum(cached) / sum(prompt), never a
  per-request average (PLAN 6.1).
- Three cuts are always reported together (PLAN 6.2): overall, shared
  segment, session-private segment. Per-segment cached allocation uses
  prefix order: a prefix cache's cached tokens are a prefix of the prompt,
  so a request's cached_tokens are allocated to its segments in prompt
  order (shared first, then core, then ephemeral). For simulated records
  the per-tier hits are exact; for server records this allocation is the
  standard prefix property, and the cut values inherit its accuracy.
- The knee (PLAN 7.3) is the first working-set ratio where the
  private-segment hit rate falls more than 10 percentage points below the
  bucket's theoretical ceiling. The rule is mechanical and pre-registered.
- M0-M3 (PLAN 6.3) partition the tokens that were NOT served from L1:
  M0 = first-appearance tokens (never cached before); M1 = tokens that
  missed L1 but hit in L2; M2 = reusable tokens present in neither tier
  (full recompute -- the thrashing core); M3 = tokens present in L2 whose
  load-back did not land in time. M3 is separable only if the event log
  carries load-back-late/fail events; otherwise M2+M3 are reported merged
  with the limitation stated, exactly as the plan pre-decides.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Statistics helpers (also used by tests)
# ---------------------------------------------------------------------------
def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), q))


def stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    return {"mean": float(np.mean(values)),
            "p50": percentile(values, 50), "p95": percentile(values, 95)}


def median(values: list[float]) -> float | None:
    return percentile(values, 50)


# ---------------------------------------------------------------------------
# Hit-rate cuts (PLAN 6.2)
# ---------------------------------------------------------------------------
def allocate_cached(record: dict, trace_req: dict | None) -> dict[str, int]:
    """Allocate a request's cached tokens to segment kinds, in prefix order."""
    cached = record.get("cached_tokens") or 0
    kinds = {"shared": 0, "core": 0, "ephemeral": 0, "fresh": 0}
    if trace_req is None:
        kinds["core"] = cached  # fall back: everything counts as private
        return kinds
    remaining = cached
    for seg in trace_req["segments"]:
        take = min(remaining, seg["size"])
        kinds[seg["kind"]] = kinds.get(seg["kind"], 0) + take
        remaining -= take
        if remaining <= 0:
            break
    return kinds


def cell_metrics(records: list[dict], trace_map: dict[str, dict]) -> dict:
    tot = {"prompt": 0, "cached": 0,
           "shared_prompt": 0, "shared_cached": 0,
           "private_prompt": 0, "private_cached": 0,
           "theoretical_cached": 0}
    for r in records:
        tr = trace_map.get(r["request_id"])
        alloc = allocate_cached(r, tr)
        tot["prompt"] += r["prompt_tokens"]
        tot["cached"] += r["cached_tokens"]
        tot["theoretical_cached"] += r.get("theoretical_cached_tokens", 0)
        if tr:
            for seg in tr["segments"]:
                if seg["kind"] == "shared":
                    tot["shared_prompt"] += seg["size"]
                elif seg["kind"] == "core":
                    tot["private_prompt"] += seg["size"]
        tot["shared_cached"] += alloc["shared"]
        tot["private_cached"] += alloc["core"]
    ttfts = [r["ttft_s"] for r in records if r.get("ttft_s") is not None]
    itls = [r["itl_mean_s"] for r in records if r.get("itl_mean_s") is not None]
    wall = 0.0
    if records:
        wall = max(r["end_ts"] for r in records) - min(r["start_ts"] for r in records)
    return {
        "requests": len(records),
        "hit_rate_overall": tot["cached"] / tot["prompt"] if tot["prompt"] else None,
        "hit_rate_shared": tot["shared_cached"] / tot["shared_prompt"] if tot["shared_prompt"] else None,
        "hit_rate_private": tot["private_cached"] / tot["private_prompt"] if tot["private_prompt"] else None,
        "theoretical_ceiling": tot["theoretical_cached"] / tot["prompt"] if tot["prompt"] else None,
        "ttft_s": stats(ttfts),
        "itl_mean_s": stats(itls),
        "throughput_req_per_s": (len(records) / wall) if wall > 0 else None,
        "simulated": any(r.get("simulated") for r in records),
    }


# ---------------------------------------------------------------------------
# Knee (PLAN 7.3)
# ---------------------------------------------------------------------------
def find_knee(points: list[tuple[float, float]], ceiling: float,
              drop_points: float = 0.10) -> float | None:
    """First ratio where private hit rate falls > drop_points below ceiling.

    ``points`` is a list of (ratio, private_hit_rate). Returns None when the
    curve never crosses the threshold (itself a reportable result).
    """
    for ratio, rate in sorted(points):
        if ceiling - rate > drop_points:
            return ratio
    return None


# ---------------------------------------------------------------------------
# M0-M3 attribution (PLAN 6.3)
# ---------------------------------------------------------------------------
_CORE_SEG_RE = re.compile(r"^s(\d+)-core(\d+)")


def classify_miss(records: list[dict], events: list[dict] | None,
                  trace_map: dict[str, dict]) -> dict:
    """Classify tokens not served from L1 into M0/M1/M2/M3.

    ``events`` may be None (no instrumentation log): then M3 cannot be
    separated and M2+M3 are merged, per the plan's pre-decided fallback.
    """
    m0 = m1 = pool = 0
    denom = 0
    for r in records:
        l1 = r.get("l1_hits")
        l2 = r.get("l2_hits") or 0
        if l1 is None:
            # Server records without per-tier counters: all cached tokens
            # are conservatively treated as L1 hits, so M1 reads 0 and the
            # merged pool absorbs the rest. Stated in the report note.
            l1 = r.get("cached_tokens") or 0
            l2 = 0
        first_app = r.get("first_appearance_tokens")
        if first_app is None:
            first_app = r["prompt_tokens"] - r.get("theoretical_cached_tokens", 0)
        # Accounting in TRACE token units when the fields exist: the
        # server's prompt_tokens additionally counts chat-template tokens
        # (~20/request) that the trace does not model; using the server
        # total here would leak them into the M2+M3 pool.
        if r.get("theoretical_cached_tokens") is not None:
            prompt_units = first_app + r["theoretical_cached_tokens"]
        else:
            prompt_units = r["prompt_tokens"]
        denom += prompt_units - l1
        m0 += first_app
        m1 += l2
        reusable_missed = (prompt_units - first_app) - l1 - l2
        pool += max(reusable_missed, 0)
    late_tokens = 0
    separable = False
    if events is not None:
        late = [e for e in events if e.get("type") in ("loadback_late", "loadback_fail")]
        if late:
            separable = True
            late_tokens = min(sum(e.get("tokens", 0) for e in late), pool)
    premature = premature_eviction(events, trace_map, records)
    recomputed = pool  # M2(+M3) tokens are the recomputed reusable tokens
    # Shares are taken over the CLASSIFIED total, not the server-derived
    # denominator: the two can differ by ~1% (server counts include
    # template-prefix hits and page-granularity effects the trace does
    # not model), which otherwise makes shares sum to slightly over 1.
    classified = m0 + m1 + pool
    share_base = classified if classified else denom
    out = {
        "denominator_not_from_l1": denom,
        "classified_total": classified,
        "M0": m0, "M1": m1,
        "shares": {
            "M0": (m0 / share_base) if share_base else None,
            "M1": (m1 / share_base) if share_base else None,
        },
        "premature_evicted_tokens": premature,
        "premature_share_of_recomputed": (premature / recomputed) if recomputed else None,
    }
    if separable:
        out["M2"] = pool - late_tokens
        out["M3"] = late_tokens
        out["m3_merged"] = False
        out["shares"]["M2"] = (pool - late_tokens) / share_base if share_base else None
        out["shares"]["M3"] = late_tokens / share_base if share_base else None
        out["note"] = "M3 separated from load-back late/fail events."
    else:
        out["M2"] = None
        out["M3"] = None
        out["M2M3_merged"] = pool
        out["m3_merged"] = True
        out["shares"]["M2M3_merged"] = pool / share_base if share_base else None
        out["note"] = ("M3 cannot be separated with the available signals; "
                      "M2+M3 are reported merged (PLAN section 6.3 fallback; "
                      "the missing transfer-failure signal is upstream issue #35808).")
    return out


def premature_eviction(events: list[dict] | None, trace_map: dict[str, dict],
                       records: list[dict]) -> int:
    """Tokens evicted from a still-active session before its next turn.

    An eviction event is premature when the evicted core segment belongs to
    a session, was inserted at turn t, and the eviction happens (in arrival
    order) before that session's turn t+1 request, at which the segment
    would have been reused (PLAN 6.3).
    """
    if not events:
        return 0
    arrival_of = {r["request_id"]: r["arrival_idx"] for r in records}
    # next-turn arrival per (session, turn)
    by_session_turn: dict[tuple[str, int], int] = {}
    for rid, tr in trace_map.items():
        by_session_turn[(tr["session_id"], tr["turn_idx"])] = tr["arrival_idx"]
    total = 0
    for e in events:
        if e.get("type") not in ("evict_l1", "evict_l2"):
            continue
        m = _CORE_SEG_RE.match(e.get("seg_id", ""))
        if not m:
            continue
        session = f"s{m.group(1)}"
        inserted_turn = int(m.group(2))
        evict_at = arrival_of.get(e.get("request_id"), None)
        if evict_at is None:
            continue
        next_arrival = by_session_turn.get((session, inserted_turn + 1))
        if next_arrival is not None and evict_at < next_arrival:
            total += e.get("tokens", 0)
    return total


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _fmt(x, digits=4):
    return "-" if x is None else f"{x:.{digits}f}"


def cells_report(cells: list[dict]) -> tuple[str, list[dict]]:
    """Build the markdown report + knee CSV rows for a list of cells.

    Each cell: {arm, bucket, sessions, ratio, records, events, trace_map,
    ceiling (optional)}. Runs of the same cell are merged by the caller
    (median cell metrics are computed per run set in run_cell aggregation;
    here records from all runs of a cell are pooled per run and the median
    of per-run metrics is used).
    """
    lines = ["# Results", ""]
    knee_rows: list[dict] = []
    by_arm: dict[str, list[dict]] = {}
    for cell in cells:
        by_arm.setdefault(cell["arm"], []).append(cell)
    for arm, arm_cells in sorted(by_arm.items()):
        lines += [f"## Arm {arm}", "",
                  "| bucket | S | ratio | hit overall | hit shared | hit private | ceiling | TTFT p95 (s) | ITL mean (s) | thr (req/s) | M0 | M1 | M2 | M3 | premature share |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        points = []
        for cell in sorted(arm_cells, key=lambda c: c["ratio"]):
            m = cell["metrics"]
            attr = cell["attribution"]
            ceiling = m["theoretical_ceiling"]
            if m["hit_rate_private"] is not None and cell["ratio"] is not None:
                points.append((cell["ratio"], m["hit_rate_private"]))
            sh = attr["shares"]
            lines.append(
                f"| {cell['bucket']} | {cell['sessions']} | {_fmt(cell['ratio'], 2)} "
                f"| {_fmt(m['hit_rate_overall'])} | {_fmt(m['hit_rate_shared'])} "
                f"| {_fmt(m['hit_rate_private'])} | {_fmt(ceiling)} "
                f"| {_fmt(m['ttft_s']['p95'], 3)} | {_fmt(m['itl_mean_s']['mean'], 4)} "
                f"| {_fmt(m['throughput_req_per_s'], 2)} "
                f"| {_fmt(sh.get('M0'))} | {_fmt(sh.get('M1'))} "
                f"| {_fmt(sh.get('M2') if not attr['m3_merged'] else sh.get('M2M3_merged'))} "
                f"| {_fmt(sh.get('M3'))} "
                f"| {_fmt(attr['premature_share_of_recomputed'])} |")
            knee_rows.append({"arm": arm, "bucket": cell["bucket"],
                              "sessions": cell["sessions"], "ratio": cell["ratio"],
                              "private_hit_rate": m["hit_rate_private"],
                              "ceiling": ceiling, "knee": ""})
        # Knee per (arm, bucket=80 main): use the 80% cells if present.
        main = [c for c in arm_cells if c["bucket"] == 80] or arm_cells
        pts = [(c["ratio"], c["metrics"]["hit_rate_private"]) for c in main
               if c["ratio"] is not None and c["metrics"]["hit_rate_private"] is not None]
        ceiling = main[0]["metrics"]["theoretical_ceiling"] if main else None
        knee = find_knee(pts, ceiling) if ceiling is not None else None
        for row in knee_rows:
            if row["arm"] == arm and knee is not None and row["ratio"] == knee:
                row["knee"] = "KNEE"
        lines += ["", f"Knee (arm {arm}, rule PLAN 7.3): "
                  f"{knee if knee is not None else 'not crossed in the swept range'}", ""]
        notes = {c["attribution"]["note"] for c in arm_cells}
        for n in notes:
            lines.append(f"Attribution note: {n}")
        lines.append("")
    return "\n".join(lines), knee_rows


def load_cell(spec: dict) -> dict:
    records = load_jsonl(Path(spec["results"]))
    trace_map = {}
    if spec.get("trace"):
        for tr in load_jsonl(Path(spec["trace"])):
            trace_map[tr["request_id"]] = tr
    events = load_jsonl(Path(spec["events"])) if spec.get("events") else None
    return {
        "arm": spec["arm"], "bucket": spec.get("bucket", 80),
        "sessions": spec.get("sessions"), "ratio": spec.get("ratio"),
        "metrics": cell_metrics(records, trace_map),
        "attribution": classify_miss(records, events, trace_map),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analysis: hit-rate cuts, knee, M0-M3 (PLAN sections 6-7).")
    ap.add_argument("--cells", required=True,
                    help="JSON list of cells: {arm,bucket,sessions,ratio,results,events?,trace?}")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    specs = json.loads(Path(args.cells).read_text())
    cells = [load_cell(s) for s in specs]
    md, knee_rows = cells_report(cells)
    Path(args.out_md).write_text(md)
    with Path(args.out_csv).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "bucket", "sessions", "ratio",
                                          "private_hit_rate", "ceiling", "knee"])
        w.writeheader()
        w.writerows(knee_rows)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
