"""Open-loop benchmark harness (PLAN sections 5.5, 6.1, 6.4).

Replays a frozen trace (src/trace_gen.py output) against a backend and
records per-request timing and cache outcomes as JSONL plus a summary JSON.

Backends:
- HTTP: an SGLang OpenAI-compatible endpoint. Requests are submitted in
  trace arrival order from a thread pool (open-loop: submission does not
  wait for earlier requests to finish). Responses are streamed; TTFT is
  the time to the first content chunk, ITL is measured between chunks.
  ``cached_tokens`` is taken from the server's usage report when present;
  otherwise it is estimated from the trace's segment map and the record is
  marked ``cached_source = "segment_map_estimate"`` (an upper bound, never
  presented as a server measurement). If the server cannot be reached, the
  harness raises and exits non-zero -- it never fabricates data.
- Simulated (``--dry-run``): the deterministic two-tier simulator in
  src/simcache.py. Every record and the summary are marked
  ``simulated: true``; dry-run output validates the harness -> analysis
  data flow without a GPU and must never enter a formal table
  (PLAN section 6.4 rule 9).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .simcache import SimulatedCache


class HarnessError(RuntimeError):
    pass


def load_trace(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records.sort(key=lambda r: r["arrival_idx"])
    return records


def _percentiles(values: list[float]) -> dict:
    import numpy as np
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    a = np.array(values)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95))}


# ---------------------------------------------------------------------------
# Simulated backend (dry run)
# ---------------------------------------------------------------------------
def run_simulated(trace: list[dict], l1_tokens: int, l2_tokens: int,
                  seed: int = 7) -> tuple[list[dict], list[dict]]:
    cache = SimulatedCache(l1_tokens, l2_tokens, seed=seed)
    records, events = [], []
    clock = 0.0
    for req in trace:
        res = cache.process(req)
        cached = res.l1_hits + res.l2_hits
        records.append({
            "request_id": req["request_id"],
            "session_id": req["session_id"],
            "turn_idx": req["turn_idx"],
            "arrival_idx": req["arrival_idx"],
            "prompt_tokens": req["prompt_tokens"],
            "cached_tokens": cached,
            "cached_source": "simulated",
            "l1_hits": res.l1_hits,
            "l2_hits": res.l2_hits,
            "first_appearance_tokens": req["prompt_tokens"] - req["theoretical_cached_tokens"],
            "theoretical_cached_tokens": req["theoretical_cached_tokens"],
            "ttft_s": round(res.ttft_s, 6),
            "itl_mean_s": round(res.itl_mean_s, 6),
            "itl_p95_s": round(res.itl_p95_s, 6),
            "output_tokens": req["output_tokens"],
            "start_ts": round(clock, 6),
            "end_ts": round(clock + res.ttft_s + res.itl_mean_s * req["output_tokens"], 6),
            "status": "ok",
            "simulated": True,
        })
        clock += res.ttft_s + res.itl_mean_s * req["output_tokens"]
        for ev in res.events:
            events.append({**ev, "request_id": req["request_id"]})
    return records, events


# ---------------------------------------------------------------------------
# HTTP backend (real SGLang server)
# ---------------------------------------------------------------------------
def _run_one_http(base_url: str, req: dict, timeout_s: float) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": req["prompt"]}],
        "max_tokens": req["output_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # SGLang session tagging (PLAN section 2.4): top-level session_id.
        # VERIFIED in 1.0.0 source (entrypoints/openai/protocol.py).
        "session_id": req["session_id"],
        # VERIFIED in 1.0.0 source (protocol.py SglExt; serving_chat.py):
        # makes streamed chunks carry sglext.cached_tokens_details with
        # the per-tier split {device, host} that M0-M3 attribution needs.
        "return_cached_tokens_details": True,
    }
    start = time.perf_counter()
    first_token_at: float | None = None
    token_times: list[float] = []
    usage: dict = {}
    tier_split: dict = {}
    try:
        with requests.post(url, json=payload, stream=True, timeout=timeout_s) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                sglext = chunk.get("sglext") or {}
                if isinstance(sglext, dict) and sglext.get("cached_tokens_details"):
                    tier_split = sglext["cached_tokens_details"]
                choices = chunk.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    token_times.append(now)
    except requests.RequestException as e:
        raise HarnessError(f"request {req['request_id']} failed against {url}: {e}") from e
    end = time.perf_counter()
    if first_token_at is None:
        raise HarnessError(f"request {req['request_id']}: no content tokens streamed")
    itls = [b - a for a, b in zip(token_times, token_times[1:])]
    prompt_tokens = usage.get("prompt_tokens", req["prompt_tokens"])
    cached = None
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        cached = int(details["cached_tokens"])
    elif usage.get("cached_tokens") is not None:
        cached = int(usage["cached_tokens"])
    if cached is not None:
        cached_source = "server"
    else:
        # Upper-bound estimate from the segment map; labelled as such.
        cached = req["theoretical_cached_tokens"]
        cached_source = "segment_map_estimate"
    return {
        "request_id": req["request_id"],
        "session_id": req["session_id"],
        "turn_idx": req["turn_idx"],
        "arrival_idx": req["arrival_idx"],
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "cached_source": cached_source,
        # Per-tier split from sglext.cached_tokens_details (server-reported);
        # stays None when the server did not return it (never estimated).
        "l1_hits": int(tier_split["device"]) if tier_split.get("device") is not None else None,
        "l2_hits": int(tier_split["host"]) if tier_split.get("host") is not None else None,
        "first_appearance_tokens": req["prompt_tokens"] - req["theoretical_cached_tokens"],
        "theoretical_cached_tokens": req["theoretical_cached_tokens"],
        "ttft_s": round(first_token_at - start, 6),
        "itl_mean_s": round(sum(itls) / len(itls), 6) if itls else None,
        "itl_p95_s": round(_percentiles(itls)["p95"], 6) if itls else None,
        "output_tokens": usage.get("completion_tokens", req["output_tokens"]),
        "start_ts": round(start, 6),
        "end_ts": round(end, 6),
        "status": "ok",
        "simulated": False,
    }


def assert_server_cached(records: list[dict]) -> None:
    """Formal-mode guard: every record's cached-token count must come
    from the server. A single estimated record invalidates the cell —
    this guard exists because arm A's first screening batch silently
    fell back to theoretical estimates when the server was launched
    without --enable-cache-report (docs/w2-calibration.md)."""
    bad = [r["request_id"] for r in records
           if r.get("cached_source") != "server"]
    if bad:
        raise HarnessError(
            f"{len(bad)}/{len(records)} records have no server-reported "
            f"cached-token count (first: {bad[0]}). The server was "
            "probably launched without --enable-cache-report. Estimated "
            "records are not formal evidence; fix the launch flags.")


def run_http(trace: list[dict], base_url: str, concurrency: int = 16,
             timeout_s: float = 600.0) -> list[dict]:
    # Fail fast and clearly if the server is not there (no fabricated data).
    try:
        probe = requests.get(base_url.rstrip("/") + "/v1/models", timeout=10)
        probe.raise_for_status()
    except requests.RequestException as e:
        raise HarnessError(
            f"cannot reach SGLang endpoint at {base_url} ({e}). "
            "Start the server first (see src/run_cell.py); no data was recorded.") from e
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(lambda r: _run_one_http(base_url, r, timeout_s), trace))
    records.sort(key=lambda r: r["arrival_idx"])
    return records


# ---------------------------------------------------------------------------
# Summary + CLI
# ---------------------------------------------------------------------------
def summarize(records: list[dict], simulated: bool) -> dict:
    ttfts = [r["ttft_s"] for r in records if r.get("ttft_s") is not None]
    total_prompt = sum(r["prompt_tokens"] for r in records)
    total_cached = sum(r["cached_tokens"] for r in records)
    wall = (max(r["end_ts"] for r in records) - min(r["start_ts"] for r in records)) if records else 0.0
    return {
        "requests": len(records),
        "simulated": simulated,
        "ttft_s": _percentiles(ttfts),
        "token_hit_rate": (total_cached / total_prompt) if total_prompt else None,
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "throughput_req_per_s": (len(records) / wall) if wall > 0 else None,
    }


def write_results(records: list[dict], events: list[dict], out_path: Path,
                  summary: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    if events:
        ev_path = out_path.with_name("events.jsonl")
        with ev_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open-loop replay harness (PLAN section 6).")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://localhost:30000",
                    help="SGLang OpenAI-compatible endpoint (real mode)")
    ap.add_argument("--dry-run", action="store_true",
                    help="use the simulated backend; output is marked simulated")
    ap.add_argument("--l1-tokens", type=int, default=90000)
    ap.add_argument("--l2-tokens", type=int, default=180000)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args(argv)
    trace = load_trace(Path(args.trace))
    try:
        if args.dry_run:
            records, events = run_simulated(trace, args.l1_tokens, args.l2_tokens)
            summary = summarize(records, simulated=True)
        else:
            records = run_http(trace, args.base_url, args.concurrency)
            events = []
            summary = summarize(records, simulated=False)
    except HarnessError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    write_results(records, events, Path(args.out), summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
