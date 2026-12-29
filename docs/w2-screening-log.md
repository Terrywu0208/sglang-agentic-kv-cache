# W2 Screening Log

Stage-1 screening cells (1 run each, real-token traces, L4, SGLang
1.0.0). Screening numbers locate the knee region; they are never cited
as formal results (formal = Stage-2, median of 3, knee-region cells).

## Batch A1 — arm A, bucket 80, S = 4..64 — INVALID, discarded

Ran 2026-12-28. Seven of eight cells "succeeded" (S=48 failed on the
trace hit-rate band assert, since widened for real-token fitting), but
the batch is **invalid as measurement** and none of its numbers may be
used:

- Arm A's launch flags lacked `--enable-cache-report`, so the server
  returned no cached-token counts. The harness silently fell back to
  its segment-map estimate for every record.
- Proof: at S = 4, 16, 64 the records' total cached tokens equal the
  trace's theoretical cached tokens **to the token** (139,936 /
  568,889 / 2,284,845) — the batch restated the trace design instead
  of measuring the server. (Tell-tale signs visible in the raw
  report: hit rate flat at the theoretical ceiling for every S, and a
  private-segment hit rate constant at 0.7676.)
- Fixes applied before any re-run: `--enable-cache-report` +
  `--enable-metrics` added to arm A (they are measurement plumbing,
  present in every arm); `harness.assert_server_cached` makes formal
  mode abort if any record lacks a server-reported count;
  `classify_miss` accounting moved to trace token units (chat-template
  tokens no longer leak into the M2+M3 pool).

## Batch A2 — arm A re-run (2026-12-29, VALID)

All 8 cells completed; every record in every cell has
`cached_source == "server"` (1,664 records; the new formal guard
passed). One run each — screening values, not formal medians.

| S | overall hit | shared hit | private hit | TTFT p95 (s) | thr. req/s | M0 share | M2+M3 share |
|---|---|---|---|---|---|---|---|
| 4 | 0.755 | 0.906 | 0.663 | 6.74 | 1.234 | 0.702 | 0.314 |
| 8 | 0.797 | 0.953 | 0.734 | 6.05 | 1.266 | 0.853 | 0.162 |
| 12 | 0.800 | 0.969 | 0.723 | 13.55 | 1.144 | 0.862 | 0.149 |
| 16 | 0.685 | 0.977 | **0.376** | 18.24 | 0.911 | 0.546 | 0.457 |
| 24 | 0.595 | 0.984 | **0.101** | 21.56 | 0.832 | 0.424 | 0.578 |
| 32 | 0.569 | 0.988 | 0.017 | 22.25 | 0.801 | 0.398 | 0.608 |
| 48 | 0.567 | 0.992 | 0.005 | 21.86 | 0.803 | 0.394 | 0.606 |
| 64 | 0.566 | 0.994 | 0.003 | 22.58 | 0.798 | 0.396 | 0.605 |

(M0 / M2+M3 shares as returned by the pre-fix classifier; they sum to
1.003–1.016 because the server-derived denominator and the
trace-derived classification differ by ~1% — shares are now computed
over the classified total. Counts are unaffected.)

Findings:

- **Arm A knee = S=16** by the pre-registered rule (first S where the
  private-segment hit rate falls >10 points below its 0.768 ceiling:
  S=12 is 4.5 points below, S=16 is 39 points below).
- **The masking effect is real, on measured data**: at S=64 the
  overall hit rate still reads 0.566 and the shared segment reads
  0.994, while the private (per-session) hit rate is 0.003 — sessions
  get essentially zero reuse of their own history. An overall-only
  metric would call this cache "half working".
- Past the knee, recompute of previously-cached tokens (M2+M3)
  overtakes first-appearance misses (M0) — thrashing, not cold start,
  dominates from S=24 on.
- `premature_evicted_tokens` reads 0 in this batch by construction
  (no server eviction-event log exists; the classifier's event path
  is inactive). The M2+M3 pool is the recompute evidence; no stronger
  claim is made.

## Next

- Batch B (arm B = HiCache L1+L2): same grid. Question: how far does
  the host tier move the knee?
- Batches C (session-aware) and D (tlru, knee subset) after B.
