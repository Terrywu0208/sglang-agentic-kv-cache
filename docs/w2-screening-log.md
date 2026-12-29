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

## Batch A2 — arm A re-run

Pending (with the fixes above).
