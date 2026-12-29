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

## Batch C — arm C (HiCache + session-aware), bucket 80 (2026-12-29, VALID)

All 8 cells completed; every record `cached_source == "server"`
(1,664 records). One run each — screening values.

| S | overall hit | shared hit | private hit | TTFT p95 (s) |
|---|---|---|---|---|
| 4 | 0.747 | 0.906 | 0.642 | 6.70 |
| 8 | 0.796 | — | — | — |
| 12 | 0.812 | — | — | — |
| 16 | 0.817 | — | — | — |
| 24 | 0.804 | — | — | — |
| 32 | 0.677 | — | 0.339 | — |
| 48 | 0.585 | ~0.99 | 0.060 | — |
| 64 | 0.570 | ~0.99 | 0.013 | — |

(Unquoted cells: the batch report carried headline values only for
some fields; the full per-cell JSON survives in the run notebook
Untitled13.ipynb in Drive. L2 hits are 0 at S=4/8 and nonzero from
S=12 on, as in Batch B.)

Findings:

- **Arm C ≈ arm B everywhere** (overall within ±0.005 at every S;
  private 0.339 vs 0.353 at S=32, 0.060 vs 0.061 at S=48, 0.013 vs
  0.014 at S=64). The knee stays at **S=32**.
- The shipped session-aware eviction therefore shows **no measurable
  benefit over HiCache+LRU in this workload** — a negative result for
  the existing mechanism, and direct evidence that the gap Increment
  B targets (proactive idle-triggered demote) is not already closed
  by session-aware eviction.

## Batch D1 — arm D, knee subset — FAILED at startup, fixed

Ran 2026-12-29: all five cells (S = 16, 24, 32, 48, 64) failed
identically before the server started. SGLang 1.0.0's cache hook
rejects `--radix-eviction-policy tlru` without a
`--radix-eviction-policy-config` where threshold >
next_prompt_estimate (defaults are 0/0): "otherwise no tokens are
ever TEL-safe and T-LRU is exactly LRU". Arm D's definition had never
supplied the config. Fixed in `configs/arms.yaml` with
workload-derived values (threshold 2048, next_prompt_estimate 1024;
derivation recorded in the arms file). No D numbers exist from this
batch; re-run as Batch D2.

## Next

- Batch D2 (arm D = C + tlru, config fixed) on the knee subset
  S = 16, 24, 32, 48, 64.
- Stage 2 (formal, median of 3): knee-region cells for arms A/B/C/D,
  then the Increment B threshold/cap freeze from the attribution.

## Batch B — arm B (HiCache), bucket 80 (2026-12-29, screening)

Ran 2026-12-29 on Colab Pro, NVIDIA L4 (verified via nvidia-smi,
23,034 MiB), High-RAM, SGLang 1.0.0, setup ended `SETUP OK`.
All 8 cells completed (exit 0); every record in every cell has
`cached_source == "server"` (1,664 records; formal guard passed).
One run each — screening values, not formal medians.
Values below are the exact re-read from `/content/fmt2.txt` /
`/content/analysis.jsonl` (md5 c3120c0ebcd08d7d89ac3f2ea7c0efd5 /
ea5d9b279588489b722e25657a7efd6f), which supersede the first
transcription pass. Note: prompt/cached totals differ slightly from
arm A at some S (trace regeneration); hit rates are per-cell.

| S | n | overall hit | shared hit | private hit | TTFT mean (s) | TTFT p50 (s) | TTFT p95 (s) | thr. req/s | prompt | cached | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 32 | 0.743 | 0.906 | 0.629 | 4.119 | 4.201 | 6.76 | 1.193 | 169,280 | 125,696 | 388 |
| 8 | 64 | 0.793 | 0.953 | 0.724 | 3.415 | 3.836 | 6.35 | 1.231 | 342,562 | 271,680 | 217 |
| 12 | 96 | 0.811 | 0.969 | 0.757 | 3.839 | 2.939 | 12.07 | 1.154 | 515,180 | 417,856 | 246 |
| 16 | 128 | 0.818 | 0.977 | 0.769 | 4.166 | 3.039 | 12.76 | 1.113 | 688,685 | 563,200 | 286 |
| 24 | 192 | 0.800 | 0.984 | 0.708 | 4.819 | 3.798 | 15.30 | 1.087 | 1,034,331 | 827,968 | 345 |
| 32 | 256 | 0.682 | 0.988 | 0.353 | 6.557 | 4.260 | 21.50 | 0.911 | 1,380,928 | 941,696 | 460 |
| 48 | 384 | 0.586 | 0.992 | 0.061 | 7.976 | 5.991 | 23.50 | 0.807 | 2,071,397 | 1,213,056 | 658 |
| 64 | 512 | 0.570 | 0.994 | 0.014 | 8.378 | 6.616 | 23.22 | 0.791 | 2,765,473 | 1,576,960 | 827 |

L1/L2 split and miss classification:

| S | sum L1 hits | sum L2 hits | records L2>0 | L2 share of cached | M0 count (share) | M1 count (share) | M2+M3 count (share) | classified total |
|---|---|---|---|---|---|---|---|---|
| 4 | 125,696 | 0 | 0 | 0.000 | 28,692 (0.661) | 0 (0.000) | 14,722 (0.339) | 43,414 |
| 8 | 271,680 | 0 | 0 | 0.000 | 58,341 (0.824) | 0 (0.000) | 12,423 (0.176) | 70,764 |
| 12 | 408,704 | 9,152 | 5 | 0.022 | 87,322 (0.833) | 9,152 (0.087) | 8,354 (0.080) | 104,828 |
| 16 | 472,832 | 90,368 | 39 | 0.160 | 117,205 (0.548) | 90,368 (0.423) | 6,144 (0.029) | 213,717 |
| 24 | 612,544 | 215,424 | 113 | 0.260 | 175,602 (0.420) | 215,424 (0.515) | 27,518 (0.066) | 418,544 |
| 32 | 788,672 | 153,024 | 121 | 0.163 | 234,901 (0.400) | 153,024 (0.260) | 199,555 (0.340) | 587,480 |
| 48 | 1,170,944 | 42,112 | 84 | 0.035 | 350,815 (0.392) | 42,112 (0.047) | 502,961 (0.561) | 895,888 |
| 64 | 1,563,648 | 13,312 | 45 | 0.008 | 470,305 (0.395) | 13,312 (0.011) | 707,904 (0.594) | 1,191,521 |

Findings:

- **Arm B knee = S=32** by the pre-registered rule (first S where the
  private-segment hit rate falls >10 points below its ceiling):
  private hit peaks at 0.769 (S=16), is 0.708 at S=24 (6.1 points
  below), and collapses to 0.353 at S=32 (41.6 points below).
  HiCache moves the knee from arm A's S=16 to S=32 — one grid step,
  2× the sessions.
- **L2 rescues misses in the middle range, then saturates**: L2's
  share of cached tokens peaks at S=24 (26.0%; M1 = 51.5% of the
  classified pool, M2+M3 only 6.6%), but by S=48 L2's share falls to
  3.5% and M2+M3 recompute dominates again (56.1%) — the host tier
  delays thrashing, it does not remove it.
- **Masking persists past the knee**: at S=64 overall hit is 0.570
  and shared hit 0.994 while private hit is 0.014, essentially the
  same end-state as arm A (0.566 / 0.994 / 0.003).
- Total across cells: 5,938,112 cached tokens, of which 523,392
  (8.8%) came from L2.
- `l1_hits`/`l2_hits` were null in 3 records per cell (the first
  records); sums above treat null as 0, as in the source analysis.

## Next (updated after Batch B)

- Batches C (session-aware) and D (tlru, knee subset) after B.
  Arm B knee region for the D subset: S=24–48.
