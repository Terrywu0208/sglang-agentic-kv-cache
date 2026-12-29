# W2 Calibration — Pipeline Validation Cell (2026-12-28, L4, SGLang 1.0.0)

One real cell was run end-to-end to validate the full pipeline before
the formal sweep: **arm B (HiCache), bucket 80, S=16, 1 run, formal
mode**. Its numbers are pipeline-validation evidence only — the trace
was word-count sized (see finding 3), so this cell is NOT part of the
formal dataset and will be re-run with a real-token trace.

## What was validated

- `run_cell.py` drives the whole protocol itself: server start
  (HiCache flags from `configs/arms.yaml`), warmup replay discarded,
  formal replay, per-request records, cell summary, server shutdown.
- Per-request records carry **real per-tier splits**: `l1_hits` /
  `l2_hits` are integers in 127 of 128 records (the one null is a
  zero-cache-hit request, where the server returns no details).
  Sum check: L1 679,488 + L2 209,664 = 889,152 = total cached tokens.
  L2 served 23.6% of all cached tokens — the host tier is genuinely
  exercised at S=16. M0–M3 attribution inputs exist.
- Cell results (word-count trace, superseded — do not cite as formal):
  overall token hit rate 0.765, shared-segment 0.992, private-segment
  0.944, TTFT mean 13.9 s / p95 31.7 s at concurrency 16.
- Timing: full cell 9 min 13 s, of which ~4 min is server start
  (model download <1 min on Colab's network) and ~5 min warmup +
  replay + teardown. 128 requests replayed in ~208 s.

## Findings that changed the code

1. **Setup script SIGPIPE**: `nvidia-smi | head` under `pipefail`
   killed `scripts/colab_setup.sh` (exit 141). Fixed with `|| true`.
2. **run_cell invocation**: it is a package module —
   `python -m src.run_cell ...` (as the README already said).
3. **Token units (methodology-critical)**: the trace generator sized
   segments by WORD count (1 word = 1 "token"), but the real Qwen3
   tokenizer counts ~1.7 tokens per pseudo-word. Server-reported
   prompt tokens were therefore ~1.69× the trace's design counts
   (final-turn prompt 11,034 real vs 6,464 design), which corrupted
   every ratio and the theoretical ceiling (0.49 computed vs 0.83
   design). Fix: `build_trace(..., token_counter=...)` fits every
   segment to its design size in REAL tokens (Qwen3 tokenizer);
   `run_cell.py` formal mode now requires it (`--tokenizer`, default
   `Qwen/Qwen3-8B`) and refuses word-count traces. Verified locally:
   S=16 trace builds in ~13 s; final-turn prompt 6,452 real tokens
   (design 6,464, within the ±4/segment fit tolerance); full-text
   recount drift from segment joins is +0.3%; theoretical hit rate
   0.829 in real units, consistent with server accounting.
4. **S→ratio mapping stands as designed**: with real-token traces the
   per-session final core is 6,464 real tokens, so against the D3
   capacities (L1 44,332 + L2 88,665 = 132,997) the combined knee sits
   near S ≈ 20.6. (The calibration cell's heavier apparent pressure
   was the word-count inflation, not a design error.)

## W2 execution plan (staged, deviation disclosed)

The full matrix (~64 cells × 3 reps) at ~9 min per cell-run is
~29 Colab hours — more than the remaining compute balance supports in
one pass. Staged execution:

- **Stage 1 (screening)**: every baseline cell × 1 run, real-token
  traces. Purpose: locate the knee region per arm. Screening numbers
  are labeled as such and never cited as formal results.
- **Stage 2 (confirmation)**: cells at knee−1, knee, knee+1 per arm
  (plus the S=4 regression point) × 3 runs, median reported — these
  are the formal numbers the resume bullets may use.
- Arm D runs its locked knee subset only, as planned.

This staging deviates from PLAN section 7.1's "≥3 reps per cell" for
screening cells only; the deviation and its reason (compute budget)
are recorded here, and no screening number will be presented as a
median-of-3 formal result.
