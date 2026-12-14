# Testing Record

What was actually run locally (2026-12-14, Linux sandbox, Python 3.12, no
GPU, no SGLang installed), what passed, and -- in the last section -- the
honest list of what has **not** been verified anywhere yet. Simulated
outputs are marked `simulated` everywhere they appear; no number in this
repository is a measurement of a real system.

## Test suite

```bash
python -m pytest tests/ -q
# 30 passed in 1.43s
```

Coverage, by file:

- `tests/test_trace_gen.py` (11 tests) -- final-turn core length (6,464 in
  the 80% bucket), per-turn growth totals, append-only core, theoretical
  hit rate inside each bucket band (0 / 50 / 80, +/-3 points), a
  hand-recomputed first-appearance accounting case, determinism (same
  seed -> same hash), gap tiers (round-robin gap = S-1; medium tier
  minimum honored), private segments distinct across sessions, vocabulary
  richness (no repeated-character filler).
- `tests/test_analysis.py` (7 tests) -- percentile/mean helpers, the knee
  rule (crossing case, never-crossed case, and the PLAN 7.3 case where the
  hit-rate rule is applied regardless of TTFT), M0-M3 classification with
  M3 merged (no events) and with M3 separated (load-back-late events),
  hit-rate cuts with prefix-order segment allocation.
- `tests/test_demote_policy.py` (8 tests) -- idle trigger fires exactly at
  threshold N and not before; write-through strictly precedes L1 release;
  write failure keeps the L1 copy (both segments); cap blocks demotes past
  the budget; cap = 0 degenerates to baseline (no movement); full-off
  ablation does nothing; trigger-only ablation records intent but moves
  nothing; action-only ablation ignores the idle trigger and demotes via
  the eviction hook.
- `tests/test_harness.py` (4 tests) -- percentile helper on a hand case;
  dry-run end to end (trace -> simulated backend -> results JSONL +
  summary, all records marked simulated); a small-cache dry run that
  forces evictions and scores below the theoretical ceiling; the HTTP
  backend against an unreachable endpoint raises `HarnessError` and
  records nothing.

## Dry-run end-to-end outputs (simulated)

Per-cell runner, arm B, bucket 80, S=16, 3 runs, simulated backend:

```bash
python -m src.run_cell run --arm B --bucket 80 --sessions 16 --runs 3 \
    --mode dry-run --results-root results/
# run 1..3 done; cell summary: token_hit_rate_median 0.8291,
# ttft_p95_s_median 0.0258, variation 0.0, variation_flag_gt5pct false
```

(The zero variation is expected and is a property of the deterministic
simulator, not of any real system.)

A wider simulated sweep (bucket 80; L1 = 30K / L2 = 60K tokens so pressure
appears at small S; S in {4, 16, 32, 64}) is archived in
`examples/dry_run/` with the analysis report. Its qualitative behavior
matches the plan's expectations, which is a pipeline sanity check only:
private-segment hit rate holds at the ceiling until the working set
crosses combined capacity, then collapses (knee marked at ratio 1.24 by
the pre-registered rule); the shared segment stays ~0.99 throughout (the
masking effect of PLAN 6.2); M2(+M3 merged) grows past the knee; the
premature-eviction share of recomputed tokens is ~0.49-0.50 past the knee.

## NOT verified yet -- the Week-1 / Colab list (honest)

None of the following has been run anywhere; each is gated by the W1
notebook (`notebooks/w1_colab.ipynb`) or later weeks:

1. **No real SGLang server has ever been launched by this code.**
   `src/run_cell.py` formal mode, the server health check, and the
   harness HTTP backend's streaming/TTFT path are untested against a
   live server (the HTTP backend is tested only for its failure mode).
2. **No launch flag in `configs/arms.yaml` is verified.** Every flag
   marked `verify_in_w1: true` -- including `--enable-hierarchical-cache`,
   `--enable-session-radix-cache`, `--radix-eviction-policy tlru`, the
   `SGLANG_ENABLE_UNIFIED_RADIX_TREE` environment variable, and the
   top-level `session_id` request field the harness sends -- awaits the
   Appendix A probe (pinned version's `--help` -> pinned source -> docs).
   They are plan-era names, not confirmed API.
3. **Token accounting is in pseudo-tokens** (one generated word = one
   token). PLAN 5.4 assertion 1 -- re-encode with Qwen3's tokenizer and
   assert real token counts -- can only run where the tokenizer/model is
   available (W1). All generator asserts are exact in the generator's
   own accounting unit.
4. **Server-side per-tier counters are assumed, not observed.** Whether
   the pinned server's cache report exposes L1/L2 hit splits (needed to
   separate M1 from the merged pool) and `cached_tokens` in streaming
   usage is a W1 probe item; the harness falls back to a labelled
   segment-map estimate when the server does not report them.
5. **The demote policy is not integrated with SGLang.** It is tested
   only against the simulated cache and a stub. The integration cut
   points and every SGLang symbol named in
   `docs/increment-b-integration.md` are unverified, and the PLAN 9.3
   behavioral gate has not been run.
6. **The GPU check has never seen an L4.** Formal mode's refusal logic
   is code-reviewed and the dry-run warning path was exercised on a
   GPU-less machine; the pass path needs a real Colab L4 session.
7. **The W1 notebook has never been executed.** Its code cells compile
   (checked locally, Colab shell escapes excluded); Drive mounting, the
   install order, and the flag probe run for the first time in Colab.
