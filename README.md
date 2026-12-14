# SGLang Agentic KV Cache: Eviction Thrashing in HiCache L1/L2

**Problem in one sentence.** When many agent sessions interleave on one GPU, an idle session's KV cache (the model's saved intermediate results for a conversation prefix) can be evicted from SGLang's two-tier HiCache — L1 in GPU memory, L2 in host memory — before its next turn returns, forcing a full recompute; this project measures exactly where that thrashing starts, attributes every cache miss to a cause, and tests one minimal fix.

**Status: implementation (pre-Week-1).** The full project and experiment plan is written and reviewed (see `PLAN.md` and `REVIEWS.md`). The planned software now exists and is locally tested: trace generator, open-loop harness (with a simulated backend for dry runs), analysis (hit-rate cuts, knee, M0-M3 attribution), the per-cell experiment runner, and the decoupled Increment-B policy core. **No measurements have been taken yet** -- nothing has run against a real SGLang server or a GPU. Every performance number in this repository is either a placeholder (`__`) to be filled by measurement, a number from a cited external source that is explicitly attributed to that source, or simulated dry-run output that is explicitly marked `simulated` (see `examples/dry_run/` and `docs/TESTING.md` for the honest list of what is verified and what still needs Week 1 on Colab).

## What this project does

1. **Builds a reproducible agentic workload.** A synthetic, fixed-seed, open-loop trace (open-loop: requests are issued on a fixed schedule, not one-at-a-time waiting for replies, so load pressure is a property of the trace): many multi-turn agent sessions sharing a 3,072-token system/tool prefix, 8 turns per session, append-only growth, interleaved so that sessions compete for cache space while they wait for tool results.
2. **Measures the thrashing knee.** Four cache configurations (baselines) are compared over the ratio of total live KV ("working set") to combined L1+L2 capacity — three over the full sweep, the fourth (tlru) at least over the subset around the knee. The knee is pre-defined as the first ratio where the session-private hit rate falls more than 10 percentage points below its theoretical ceiling.
3. **Attributes every miss (M0–M3).** Each missed token is classified as never-cached (M0), evicted from L1 but still resident in L2 (M1), evicted from both tiers and recomputed (M2), or resident in L2 but not loaded back in time (M3). If M3 cannot be separated with the available instrumentation, M2+M3 are reported merged — honestly, not cosmetically split.
4. **Tests one minimal policy increment.** Idle-triggered demote: when a session has been idle for more than a threshold number of interleaved requests, its L1 KV is written through to L2 and only then released from L1, freeing fast memory for sessions that are still active. The increment is compared against its own baseline, against the strongest shipped baseline (tlru), and at low concurrency, where its cost must be reported, not hidden.

## What this project is not

- It does **not** claim to have discovered KV cache thrashing. The phenomenon is already named and quantified by ThunderAgent (arXiv:2602.13692) and CONCUR (ICML 2026). The contribution here is narrower: tier-separated knee measurement (L1 knee vs. L2 knee) under online interleaved load, per-request miss attribution on a single engine, and one eviction-timing increment that the upstream project has not shipped.
- It is an **independent project**. It does not claim any upstream issue and its completion does not depend on an upstream pull request. Upstream roadmaps, issues, and PRs are cited as direction evidence and comparison baselines only.
- Out of scope by design: PD disaggregation, MoE expert parallelism, sparse-attention (HiSparse) routes, speculative decoding as a main line, Triton kernel work, L3 external storage numbers, and multi-model comparisons.

## Fixed experimental setting

| Item | Locked value |
|---|---|
| Hardware | Single Google Colab NVIDIA L4 (22.5 GB VRAM, 58 SM, ~53 GB host RAM). Every run verifies the GPU with `nvidia-smi` before starting; numbers from different GPU models are never mixed. |
| Model | Qwen3-8B-FP8 (FP8 weights ≈ 8–9 GB; KV cache is 144 KiB/token, leaving ≈ 12–13 GB for L1). Fallback if the FP8 serving path blocks in Week 1: a 3B-class BF16 model. Decided once, in Week 1, from evidence. |
| Engine | SGLang, one pinned version/commit for the whole project (candidates: 1.0.0 or 0.5.19; decided in Week 1). |
| Budget | ≈ 28 hours of L4 compute units. The experiment matrix is prioritized against this budget with a pre-written cut order (see `PLAN.md` §10). |

## Repository structure (actual)

```
.
├── README.md          # this file
├── PLAN.md            # the full project & experiment plan (the main document)
├── REVIEWS.md         # three rounds of plan review: what was checked, found, and fixed
├── requirements.txt   # numpy, pyyaml, requests, pytest
├── configs/
│   └── arms.yaml      # the four arms' launch flags (+ arm CB), each marked
│                      #   verified or TODO-verify-in-W1 (PLAN Appendix A)
├── src/
│   ├── trace_gen.py   # fixed-seed trace generator + assertions (PLAN 5)
│   ├── harness.py     # open-loop replay; HTTP backend + simulated dry-run (PLAN 6)
│   ├── simcache.py    # deterministic two-tier cache simulator (dry runs, policy tests)
│   ├── analysis.py    # hit-rate cuts, knee finder, M0-M3 attribution (PLAN 6-7)
│   ├── demote_policy.py # Increment B core logic, decoupled from SGLang (PLAN 9)
│   └── run_cell.py    # per-cell protocol: GPU check, fingerprint, restart,
│                      #   warmup, runs, median/variation aggregation (PLAN 7.1)
├── tests/             # pytest suite (see docs/TESTING.md for what is covered)
├── notebooks/
│   └── w1_colab.ipynb # Week-1 Colab notebook: GPU check, install order,
│                      #   fingerprint, four-arm flag probe, S=16 smoke cell
├── docs/
│   ├── TESTING.md             # what was actually run locally, and what is not verified yet
│   └── increment-b-integration.md # how the policy attaches to pinned SGLang (W3)
├── examples/
│   └── dry_run/       # simulated end-to-end outputs (marked simulated; NOT measurements)
└── results/           # per-cell outputs at run time (gitignored; also mirrored to Drive)
```

Still to come, by the plan's own schedule: the frozen Week-1 trace files and
environment fingerprint (produced by the W1 notebook on Colab), the Week-3
patch that attaches `src/demote_policy.py` to the pinned SGLang source
(gated by the symbol probe in `docs/increment-b-integration.md`), and the
worklog (started when Week 1 runs).

## How to reproduce

Local pipeline check (no GPU, no server -- simulated backend, outputs marked `simulated`):

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
python -m src.run_cell run --arm B --bucket 80 --sessions 16 --runs 3 \
    --mode dry-run --results-root results/
```

Formal measurement (Week 1+, on Colab with an L4 -- see `notebooks/w1_colab.ipynb`):

```bash
# 1. Verify the GPU is an NVIDIA L4 (formal numbers are L4-only)
nvidia-smi

# 2. Generate the frozen trace (fixed seed)
python -m src.trace_gen --bucket 80 --sessions 16 --seed <frozen seed> --out trace.jsonl

# 3. Run one experiment cell end to end (GPU check -> fingerprint -> server
#    restart -> warmup discarded -> replay -> immediate persistence -> median)
python -m src.run_cell run --arm <A|B|C|D|CB> --bucket 80 --sessions <S> \
    --mode formal --trace trace.jsonl --results-root results/

# 4. Rebuild the result tables and knee data from raw results
python -m src.analysis --cells cells.json --out-md results.md --out-csv knee.csv
```

The Week-5 completion criterion is that the headline numbers reproduce from these commands within ±10% in a fresh session.

## Document index

- [`PLAN.md`](PLAN.md) — problem statement, related work with full citations, system architecture and request lifecycle, capacity model, trace design, measurement methodology, experiment matrix and per-cell protocol, baselines, the policy increment design, risks and cut order, the 5-week timeline with weekly unaided holdouts, completion criteria, resume bullet drafts, and the decisions deferred to Week-1 evidence.
- [`REVIEWS.md`](REVIEWS.md) — the record of the three review rounds this plan went through before being finalized: factual/consistency review, experiment-design review, and English/readability review, with the findings and fixes of each round.
- [`docs/TESTING.md`](docs/TESTING.md) — what was actually run locally (test suite, dry-run sweeps), the outputs, and the honest list of what can only be verified in Week 1 on Colab.
- [`docs/increment-b-integration.md`](docs/increment-b-integration.md) — the Week-3 integration design for attaching the demote policy to the pinned SGLang source, including the unverified-symbol probe list.
