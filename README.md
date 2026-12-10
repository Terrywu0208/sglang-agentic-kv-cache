# SGLang Agentic KV Cache: Eviction Thrashing in HiCache L1/L2

**Problem in one sentence.** When many agent sessions interleave on one GPU, an idle session's KV cache (the model's saved intermediate results for a conversation prefix) can be evicted from SGLang's two-tier HiCache — L1 in GPU memory, L2 in host memory — before its next turn returns, forcing a full recompute; this project measures exactly where that thrashing starts, attributes every cache miss to a cause, and tests one minimal fix.

**Status: planning.** The full project and experiment plan is written and reviewed (see `PLAN.md` and `REVIEWS.md`). No benchmark code has been written and no measurements have been taken yet. Every performance number in this repository is either a placeholder (`__`) to be filled by measurement, or a number from a cited external source that is explicitly attributed to that source.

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

## Repository structure (planned)

```
.
├── README.md          # this file
├── PLAN.md            # the full project & experiment plan (the main document)
├── REVIEWS.md         # three rounds of plan review: what was checked, found, and fixed
├── trace/             # trace generator + frozen trace files (JSONL)        [Week 1]
├── harness/           # open-loop replay / benchmark harness                 [Week 1]
├── analysis/          # miss attribution (M0–M3), knee plots, result tables  [Week 2+]
├── policy/            # idle-demote patch against the pinned SGLang version  [Week 3+]
├── results/           # per-cell raw logs and summaries (also mirrored to Drive)
└── worklog.md         # dated engineering log, written as the work happens    [from Week 1]
```

Directories marked with a week do not exist yet; they are created when that phase starts.

## How to reproduce (placeholder — finalized in Week 5)

```bash
# 1. Verify the GPU is an NVIDIA L4 (formal numbers are L4-only)
nvidia-smi

# 2. Install the pinned environment (exact commands land in Week 1)
#    pip install sglang==<pinned version>   # + pip freeze snapshot in env/

# 3. Regenerate the frozen trace (fixed seed)
#    python trace/gen_trace.py --seed <frozen seed> --out trace/frozen/

# 4. Run one experiment cell end to end (restart server -> warmup -> replay -> save)
#    python harness/run_cell.py --arm <A|B|C|D> --bucket 80 --sessions <S>

# 5. Rebuild the headline tables and plots from raw results
#    python analysis/summarize.py --results results/
```

The Week-5 completion criterion is that the headline numbers reproduce from these commands within ±10% in a fresh session.

## Document index

- [`PLAN.md`](PLAN.md) — problem statement, related work with full citations, system architecture and request lifecycle, capacity model, trace design, measurement methodology, experiment matrix and per-cell protocol, baselines, the policy increment design, risks and cut order, the 5-week timeline with weekly unaided holdouts, completion criteria, resume bullet drafts, and the decisions deferred to Week-1 evidence.
- [`REVIEWS.md`](REVIEWS.md) — the record of the three review rounds this plan went through before being finalized: factual/consistency review, experiment-design review, and English/readability review, with the findings and fixes of each round.
