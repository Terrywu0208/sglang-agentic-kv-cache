# Project Plan: Eviction Thrashing in SGLang HiCache L1/L2 under Interleaved Agentic Workloads

*Status: finalized plan (after three review rounds — see `REVIEWS.md`). No code written, no measurements taken yet. All result numbers are placeholders (`__`); the only concrete performance numbers in this document belong to cited external sources and are attributed inline.*

*Conventions: plain English first. Every technical term is explained in one plain sentence at first use. "Arm" means one cache configuration under test. "Cell" means one combination of arm × hit-rate bucket × session count in the experiment matrix.*

---

## 1. Problem statement and motivation

### 1.1 The setting

A coding agent (an LLM application that alternates between generating text and calling external tools) holds a multi-turn conversation with a model server. Every turn, the client re-sends the whole conversation: a shared system prompt and tool schemas, plus everything said so far. Recomputing the model's internal state for that repeated prefix on every turn is wasteful, so inference engines save it. That saved state is the **KV cache** (key/value cache: the intermediate attention results a transformer computes for each token, stored so an identical prefix never has to be recomputed).

SGLang, the inference engine used here, organizes cached prefixes in a **radix tree** (a compressed prefix tree: sequences with a common beginning share one stored path, and diverge only where they differ). Its **HiCache** feature tiers that storage:

- **L1** — GPU memory (HBM). Fastest, smallest.
- **L2** — host (CPU) memory (DRAM). Slower to read back, much larger.
- **L3** — external storage. Out of scope for this project.

When the cache is full, entries are **evicted** (deleted to free space) by an **eviction policy** (the rule that picks victims). The default rule is **LRU** (Least Recently Used: evict whatever has gone unused the longest). LRU knows when an entry was last touched; it does not know whether its owner is about to come back.

### 1.2 The problem

Agent sessions are intermittent. A session sends a request, then waits — for a tool call, for a test run, for the user — while other sessions keep arriving and filling the cache. During that gap, the waiting session's KV can be evicted. When the session returns, its next turn must recompute the whole prefix, and the user-visible symptom is a long **TTFT** (Time To First Token: the delay from sending a request to receiving the first output token).

If this happens repeatedly — an entry is evicted just before it is needed, recomputed, then evicted again — the system is **thrashing** (spending its budget re-creating state instead of doing new work). Thrashing is worst exactly where it hurts most: it inflates the tail latency (the slowest few percent of requests, reported as P95) of the longest, most valuable conversations.

### 1.3 The three research questions

This project answers exactly three questions, in order:

- **RQ1 — Where is the knee?** (The *knee* is the point on a curve where performance stops degrading gradually and starts collapsing.) As the aggregate working set (the total KV of all still-live sessions) grows relative to combined L1+L2 capacity, at what ratio does the cache hit rate collapse? Do the L1 tier and the L2 tier have separate knees (L1 saturates first, L2 later), or one combined knee?
- **RQ2 — What exactly is being lost, and whose?** Of the tokens that miss after the knee, what fraction were never cached at all, were evicted from L1 only, were evicted from both tiers, or were present in L2 but not loaded back in time? And what fraction of the damage is **premature eviction** (a still-active session's KV evicted during its tool gap, before its next turn arrived)?
- **RQ3 — Does one minimal, well-placed change help?** On top of SGLang's shipped session-aware eviction, does proactively demoting an idle session's KV from L1 to L2 (freeing fast memory early, without discarding the data) move the knee, raise the hit rate, or cut P95 TTFT — and what does it cost at low concurrency, where cache space is not scarce?

### 1.4 What this project does *not* claim

- **It does not claim to discover thrashing.** KV cache thrashing in agentic workloads is already named and quantified by ThunderAgent (arXiv:2602.13692, 2026-02-14, ICML 2026), whose first stated challenge is KV cache thrashing during tool gaps, and by CONCUR (ICML 2026, PMLR 306), which names and quantifies "middle-phase thrashing." Both solve the problem at the admission/scheduling layer (deciding how many agents may run at once), not at the eviction layer. Any wording of the form "we discovered thrashing" is forbidden in this project's outputs.
- **It does not claim a new eviction-policy family.** Session-aware retention, capped pinning with TTL, and tail-optimized LRU all already exist upstream (Section 2). The claimed contribution is deliberately narrow:
  1. a **tier-separated knee map** (L1 knee vs. L2 knee) plus per-request miss attribution (M0–M3, Section 6) under *online interleaved* multi-session load on a single engine — the attribution half is the single-machine version of an observability gap the upstream project itself has open (§2.3);
  2. **one eviction-timing increment** — idle-triggered active demote from L1 to L2 on the UnifiedRadixCache + HiCache path — for which no shipped implementation was found in the source survey (Section 9).
- **It is an independent project.** It claims no upstream issue, posts nothing to any community, and its completion criteria (Section 12) make no reference to upstream acceptance. Upstream material is used as direction evidence and as baselines to beat, nothing more.

### 1.5 Why one GPU and one model are enough

The knee is a ratio, not an absolute size: it appears whenever the working set crosses capacity, and capacity on a single 22.5 GB card is small enough that a realistic session count (4–64 sessions of ≈ 6.5K tokens each by their last turn) crosses it without fabricating load. Section 4 shows the arithmetic. Constraining the hardware is a feature of the design: it makes the knee reachable, the matrix affordable (≈ 28 compute-unit hours, Section 7.5), and every number reproducible by anyone with the same trace.

---

## 2. Background and related work

Each entry gives the title, the date, the full URL, what it says in plain language, and what this project takes from it. Numbers quoted from a source are that source's numbers, measured on that source's hardware — none of them are targets or expectations for this project.

### 2.1 The engine and its defaults

**SGLang: Efficient Execution of Structured Language Model Programs** — arXiv:2312.07104, 2023-12-12 (v2 2024-06-06), NeurIPS 2024. https://arxiv.org/abs/2312.07104
Introduces RadixAttention: all requests' KV is indexed in a radix tree and evicted leaf-first under LRU (only leaf nodes with no running request holding them may be evicted). This defines the baseline semantics this project challenges: LRU over radix leaves is the cross-engine default, not an SGLang quirk (vLLM's Automatic Prefix Caching documents an equivalent leaf-first LRU over hash blocks, with token-weighted hit rate defined as hits/queries — the definition adopted in Section 6).

**SGLang HiCache: Fast Hierarchical KV Caching with Your Favorite Storage Backends** — LMSYS Blog, 2025-09-10. https://www.lmsys.org/blog/2025-09-10-sglang-hicache
HiCache extends the radix tree across GPU, host, and external storage: the tree acts as the index recording which tier each segment lives in; a controller moves data between tiers; L2 hits are loaded back layer-by-layer, overlapping transfer with computation; write policies are write-through (copy to L2 as soon as an entry is created), write-through-selective (copy only after repeated hits), and write-back (copy only when evicted from L1). Its headline numbers (up to 6× throughput, up to 80% TTFT reduction; a community coding-agent case at ~8 turns/session with hit rate 40%→80%) are all multi-GPU, large-model, L3-backed results. This project uses the mechanisms and explicitly does **not** extrapolate those numbers to a single L4 running an 8B model.

**HiCache System Design and Optimization** — SGLang documentation, updated 2026-12-03. https://docs.sglang.io/docs/advanced_features/hicache_design
The normative description of the three-step flow (local match → prefetch → write-back), the tier boundaries (L2 is private to one engine instance; only L3 is shareable across instances), and the configuration surface (`--enable-hierarchical-cache`, `--hicache-ratio`, `--hicache-size`, `--hicache-write-policy`, `--page-size`, `--hicache-mem-layout`, `--hicache-io-backend`). Section 3's lifecycle and Section 7's knobs come from this page. It also fixes an assumption: enlarging L2 helps only this instance, so the trace design neither needs nor may assume cross-instance L2 sharing.

### 2.2 Where upstream is going (direction evidence)

**Development Roadmap (2026 Q4)** — sgl-project/sglang issue #42473, 2026-10-04. https://github.com/sgl-project/sglang/issues/42473
The current quarterly roadmap. Its KV-cache section states the goal "Improve KV cache scheduling for agentic workloads; extend hierarchical cache reuse," and points to the agentic sub-roadmap below. This is the top-level evidence that the project's question sits on the upstream main line.

**Agentic Cache Scheduling System Roadmap (Q4)** — sgl-project/sglang issue #43098, 2026-10-08. https://github.com/sgl-project/sglang/issues/43098
The agentic sub-roadmap. Its current body is mostly cluster- and layout-level work (supernode-wide KV sharing, a unified `page_unified` host layout, topology-independent L3 keys, decode prefix cache, sharding, sparse storage, a CPU-only simulator). Almost all of it needs multiple machines or accelerators and is out of this project's reach; the single-machine session-scheduling thread is the part this project touches. Note for citation hygiene: the PREFETCH / DEMOTE / PIN hint vocabulary is **not** from this issue's current text — it originates in its predecessor, next.

**[Roadmap] SGLang Distributed KVCache System for Agentic Workload** — sgl-project/sglang issue #21846, 2026-04-01. https://github.com/sgl-project/sglang/issues/21846
The predecessor roadmap, and the correct source of the hint vocabulary: it proposes a KV orchestrator that detects sessions, sub-agents, and tool calls and issues scheduling hints named `PREFETCH`, `DEMOTE`, and `PIN`, alongside session-aware RadixTree + HiCache (the item that later landed as PR #29173) and a CPU-only KV cache simulator. In the saturation survey this item was still listed as unbuilt at the orchestrator level — but that is cluster machinery, not the single-engine cut this project makes.

**[Agentic Inference] Programmatic KV Cache for Agentic Workloads (RFC)** — sgl-project/sglang issue #27574 (publication date not shown on the fetched page). https://github.com/sgl-project/sglang/issues/27574
The upstream design for a router-issued hint API, with the taxonomy Share / Prefetch / Demote / Pin / Retain — all three of this project's originally considered increments appear in that taxonomy, which is precisely why none of them can be claimed as a new concept. Status per the survey: Phase 1 (session identity) in progress; a bounded-Pin proof of concept exists against Mooncake L3 (TTL lease; in the cited A/B test, a retained probe restored 10,016 tokens from L3 under 24.18 GB of evictions — the RFC's numbers, on its setup); the Prefetch and Demote *execution* APIs are still listed TODO, in their router/L3 form. The single-engine, L1↔L2 form of Demote is not what this RFC is building (Section 9).

**Unified Hybrid Radix Cache Refactor (Roadmap)** — sgl-project/sglang issue #20415, 2026-03-12. https://github.com/sgl-project/sglang/issues/20415
The refactor that consolidates the cache implementations into `UnifiedRadixCache`. Relevant because the tree this project patches is mid-refactor upstream: the implementation cut points must be re-verified against the pinned version's actual files, never against upstream `main` (Appendix A).

### 2.3 The observability gap this project fills (RQ2's justification)

**[Feature] Enhanced KV Cache Observability: Full-Lifecycle Metrics and Diagnostics** — sgl-project/sglang issue #35808, 2026-08-21. https://github.com/sgl-project/sglang/issues/35808
States, in the upstream project's own words, that current metrics answer "how many tokens were cached" but not "why caching failed": they cannot distinguish *data not present* (capacity/eviction) from *data present but read failed* (transfer/error), there are no cross-tier transfer success/failure metrics, and there is no per-request (`rid`) structured logging. It proposes metrics such as `hicache_transfer_fail_total` and a `[HICACHE] rid= event= tier= tokens= session=` log format. In the saturation survey, no merged implementation of the transfer-failure / per-request parts was found. Section 6's M0–M3 classification is the single-machine L1/L2 minimal version of this proposal; where the available signals cannot separate a class (M3), this plan says so in advance instead of discovering it mid-project.

**[CI Infrastructure] Roadmap: Regression-Based CI Checks** — sgl-project/sglang issue #21157, 2026-03-23. https://github.com/sgl-project/sglang/issues/21157
Argues for regression-based performance practice (rolling medians, fixed baselines, tolerance bands) over static thresholds. This project adopts its spirit as methodology: frozen harness, ≥ 3 repetitions per cell with medians reported, > 5% intra-cell variation flagged, same machine / same version / same trace for every comparison (Section 6.4).

### 2.4 What upstream already shipped (the baselines)

**Unified Radix Cache: One Tree for Hybrid Model Prefix Caching** — LMSYS Blog, 2026-08-11. https://www.lmsys.org/blog/2026-08-11-unified-radix-cache
Consolidates the per-model cache variants into one tree (FULL / SWA / MAMBA components; this project uses FULL only) with HiCache tiering on the same lifecycle. Two facts matter here. First, its multi-turn figures show the knee phenomenon in official form — L1 hits its capacity limit first, L2 extends the plateau, L3 extends it further — but on hybrid models, multi-GPU H200 setups, and *sequential* turns of one session, not interleaved sessions. Second, it announces **session-aware eviction**: eviction favors entries belonging to active sessions *without pinning them*. On SWE-bench it reports 2.9%–16.6% lower TTFT than HiRadixCache with LRU (the blog's numbers, on its setup).

**Session-Aware Radix Cache** — SGLang documentation, updated 2026-11-12. https://docs.sglang.io/docs/advanced_features/session_radix_cache
The normative semantics of the shipped feature, implemented only in `UnifiedRadixCache`: the client tags every request with a top-level `session_id` (the full prompt is still sent every turn; the ID only marks ownership), finished requests register their reusable leaves to the session, and `/close_session` removes the reference — the KV is *not* deleted, it returns to the normal eviction order. For the FULL component, eviction goes: unreferenced entries first, then referenced entries with fewer session references, then the base policy. The documentation's own summary is the one this plan uses: **"Session references are soft protection, not memory pins."** Soft protection can still lose: under enough pressure, an active session's KV is evicted anyway. Measuring where that happens is RQ1/RQ2; the author's own follow-up comments on PR #29173 concede that at larger batch sizes the hit rate still drops and thrashing persists in the session-aware version.

**Session-reference-aware Unified Radix Cache** — sgl-project/sglang PR #29173, opened 2026-06-24. https://github.com/sgl-project/sglang/pull/29173
The implementation PR behind the two sources above; cited as provenance. A reviewer on this PR (2026-07-03) suggested, as next steps, adding a TTL / maximum protected-token budget to session references and per-tier protected-token metrics; the saturation survey found no landed PR implementing those suggestions. (This leftover is noted for completeness; Section 9 explains why this project does not build its main increment there.)

**Agentic-Aware Tail-Optimized LRU (tlru)** — sgl-project/sglang PR #34012, merged into `UnifiedRadixCache`; documented as `--radix-eviction-policy tlru` in the radix eviction policy documentation, updated 2026-11-15. https://github.com/sgl-project/sglang/pull/34012 and https://docs.sglang.io/docs/advanced_features/radix_eviction_policy
**tlru** (Tail-Optimized LRU) is the shipped eviction policy designed for exactly this project's metric — the tail TTFT of multi-turn conversations. Seven policies now exist (lru, lfu, slru, priority, tlru, state_cost, joint_lru); slru additionally has a protected segment (entries promoted after enough hits — itself a form of soft pin). tlru is therefore the strongest shipped baseline, and Section 8 makes it a mandatory comparison arm: an increment that beats LRU and session-aware eviction but not tlru has not beaten the state of the art.

**Tail-Optimized Caching for LLM Inference** — arXiv:2510.15152, 2025-10-16. https://arxiv.org/abs/2510.15152
The paper behind tlru. Plain-language summary: plain LRU can perform arbitrarily poorly on tail latency because it ignores that conversations have very different lengths — evicting a long conversation's prefix costs a long recompute, evicting a short or unlikely-to-return one costs almost nothing. Tail-Optimized LRU reallocates cache capacity to prioritize high-latency conversations, evicting entries unlikely to affect future turns; the paper proves optimality under a stochastic model of conversation dynamics and reports, on the real WildChat conversation dataset, up to 27.5% lower P90 and 23.9% lower P95 TTFT than LRU, with up to 38.9% fewer 200 ms SLO violations (the paper's numbers, on its data). The contrast that matters for Section 9: tlru decides *at eviction time, under pressure, by expected cost*; it does not act during a session's idle gap, and it does not move data between tiers. That unoccupied timing — idle-triggered, proactive, tier-moving — is where this project's increment sits.

### 2.5 The cluster and product layers (context, not implementation)

**Full-Stack Optimizations for Agentic Inference with Dynamo** — NVIDIA Dynamo documentation, March 2026. https://docs.nvidia.com/dynamo/v1.0.0/blog/agentic-inference
The most instructive industry write-up for this project. Using a coding-agent example (42 calls per session; 891K cache-read tokens vs. 76K written), it states the core problem directly: agentic workloads produce blocks with vastly different reuse value, default LRU treats all blocks identically, and a 2–30 second tool-call pause can age out an agent's entire prefix. Its answers live at the cluster layer (KV-aware routing so a returning turn lands on the worker holding its KV; agent hints; retention directives) — impossible on one card — but its value taxonomy (system prompt + tool definitions reused every turn ≫ conversation history ≫ reasoning tokens ≈ sub-agent KV after the sub-agent dies) directly motivates this plan's split hit-rate reporting (shared segment vs. session-private segment, Section 6.2) and its gap definition in *interleaved requests* rather than wall-clock seconds (Section 5).

**SGLang for Agentic Workloads** — NVIDIA Dynamo documentation, updated 2026-06-29. https://docs.nvidia.com/dynamo/v1.0.0/backends/sg-lang/agentic-workloads
Documents a complete capped PIN + TTL stack on top of SGLang HiCache: the client sends `cache_control`; the router issues a `pin_prefix` call to the worker; the worker-side cap is the environment variable `SGLANG_HICACHE_MAX_PINNED_RATIO`; the TTL is clamped to 300–3600 s; and the pin is implemented as *keep the host copy, GPU copy remains evictable* — a demote-to-host, not a GPU pin. The same page documents `speculative_prefill` (after a response, send a dummy `max_tokens=1` prefill to warm the cache before the next turn — a shipped, router-level form of tool-gap prefetch). The page labels pinning experimental (dev branch), but the Dynamo-side TTL pinning wiring was merged in February 2026 (Dynamo PR #6213, per the citation chain in RFC #27574). Section 9 uses this page as the decisive evidence for cutting Increment A and demoting Increment C.

**Prompt Caching** — Anthropic Claude documentation, continuously updated (fetched 2026-12-10). https://platform.claude.com/docs/en/build-with-claude/prompt-caching
The product-layer reference: explicit cache breakpoints over the tools → system → messages prefix, a default TTL of 5 minutes refreshed on use, and an optional 1-hour TTL. Its role here is as a reality anchor for retention timescales — real agent gaps run from seconds (tool calls) to minutes (thinking/user) — and as evidence that at product level, retention is always bounded by a TTL, never open-ended.

### 2.6 Tiering systems used as comparisons only

**Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving** — arXiv:2407.00079, 2024-07-01 (v5 2026-10-08). https://arxiv.org/abs/2407.00079
Kimi's production architecture: prefill/decode disaggregation plus a cluster-wide KV pool with a KV-centric scheduler. Only one idea is imported — scheduling should be centered on where the KV is — because its machinery (disaggregation, RDMA) does not exist on a single card. It also explains why L3 numbers elsewhere look so good and cannot be borrowed.

**LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference** — arXiv:2510.09665, 2025-10-08 (v2 2025-12-05). https://arxiv.org/abs/2510.09665
Extracts KV caching into an engine-independent layer with first-class control operations (pinning, lookup, cleanup, movement). Two borrowings: pinning as an *explicit, bounded* control operation rather than a scheduler guess supports Section 9's design discipline; and LMCache is the named alternative tiering layer to HiCache, so it belongs in the comparison table — but swapping the layer would change the research question, so it is not implemented.

**Strata: Hierarchical Context Caching for Long-Context LLM Serving** — arXiv:2508.18572, 2025-08-27. https://arxiv.org/abs/2508.18572
Argues that at long context the bottleneck moves from compute to data movement, and that the scheduler must account for cache-loading time. This is the methodological warning behind class M3 in Section 6: as L2 hits grow, TTFT pain can shift from recompute to load-back, and an attribution scheme that cannot see load-back will credit or blame the eviction policy for the wrong thing.

### 2.7 The published thrashing results (the reason §1.4 claims no discovery)

**ThunderAgent: A Simple, Fast and Program-Aware Agentic Inference System** — arXiv:2602.13692, 2026-02-14 (v3 2026-06-30), ICML 2026. https://arxiv.org/abs/2602.13692
Names KV cache thrashing as its first challenge: during tool-execution gaps, a request-aware system evicts the agent's KV, and the returning turn re-prefills the whole prefix (up to 7.14× end-to-end latency difference in its measurements, on 8×H100). Its fix is a program-aware scheduler with state-aware pausing — the admission/scheduling layer, not eviction policy. This project therefore cannot and does not claim the phenomenon; it works one layer below ThunderAgent's solution, on the eviction/timing surface ThunderAgent does not address.

**CONCUR: High-Throughput Agentic Batch Inference of LLM via Congestion-Based Concurrency Control** — ICML 2026, PMLR 306:17881–17891. https://proceedings.mlr.press/v306/chen26fs.html
Names and quantifies "middle-phase thrashing" in agentic batch inference (cache efficiency collapses before capacity is exhausted) and solves it with agent-level admission control (AIMD — additive-increase/multiplicative-decrease, the congestion-control rule borrowed from TCP — over the number of concurrently resident agents; up to 4.09× throughput on Qwen3-32B in its measurements). Same implication as ThunderAgent: the phenomenon and the admission-layer solution are published; the eviction-layer measurement and timing increment in this plan are what remain open. Notably, the PR #29173 author's own follow-up comments point at admission control (citing these two works) as a possible next step — the upstream project knows the phenomenon; what it has not shipped is this plan's §2.3 attribution or §9's demote cut.

### 2.8 Explicitly excluded, and what was not verified

- **CacheBlend** (arXiv:2405.16444) reuses KV for *non-prefix* RAG chunks — a different problem from same-session prefix eviction; cited only so the boundary can be stated in an interview.
- **HiSparse** (arXiv:2608.07009; LMSYS blog 2026-04-10) manages a GPU hot zone for sparse-attention models on multi-GPU H200-class hardware; model class and hardware both mismatch a dense 8B model on one L4.
- **Not verified, and therefore not cited as evidence anywhere in this plan:** SGLang Slack discussions (login-gated; no body-page access during the surveys); any first-party agentic-KV technical posts from Databricks, Together, or Baseten (none found with a verifiable body page); the Open/Closed badge state of the roadmap issues (badges did not render in text fetches; status was judged from body content and recency); the full PR list behind Dynamo's worker-side pinning (the documentation semantics and the merged Dynamo PR #6213 citation chain were verified; the enumeration was not exhaustive); GitHub search in the saturation survey was not exhaustive, so "no implementation found" always means "none found in that survey," never "none exists."

---

## 3. System architecture and request lifecycle

### 3.1 Components

```
                        +--------------------------------------------------+
   agent harness        |                SGLang server (1 GPU)             |
  (this project's       |                                                  |
   trace generator      |   +-----------+   +--------------------------+   |
   + replay driver)     |   | Scheduler |-->|  Radix / HiRadix /       |   |
        |               |   +-----+-----+   |  UnifiedRadix Cache      |   |
        |  request      |         |         |  match_prefix()          |   |
        +---------------|---------+---------|  insert / evict          |   |
        | (session_id,  |         |         +------+-------------+-----+   |
        |  full prompt) |         |                | index       | index |
        |               |         v                v             v       |
        |               |   +-----------+   +----------+  +----------+   |
        |               |   |  Model    |   |   L1     |  |   L2     |   |
        |               |   |  Runner   |<->| GPU KV   |  | Host KV  |   |
        |               |   +-----------+   +-----^----+  +-----+----+   |
        |               |                         +-------+-------+      |
        |               |                HiCacheController               |
        |               |          (load-back / write-back mover)        |
        |               +--------------------------------------------------+
        |  tokens + cache report (cached_tokens, per-tier hits)
        <---------------+
        |
   tool gap (controlled by the trace: defined as how many other
   sessions' requests interleave before this session's next turn)
        |
        +-- next turn (same session_id; prompt = old conversation
            + tool result + new instruction)
```

- **Harness (built by this project).** Generates the trace file once, then replays it open-loop (requests are issued on the trace's schedule, not one-after-another waiting for replies). Sends each request with its `session_id` and full prompt; records per-request timing and the server's cache report.
- **Scheduler.** Admits requests and assembles batches. This project reads how `session_id` flows through it but does not change scheduling order (a change there would confound every measurement).
- **Cache (one of the arms in Section 8).** Owns the radix tree: matching, insertion, eviction.
- **HiCacheController.** The background mover between tiers: load-back (L2 → L1) and write-back/write-through (L1 → L2). Not modified; only observed, plus instrumentation hooks (Section 6.3).
- **Model runner.** Computes prefill for the uncached suffix and decodes output tokens.

### 3.2 The lifecycle of one request

1. **Match.** The scheduler hands the prompt's token sequence to the cache's `match_prefix`, which walks the radix tree from the root and returns the longest stored prefix, segment by segment, with each segment's location (L1, L2, or both).
2. **Route by segment.**
   - Segment in L1: used in place. No movement, no compute.
   - Segment in L2 only: the HiCacheController loads it back (L2 → L1). SGLang overlaps this with compute layer by layer (while layer *N* computes, layer *N+1*'s KV is in flight), so load-back is partially hidden — but not free (Strata's warning, §2.6).
   - Segment in neither tier: the model runner recomputes it (prefill).
3. **Compute.** Prefill processes only the uncached suffix; decode then emits tokens one at a time while new KV is written into L1.
4. **Insert.** At request end (or during chunked prefill), newly computed prefix segments are inserted into the tree. The write policy decides when an L2 copy exists: this project fixes `write_through` as the main setting, so an L1 eviction never silently means "data gone" — L1 loss and true loss stay distinguishable, which the M0–M3 attribution depends on.
5. **Evict.** When a new request needs L1 space and none is free, eviction runs. Only leaf nodes not locked by a running request (`lock_ref = 0`) are eligible. The order is set by the arm's policy (LRU; session-aware ordering; tlru; or, in the increment arm, the demote logic of Section 9). A node evicted from L1 that still has an L2 copy is re-marked host-only in the tree (a later hit takes the load-back path); if L2 is also full, L2 eviction happens too, and a segment present in neither tier returns to step 2's recompute path.
6. **Session close.** When a session ends, the harness calls `/close_session` (Unified path only). The session's references are removed; its KV is not deleted, it simply re-enters the ordinary eviction order.

### 3.3 Where the instrumentation attaches

Exactly three places, and nowhere else:

1. the **match result** (per request: hit length split by tier) — feeds the hit-rate metrics;
2. the **evict event** (what was evicted, from which tier, which session owned it, and how many turns remained until that session's next request) — feeds premature-eviction analysis;
3. the **load-back duration** (per request: tokens loaded back and time spent) — feeds class M3.

Instrumentation is behind a switch, is validated for overhead before use (Section 6.3), and never changes match, insert, transfer, or batching behavior. The policy increment (Section 9) is likewise restricted to one surface: the ordering/eligibility of eviction candidates, plus these hooks.

### 3.4 The fixed serving configuration

| Item | Locked value | Note |
|---|---|---|
| GPU | Colab NVIDIA L4, verified by `nvidia-smi` at the start of every session | 22.5 GB VRAM, 58 SM, host RAM ≈ 53 GB, 12 CPUs (measured allocation shape, two allocations, 2026-12-09) |
| Model | Qwen3-8B-FP8 (`Qwen/Qwen3-8B-FP8`), served **without** an extra `--quantization` flag (the checkpoint is already FP8) | Dense model, FULL cache component only — the cleanest story. Fallback: §14 |
| KV dtype | BF16 (the FP8 is in the weights, not the cache) | Drives the capacity model, Section 4 |
| SGLang | One pinned version/commit for the entire project | Candidates 1.0.0 / 0.5.19 — §14. `pip freeze` archived |
| Write policy | `write_through` (main); `write_through_selective` only in a sensitivity subset | See step 4 above |
| Page size | 64 (aligned with the official HiCache benchmark) | Verified against the pinned version's `--help` in Week 1 |
| Measurement flags | Cache report and metrics enabled (exact flag names verified per Appendix A) | Required by Section 6 |
| Explicitly off | L3 storage backend, PD disaggregation, speculative decoding, LMCache layer | Non-goals, §1.4 |

---

## 4. Capacity model

This section separates three kinds of quantity, because confusing them is how capacity claims go wrong: **(A) pure arithmetic** (follows from the model's shape), **(B) measured allocation facts** (observed on the actual Colab account), and **(C) values that must be calibrated in Week 1** from server startup logs before any formal number is produced.

### 4.1 Per-token KV size (A: arithmetic)

Qwen3-8B has 36 layers, 8 KV heads (grouped-query attention), and head dimension 128, with KV stored in BF16 (2 bytes per element). Per token, the cache holds a key and a value for every layer:

```
36 layers × 8 KV heads × 128 head_dim × 2 (K and V) × 2 bytes = 147,456 bytes ≈ 144 KiB/token
```

For comparison, the often-quoted 128 KiB/token figure belongs to Llama-3.1-8B (32 layers, same head geometry). **128 KiB/token must never be used in a Qwen3-8B calculation** — this exact substitution error is one of the things Review Round 1 checked for (see `REVIEWS.md`).

Derived quantities (A):

| Quantity | Value | Derivation |
|---|---|---|
| Shared prefix (3,072 tokens) | ≈ 432 MiB | 3,072 × 144 KiB; stored once in the tree, shared by all sessions |
| One session at its last turn (≈ 6,460 tokens total, §5.2) | ≈ 0.89 GiB total path; ≈ 0.47 GiB session-private part | 6,464 × 144 KiB ≈ 0.89 GiB; private part = 3,392 tokens × 144 KiB ≈ 0.47 GiB |
| Per-turn growth (448 tokens) | ≈ 63 MiB | 448 × 144 KiB |

### 4.2 What fits on the card (B + C)

Measured allocation facts (B): the Colab account is Colab Pro; the L4 allocation measured twice on 2026-12-09 provides 22.5 GB VRAM (23,034 MiB), ≈ 53 GB host RAM, 12 CPUs, ≈ 236 GB disk, CUDA 13.0, torch 2.14.1+cu130. Selecting "A100" in the runtime menu allocated an L4 both times (2/2 downgrades), and "G4" never connected (0/2) — which is why the L4 is the formal GPU and no other card's numbers may enter the formal tables.

Budget arithmetic (A, on B's facts): FP8 weights ≈ 8–9 GB, plus runtime overhead, leaves ≈ 12–13 GB of VRAM for the L1 KV pool, i.e. on the order of **87,000–95,000 tokens of L1 capacity** (12–13 GiB ÷ 144 KiB/token). L2 lives in host DRAM (≈ 53 GB total, shared with the OS, Python, and the server process), so L2 capacity is a **(C) calibrate-in-Week-1** value read from the server's startup log under the chosen `--mem-fraction-static` and `--hicache-ratio` settings — it is not asserted here.

### 4.3 Why the knee is reachable (A, given C)

A session's full path reaches ≈ 6,460 tokens by turn 8, but sessions share the 3,072-token prefix, so the *aggregate* working set at session count S is approximately:

```
working set(S) ≈ 432 MiB (shared, once) + S × ≈ 0.47 GiB (private, final-turn sizes)
```

At S = 64 that is ≈ 30 GiB of distinct KV — well above the ≈ 12–13 GB L1 estimate and in range of a realistic L2. The session sweep S ∈ {4, 8, 16, 24, 32, 48, 64} therefore spans working-set / (L1+L2) ratios from roughly 0.25× to roughly 3× (the exact ratio per S is a (C) value, frozen after Week-1 calibration; Section 7.2). Two consequences are designed in from the start:

- the **primary independent variable is the ratio, not S** — plots use the ratio on the x-axis so conclusions survive a change of card or model;
- the **L1 knee and L2 knee should separate**: L1 saturates at a much smaller working set than L1+L2 combined, and the interesting region for this project is between the two, where L1 thrashes but L2 still rescues most turns (misses dominated by M1), before the second knee where M2 takes over.

### 4.4 Fallback capacity note

If the FP8 serving path blocks in Week 1 (Section 14), the fallback is a 3B-class BF16 model (weights ≈ 6 GB, L1 ≈ 15 GB). Its per-token KV differs, so Sections 4.1–4.3 must be recomputed and the trace's ratio mapping re-frozen before any formal run. Mixing numbers across the two models is prohibited for the same reason mixing GPUs is.

---

## 5. Trace design

### 5.1 Design principles

- **Reproducible.** Fixed seed. The trace is generated once into JSONL files, then replayed; every arm consumes the identical file. Arms differ only in server configuration.
- **Agent-shaped, synthetic content.** The shape follows observed agent traffic (multi-turn, append-only, tool gaps; the Dynamo write-up's coding-agent example and the HiCache blog's ~8-turn sessions). The content is synthetic — no real user conversations — but must be *tokenizer-realistic* (Section 5.4).
- **One primary independent variable.** The working-set ratio (Section 4.3). Prefix length, turn count, and gap shape are fixed at representative values and varied only in small sensitivity subsets.
- **Open-loop replay.** Requests are issued on the trace's schedule regardless of completion order, so arrival pressure is a property of the trace, not of the server's speed. The model's actual generated text is used only for ITL measurement; it is never fed back into the next turn's prompt (the next turn's prompt is whatever the trace file says). This is the standard benchmark trade-off and is stated in every report.

### 5.2 The trace shape (frozen in Week 1; changes void prior numbers)

| Parameter | Locked value |
|---|---|
| Shared prefix | 3,072 tokens (system prompt ≈ 2K + tool schemas ≈ 1K), byte-identical for all sessions |
| Turns per session | 8 |
| Growth per turn | ≈ +448 tokens: assistant reply 128 + tool result 256 + user instruction 64 (±10% jitter, fixed seed) |
| Final-turn prompt length | 3,072 + 256 (turn-1 private task) + 7 × 448 ≈ 6,460 tokens (exact per-session lengths are whatever the generator emits and asserts; see §5.4) |
| Output length | Fixed 128 tokens per request |
| Decoding | Greedy (temperature 0), so decode cost is constant and TTFT differences come from the cache, not sampling noise |
| Tool gap | Defined as **the number of other sessions' requests that interleave** between this session's consecutive turns — because eviction is caused by other requests, not by wall-clock time. Tiers: tight round-robin (≈ 0 gap), short gap (≈ 4 interleaved requests), medium gap (≈ 16 interleaved requests). Wall-clock gap equivalents are recorded but are not the control variable. (A TTL-based design would need wall-clock; this project's increments do not use TTL as the trigger — see Section 9.) |
| Concurrent sessions S | {4, 8, 16, 24, 32, 48, 64}, re-expressed as working-set ratios after Week-1 calibration (§4.3) |

### 5.3 Hit-rate buckets (defined by theoretical hit rate under an infinite cache)

A bucket is a property of the *trace*, computed before replay by first-appearance accounting: a prompt token counts as theoretically reusable if its segment has already appeared earlier in the trace — for the shared prefix, in any earlier session's turn (so the very first session's first turn contributes no reusable shared tokens); for private segments, in the same session's earlier turns. The token-weighted sum of reusable tokens over the trace is the bucket's theoretical hit rate — the ceiling any real cache can at best reach, and the same first-appearance accounting the M0 class in §6.3 uses, so the ceiling and the attribution can never disagree.

| Bucket | Construction | Theoretical hit rate |
|---|---|---|
| 0% | No overlap at all: every request is a fresh, unrelated prompt (no shared prefix, no multi-turn append) | 0% — the negative control. If any policy "improves" this bucket, the measurement pipeline is broken, and that is its job to reveal. |
| 50% | Shared prefix halved (≈ 1.5K) plus a per-turn, never-reused private segment of similar size; append structure otherwise identical | ≈ 50% |
| 80% | The standard shape of §5.2: shared 3,072 tokens plus append-only history; reusable fraction reaches ≈ 80% in the middle and late turns | ≈ 80% — the main bucket, the most agent-like |

The 80% bucket carries the headline results; the 50% bucket tests whether a policy still pays when only half the traffic is reusable; the 0% bucket exists only to validate the pipeline (one row per arm, Section 7).

### 5.4 Generator assertions (the trace is guilty until asserted innocent)

The generator must assert, and the harness must re-check before freezing:

1. **Exact token counts.** Every segment (shared prefix, each turn's additions) is encoded with the target model's tokenizer and its token length asserted against the design value within the stated jitter. Filling space by repeating one character or one token is forbidden: repetition produces pathological token distributions and unrealistic prefix matching.
2. **Private segments genuinely differ.** Each session's private segments are generated from a session-specific seed; the generator asserts pairwise non-identity of private segments across sessions (identical private segments would inflate the hit rate by sharing subtrees that should be private).
3. **Append-only integrity.** Turn *t+1*'s prompt has turn *t*'s prompt as an exact token prefix (asserted token-for-token), so reuse is possible in principle on every turn.
4. **Theoretical hit rate matches the bucket.** The generator computes the token-weighted theoretical hit rate from the emitted trace and asserts it lands in the bucket's band (0% exact; 50% and 80% within ±3 points of nominal). A trace outside its band is regenerated, never relabeled.
5. **Determinism.** Same seed → byte-identical JSONL (checked by hash). The frozen trace's hash is recorded in the environment fingerprint (Section 7.1, Stage 0).

### 5.5 Per-request record

For every replayed request the harness logs: `session_id, turn_idx, arrival_idx` (global arrival order), `prompt_tokens, cached_tokens` (from the server's cache report), `ttft, itl_mean, itl_p95, finish_status`. Server-side, the cache report and metrics endpoints are enabled (exact flags per Appendix A), providing `cached_tokens` per request and the aggregate counters used in Section 6.

---

## 6. Measurement methodology

### 6.1 Metrics (one definition each; no alternative definitions anywhere in the project)

| Metric | Definition | Source |
|---|---|---|
| TTFT | Request issued → first output token received; reported as mean / P50 / P95 per cell | Harness timing on the streaming response (first chunk) |
| ITL | Gap between consecutive output tokens; mean / P95 per cell | Harness timing |
| Throughput | Completed requests and output tokens per unit time, per cell | Harness totals |
| Token hit rate | Σ `cached_tokens` / Σ `prompt_tokens` over the cell (token-weighted, the vLLM hits/queries definition — never a per-request "did it hit" average) | Server cache report + metrics |
| Evicted tokens | Total tokens evicted from L1 (and, where exposed, L2) during the cell | Server metrics + instrumentation counters |
| Load-back volume / time | Tokens moved L2 → L1 and the cumulative time spent moving them | Metrics where available; otherwise the §3.3 event hooks |

### 6.2 Three cuts of hit rate (always reported together)

1. **Overall** — the headline number, and the most misleading one if reported alone.
2. **Shared segment** — hits on the 3,072-token shared prefix only. This segment is hot for every session and usually survives; it inflates the overall number.
3. **Session-private segment** — hits on a session's own conversation history only. This is where thrashing actually happens, and it is the cut the knee definition (Section 7.3) uses. Reporting only the overall cut would let the shared segment mask the phenomenon the project exists to measure (the same value asymmetry the Dynamo write-up's block-value table describes).

Every cell also reports its bucket's **theoretical ceiling** (Section 5.3); the gap between measured and ceiling is the quantity the cache system lost.

### 6.3 Miss attribution: M0–M3

For each request, missed tokens = `prompt_tokens − cached_tokens`. Each missed token is assigned to exactly one class:

| Class | Meaning | How it is determined |
|---|---|---|
| **M0 — never cached** | This prefix segment was never computed before (first turns, genuinely new private content). An expected miss; not the system's fault. | Known a priori from the trace: the generator knows each segment's first-appearance position. |
| **M1 — evicted from L1, hit in L2** | The segment left fast memory but an L2 copy existed; the turn paid a load-back instead of a recompute. | The server's per-tier hit counters give L2-hit tokens directly. |
| **M2 — evicted from both tiers** | The segment was computed in an earlier turn, was theoretically reusable this turn, and is in neither tier: full recompute. **This is the thrashing core and RQ2's headline number.** | Theoretical reusable tokens − L1 hits − L2 hits, excluding M0 segments. |
| **M3 — in L2, but load-back did not land in time** | A copy existed in L2, but the prefetch/load-back did not complete before the scheduler needed the tokens, so they were recomputed anyway. | Hardest to separate: requires aligning evict/load-back event logs with request timing (hooks in §3.3, log format modeled on the #35808 proposal: `[HICACHE] rid= event= tier= tokens= session=`). |

**The honest fallback, decided in advance:** if Week-2 validation shows the available signals cannot separate M3 from M2, the project reports **M2+M3 merged**, states the instrumentation limit in every table that uses it, and treats that limit itself as a finding (it is exactly the missing transfer-failure metric of issue #35808). Splitting M3 cosmetically — assigning it a plausible-looking share without a signal that separates it — is prohibited.

**Premature eviction (the direct evidence for RQ2).** The analysis joins the eviction event log against the trace: a *premature eviction* is an eviction of a session-private segment that occurs after turn *t* inserted it and before turn *t+1* of the same session arrives. The project reports premature-evicted tokens as a share of recomputed tokens, and archives at least one complete timeline case (a concrete session whose turn-*t* KV is evicted during its gap and recomputed at turn *t+1*) as primary evidence.

**Instrumentation overhead gate.** Before any attributed number is trusted, the event logging is A/B-checked: TTFT with logging on vs. off must differ by < 2% on a reference cell. If it exceeds 2%, per-event logging is replaced by aggregate counters (losing the timeline case, which is then reported as a limitation), rather than accepting polluted timings.

### 6.4 Measurement hygiene (non-negotiable rules)

1. **Frozen harness and trace.** Both freeze in Week 1. Changing the harness after freezing voids all prior numbers; any forced change re-runs every affected cell.
2. **Fresh server per cell.** Each cell starts from a freshly restarted server. Clearing the cache via an API call is not a substitute: residual state from the previous arm is the single most fatal contamination source (a warm shared prefix silently inflates the next arm's hit rate).
3. **Warmup discarded.** Each cell first replays a warmup pass (the 0% bucket's small trace), discarded in full, so model load, kernel compilation, and allocator warm-up never enter a measurement.
4. **Repetitions and variation.** Every cell runs ≥ 3 times; the reported value is the median. A cell whose (max − min) / median exceeds 5% is re-run until stable or flagged untrustworthy in the results table — never silently averaged.
5. **Interleaved run order.** Arms are run in ABBA or randomized order across repetitions, so machine warm/cold drift cannot systematically favor one arm.
6. **One session per cell.** A cell completes inside a single Colab session. If the session disconnects mid-cell, the whole cell is discarded and re-run; numbers from two half-cells are never spliced.
7. **GPU verification.** `nvidia-smi` confirms an L4 at session start; the environment fingerprint (GPU, VRAM, host RAM, driver, CUDA, `pip freeze`, SGLang commit, model ID, trace hash) is saved with the results. Numbers from a different GPU model are quarantined, never mixed into formal tables.
8. **Immediate persistence.** Raw logs and per-request records are written to Drive at the end of each cell (`results/<date>/<arm>/<bucket>/S<sessions>/run<n>/`), not at the end of the session — a disconnect must not be able to take finished cells with it.
9. **Formal numbers only from the matrix.** Smoke-test and debugging numbers never enter a report, a plot, or a resume bullet.

---

## 7. Experiment matrix and per-cell protocol

### 7.1 The pipeline (every cell, no skipped steps)

- **Stage 0 — Session start check (~10 min, once per Colab session).** Run `nvidia-smi`: the GPU must be an NVIDIA L4 (22.5 GB); otherwise reconnect and do not measure. Confirm host RAM ≈ 53 GB and disk headroom. Re-run the Week-1 install script (never hand-install packages piecemeal; versions drift). Record/compare the environment fingerprint (§6.4 rule 7). *Pass criterion: fingerprint matches the frozen reference, or the difference is understood and logged before any run.*
- **Stage 1 — Week-1 calibration (once per project; Section 7.2).** Produces the frozen matrix. *Pass criterion: frozen matrix file + calibration record saved; per-cell time measured at S=16 and the full matrix projected inside the §7.5 budget (else apply the cut order before freezing).*
- **Stage 2 — Per-cell run.** (a) Restart the server with the cell's arm configuration. (b) Replay the warmup trace; discard it. (c) Replay the cell's trace open-loop with cache report and metrics on. (d) Persist raw output to Drive immediately. (e) On-the-spot acceptance: log free of errors; completed request count equals the trace's request count; hit rate in a sane range (the 0% bucket must be ≈ 0; an anomaly stops the line until explained). (f) Repeat to ≥ 3 runs per cell; median; variation rule §6.4-4. (g) Disconnect at any point = the in-progress cell is void; re-run it whole.
- **Stage 3 — Baseline matrix execution (Week 2).** Order: the 80% bucket's main table first, then the 50% bucket in the same shape, then the 0% validation row. Plot each arm's private-segment hit rate vs. working-set ratio the same day it finishes — a wrong-shaped curve (e.g., flat everywhere) is a trace problem to fix now (Section 10), not a result to explain later. *Pass criterion: every cell has ≥ 3 accepted runs with a median and a variation flag (§6.4-4), and the 0% row reads ≈ 0 for every arm; a failed 0% row invalidates the pipeline, not just that row, and stops the stage until the cause is found.*
- **Stage 4 — Knee marking and attribution (Week 2, second half).** Mark knees by the pre-written rule (§7.3). Produce the M0–M3 table and the premature-eviction share; archive ≥ 1 premature-eviction timeline case. Decide Increment B's idle threshold from the gap distribution observed here. *Pass criterion: knee figure + attribution table + one timeline case exist and are saved.*
- **Stage 5 — Increment evaluation (Weeks 3–4).** Protocol in Section 9.4.
- **Stage 6 — Reproduction check (Week 5).** From a fresh session, the README's single reproduction path must regenerate the headline numbers within ±10%. Every resume number is traced back to its cell, run set, and median in the worklog; a number that cannot be traced is not used.

### 7.2 The matrix

Baseline arms are **A, B, C, D** as defined in Section 8. (Naming note: in the increment phase, "C+B" denotes arm C plus the Section-9 increment. The letter D is reserved for the tlru baseline everywhere in this project; it never denotes the increment.)

| Dimension | Values |
|---|---|
| Arm | A / B / C over the full grid; D over the knee subset (below) |
| Bucket | 80% (main), 50%, 0% (validation row only) |
| Sessions S | 4, 8, 16, 24, 32, 48, 64 — re-expressed as working-set / (L1+L2) ratios ≈ 0.25×, 0.5×, 0.75×, 1×, 1.5×, 2×, 3× after Week-1 calibration, then frozen |
| Interleaving | Tight round-robin (main); gap tiers (short ≈ 4, medium ≈ 16 interleaved requests) only in the 80% bucket near the knee |
| L2/L1 ratio | Main setting `hicache-ratio = 2`; sensitivity subset {1, 4} at the three S points nearest the knee |

Cell count (baseline phase):

| Block | Cells |
|---|---|
| 80% bucket: 3 arms (A/B/C) × 7 S | 21 |
| 50% bucket: 3 arms × 7 S | 21 |
| 0% bucket: 3 arms × 1 row | 3 |
| Sensitivity subsets (L2 ratio × knee S points; gap tiers × knee S points) | ≈ 12 |
| **Baseline subtotal (A/B/C)** | **≈ 57** |
| D (tlru) knee subset: 80% bucket × 7 S | 7 |
| **Baseline total** | **≈ 64** |

Each cell contains S × 8 requests (512 requests at S = 64) and is run ≥ 3 times (Section 6.4). The increment-phase cells (C vs. C+B at three representative ratios, ablation cells — *ablation*: switching the mechanism off one component at a time to see which part earns the effect, §9.3 — and the S=4 regression check) are additional and are budgeted in §7.5; the D comparison at those ratios reuses D's baseline cells (§8.5) and adds no new runs.

### 7.3 The knee, defined before any data exists

For each arm, plot private-segment hit rate against the working-set ratio. **The knee is the first ratio at which the private-segment hit rate falls more than 10 percentage points below the bucket's theoretical ceiling.** The rule is applied mechanically; moving it after seeing the curves is prohibited. P95 TTFT is plotted against the same axis: if the two knees do not roughly coincide, that divergence is itself a reported finding (it means the bottleneck moved to load-back or scheduling), not an inconvenience to be smoothed over.

### 7.4 What each phase must produce

| Phase | Artifact |
|---|---|
| Week-1 calibration | Frozen matrix file; actual L1/L2 token capacities from startup logs; per-cell time at S=16; flag-verification record for all four arms (Appendix A order) |
| Baseline matrix | Per-cell medians + variation flags; hit-rate-vs-ratio curves per arm (three cuts, §6.2) |
| Attribution | M0–M3 shares per arm at and beyond the knee (or M2+M3 merged, §6.3); premature-eviction share; ≥ 1 timeline case |
| Increment | Section 9.4 comparison tables, ablation table, low-concurrency regression result |

### 7.5 Budget arithmetic (to be re-based on Week-1 per-cell timings)

The account balance measured on 2026-12-09 was ≈ 79 compute units at an L4 burn rate of ≈ 2.81 units/hour, i.e. **≈ 28 hours of formal measurement** is the hard ceiling for the whole project. Planning estimate, with the explicit caveat that Week 1 replaces these per-cell guesses with a measured S=16 cell time and re-projects before freezing:

| Block | Runs (cells × reps) | Planning estimate |
|---|---|---|
| Baseline A/B/C (≈ 57 cells) | ≈ 171 | ≈ 10–13 h |
| D knee subset (7 cells) | 21 | ≈ 1.5–2 h |
| Increment phase (comparisons + ablation + regression check) | ≈ 40–50 | ≈ 4–6 h |
| Calibration, smoke tests, re-runs of flagged cells, disconnect losses | — | ≈ 4–5 h |
| **Total** | | **≈ 20–26 h, inside the ≈ 28 h ceiling with a thin reserve** |

Two cautions bind this table. First, cell time scales roughly with requests per cell (S × 8), so a single per-cell average is only a planning shorthand: the Week-1 projection must be built per S value (measure S=16, scale by request count, spot-check at S=64) rather than by multiplying one average by the cell count. Second, if the Week-1 projection exceeds the ceiling, the cut order of Section 10 applies *before* freezing — the matrix is never frozen in a shape the budget cannot finish.

---

## 8. Baselines: the four arms and what each one is for

| Arm | Configuration | Role in the argument |
|---|---|---|
| **A — L1-only** | Radix cache, no HiCache (no L2) | The floor. Shows what a single tier does and isolates L2's contribution by its absence. Without A, "L2 helped" is an assertion; with A, it is a subtraction. |
| **B — HiCache + LRU** | HiCache L1+L2, HiRadixCache, default LRU eviction | The original two-tier baseline: tiering with no session awareness at all. The gap B − A prices the second tier; the gap C − B prices session awareness. |
| **C — Unified + session-aware** | UnifiedRadixCache + HiCache + shipped session-aware eviction (soft protection, §2.4) | The current upstream state of the art for retention semantics, and **the increment's own baseline**: the increment is built on C and is only ever claimed against C, never against the weaker B. |
| **D — C with tlru** | Arm C's configuration with `--radix-eviction-policy tlru` | The strongest shipped baseline (Section 2.4): a policy designed for this exact metric (multi-turn tail TTFT). D runs at least the knee subset (80% bucket × all S). The increment's headline claim is judged against D: beating B and C but not D means the increment did not beat the state of the art, and the report must say so. |

Two integrity rules follow from this table:

1. **No arm may be dropped to save time.** The four arms are the comparison design, not a menu. If the budget forces cuts, cells are cut by the Section 10 order (bucket density and subsets first), never by removing an arm — a three-arm version of this project would misattribute shipped functionality (C's soft protection, D's tail optimization) to the increment.
2. **Path risk is named, not hidden.** Session-aware eviction exists only on the Unified path (§2.4). Week 1 must verify, on the pinned version with the chosen model, that (a) the Unified path opens HiCache, and (b) `session_id` handling is observable in metrics. If the Unified path does not work in this setting, arms C and D cannot run as defined; the fallback (Section 10) rebuilds the increment on arm B's HiRadix path, and the plan's claims shrink accordingly — they are never silently re-based onto different arms.

Implementation cut points (to be re-verified against the pinned version's files in Week 1; upstream `main` is mid-refactor and is not a reference): the legacy path lives in `mem_cache/radix_cache.py`, `mem_cache/hiradix_cache.py`, and `mem_cache/evict_policy.py`; the Unified path lives under `mem_cache/unified_cache/`, where the FULL component's eviction-candidate ordering is the increment's only permitted surface (plus the §3.3 instrumentation hooks).

---

## 8.5 Fixed comparison method for the increment (binding on Section 9)

- The increment arm (C+B) is compared **only against C** for its primary claim, at three representative ratios: **before the knee, at the knee, and at 2× past the knee** (ratios taken from arm C's knee, marked under §7.3's rule).
- At each point: private-segment and overall hit rate, P95 TTFT, and throughput differences are all reported — including where they are negative.
- **Low-concurrency regression check:** at S = 4 (well before the knee, cache space plentiful), C+B is run against C. If the increment is more than 2% slower there, that cost is reported in the headline table, not in a footnote.
- **D comparison at the same points:** arm D's §7.2 subset already covers the full 80%-bucket sweep, so the three comparison ratios are read from D's existing cells at the nearest swept S points — no duplicate D cells are run in the increment phase. The increment's claim is phrased relative to D as well (§8, rule under the table).

---

## 9. Policy increment B: idle-triggered demote (primary), and the fate of A and C

### 9.1 The design

**Trigger.** Each live session carries an idle counter: the number of *other sessions' requests* that have been admitted since this session's last request completed. When the counter crosses a threshold N — set in Week 2 from the observed gap distribution and the knee location (Stage 4, §7.1), then frozen — the session is declared *idle* for policy purposes. (The counter is in interleaved requests, not seconds, for the reason given in §5.2: eviction pressure is generated by requests.)

**Action.** For an idle session's L1-resident private segments, in this order:

1. **Write through to L2 first.** Ensure a complete L2 copy of the segment exists (enqueue the write on the HiCacheController's write path and confirm completion).
2. **Only then release L1.** Mark the segment host-only in the tree and free its L1 space, so active sessions can use it.
3. **Failure keeps L1.** If the L2 write fails or does not complete, the L1 copy is kept. Demote must never be a path to data loss: a failed demote leaves the system exactly as arm C would have it.

**Cap.** The total volume of KV held under demote management is capped at a fixed fraction of L1 (the cap value is a Week-3 tuning constant, reported with the results; the ablation in §9.3 includes cap = 0, which degenerates to arm C). The cap exists for the same reason upstream rejected hard pins: retention without a bound can starve live traffic.

**What demote is not.** It is not an eviction (nothing is discarded; the data's residence changes tier), not a pin (nothing is protected from later L2 eviction), and not a scheduler change (admission and batching are untouched). Its expected benefit is narrow and falsifiable: sessions that return after a gap should find their KV in L2 (an M1, paying load-back) instead of nowhere (an M2, paying full recompute), and active sessions should see less L1 pressure in the meantime. Its expected cost is equally explicit: extra L1 → L2 write traffic, and a returning session pays load-back for segments that — had nothing been done — might have survived in L1 anyway. Both sides are measured (§9.4); the low-concurrency check (§8.5) exists to catch the second cost where it is largest relative to the benefit.

### 9.2 Why this cut is the increment (and the evidence that it is unoccupied)

The saturation survey (source file `04-saturation-gap-review.md`) searched the upstream repository and the Dynamo documentation for this exact cut — *idle-triggered, proactive, L1 → L2 demote on UnifiedRadixCache + HiCache* — and found neighbors, not the thing itself:

- PR #27058 (merged, 2026-06) frees a closed session's KV in bulk; it does not demote it to L2, and its tagging is LRU-neutral.
- RFC #29099 (2026-06-24) proposes idle-session *slot* preemption for `StreamingSession`; the action is a soft-evict release of a serving slot, not a tier demote of KV data.
- Dynamo's priority eviction demotes low-priority data to host *passively, in eviction order, when the GPU is full* — it is not idle-triggered and not proactive.
- RFC #27574 lists a Demote *execution API* as TODO in its router/L3 form; the single-engine L1↔L2 form is not what that RFC builds.

"No implementation found" is stated with the survey's own limits (§2.8): GitHub search was not exhaustive and Slack was unverifiable. The claim made in this project's outputs is therefore always "no shipped implementation was found in a cited survey," never "nobody has ever done this."

### 9.3 Ablation design (which part earns the effect)

An *ablation* is a controlled dismantling: the mechanism is switched off one component at a time so the numbers show which component earns the effect. At the three §8.5 ratios, the following cells isolate the increment's components (full on/off ends are mandatory; middle cells are first in the increment-phase cut order):

| Cell | Trigger | Write-to-L2 action | Purpose |
|---|---|---|---|
| C (baseline) | — | — | The comparison point |
| C + trigger only | on | off (segments merely re-ordered in eviction priority) | Separates "knowing who is idle" from "moving the data" |
| C + action only | off (demote applied on ordinary L1 eviction instead of on idle) | on | Separates proactive timing from the write-through mechanics |
| C+B (full) | on | on, with cap | The increment as designed |
| C+B, cap = 0 | on | on, cap 0 | Degeneracy check: must reproduce C within noise |

Behavioral verification (not just code review) gates all of this: a minimal trace (one session, two turns, enough interleaved filler requests to cross N) must show, in the logs, the demote event emitted from the module that was actually modified, followed by an L2 hit on the session's return turn. If any of the three observations is missing, the change is in the wrong layer and results are void until fixed.

### 9.4 Evaluation protocol

Stage 5 of §7.1 executes §8.5 exactly: C vs. C+B at the three ratios (hit rate both cuts, P95 TTFT, throughput), the §9.3 ablation cells at the same ratios, the S = 4 regression check, and the D comparison read from D's existing cells (§8.5). **Both outcomes are publishable within this project:** if C+B beats C and at least matches D at the knee, the increment claim stands as designed; if it does not, the deliverable becomes the knee map plus attribution (the honest-negative path, Sections 12–13), with the demote prototype reported as measured-and-insufficient. Deciding which of these two stories the data tells is a Week-4 event, not a Week-0 assumption.

### 9.5 Increment A (capped PIN + TTL): cut, with reasons

A is **not** built. The evidence is §2.5: Dynamo's documentation (updated 2026-06-29) already ships the complete mechanism on this very engine — `cache_control` → `pin_prefix`, the worker-side cap `SGLANG_HICACHE_MAX_PINNED_RATIO`, TTL clamped to 300–3600 s, implemented as host-copy retention. A Mooncake-L3 bounded pin has a proof of concept with A/B numbers in RFC #27574, and vLLM is pursuing the same pin in its KvHint work (vllm-project/vllm issue #51428). Rebuilding A would reproduce a shipped feature. One narrow leftover exists — adding a TTL / protected-token budget to PR #29173's session references inside a single engine, as its reviewer suggested — but that is hygiene on someone else's TODO list, not a policy contribution, and it would weaken the project's second resume bullet. It is recorded here so the decision is auditable, and it is not scheduled.

### 9.6 Increment C (tool-gap prefetch): narrowed backup only

C survives only in a narrowed form: **single-engine, local L2 → L1 prefetch, triggered by the tool-gap pattern, with no router and no dummy request.** The general concept is already shipped elsewhere — Dynamo's `speculative_prefill` does it at the router layer with a fake `max_tokens=1` request; HiCache has its own L3 prefetch policies; RFC #27574's Prefetch API is the router/L3 version. C is activated only if Week-2 attribution shows M1+M3 dominating M2 (i.e., the data is usually *there*, just late), in which case timing, not retention, is the bottleneck and C's narrow form is the honest response. Its known risk is stated now: load-back already overlaps compute, so a local prefetch may move no measurable needle — which is why C is a backup decided by attribution evidence, never a parallel second increment. This project builds **one** increment; if C activates, it replaces B as that one increment and Sections 9.1–9.4 are re-issued for C before any code is written.

---

## 10. Risks and cut order

### 10.1 Risk register

| # | Risk | Likelihood / impact | Response |
|---|---|---|---|
| R1 | The Unified path does not open HiCache, or session handling is not observable, on the pinned version + chosen model | Medium / high | Fall back to arm B's HiRadix path for the increment (cut point moves to `evict_policy.py`); the story becomes "adding session-aware ordering where none exists." Arms C/D as defined cannot run; claims shrink to what the running arms support, and the substitution is declared in every output. |
| R2 | No thrashing is measurable (hit rate flat across the sweep) | Medium / high | Suspect the trace before the engine, in this order: shared segment too dominant (report the private cut), S too small, L2 so large it absorbs everything. Adjust: L2 ratio → 1, raise S, re-check the private cut. If it is still flat, close honestly: the deliverable is the measured proof that, at this shape, L2 already suffices and eviction is not the bottleneck — with numbers (this is the §13 honest-negative path). |
| R3 | Upstream merges a complete session policy mid-project | Low / medium | The measurement half (RQ1/RQ2) is already half the value; the increment shrinks to a reproduction + marginal comparison against the new upstream state, and the worklog records the change of circumstances. |
| R4 | Colab disconnects / allocation changes | High / medium | Mitigated by design: L4-only verification per session, one cell per session-segment, whole-cell re-runs, immediate Drive persistence (§6.4). The ≈ 28 h budget in §7.5 already carries a re-run allowance; it is not spent twice by pretending disconnects won't happen. |
| R5 | Instrumentation pollutes the timings it measures | Low / medium | The §6.3 overhead gate (< 2% on/off) runs before attribution is trusted; on failure, fall back to aggregate counters and report the lost timeline capability as a limitation. |
| R6 | Wrong-layer edit: the increment is implemented in a code path the benchmark does not exercise | Medium / high | The §9.3 behavioral gate (minimal trace → demote event in logs from the modified module → L2 hit on return) is mandatory before any increment cell runs. Code review alone never satisfies this gate. |
| R7 | M3 cannot be separated from M2 | Medium / low | Pre-decided (§6.3): report M2+M3 merged with the limitation stated. This is a planned outcome, not a failure mode discovered late. |
| R8 | FP8 serving path blocks (kernel, version, or flag problems) | Medium / medium | The §14 fallback (3B-class BF16) is decided in Week 1 on evidence, the capacity model is recomputed, and no FP8-path numbers are mixed with fallback numbers. |
| R9 | Scope creep (L3, a second model, scheduler changes, a dashboard) | High / high | Every candidate feature must name which resume bullet it feeds (§13); if it feeds none, it is cut and recorded under future work. The cut list already decided: L3 comparisons, second-model comparisons, re-implementing the policy on vLLM, a CPU-simulator-first detour (backup only if GPUs become unavailable), and any live dashboard (static plots suffice). |

### 10.2 Cut order (when time or budget runs short — apply in this order, never improvise)

1. Reduce the S density of the 50% bucket (keep the 80% bucket complete).
2. Drop the L2-ratio sensitivity subset.
3. Drop the gap-tier sensitivity subset.
4. Drop the middle ablation cells (keep the full-on vs. full-off ends).
5. Reduce D's subset from 7 S points to the three §8.5 ratios.

**Never cut:** the 80% bucket main table, the miss attribution, the low-concurrency regression check, the one-command reproduction, or any arm (§8, integrity rule 1).

---

## 11. Timeline: five weeks, with weekly unaided holdouts

Effort basis: with an AI coding agent drafting the mechanical parts (setup scripts, generator and harness scaffolding, table/plot generation, worklog structure), the user's active time is estimated at ≈ 36–45 hours over a 5-week calendar. The calendar does not shrink with AI assistance, because the irreducible costs are GPU wall-clock (≈ 57–64 baseline cells × ≥ 3 repetitions inside a ≈ 28 h compute budget), the user's own attribution judgments, line-by-line review of the increment, and the holdouts below. Two work items are never delegated beyond AI hints, by design (Appendix B): the M0–M3 definitions and conclusions, and the increment's core logic and layer location.

| Week | Work | Exit criteria |
|---|---|---|
| **W1 — Setup and calibration** | Pin the SGLang version (§14); verify all four arms' flags exist (Appendix A order) and the Unified path opens (§8, R1 check); write the trace generator with §5.4 assertions; build/verify the harness against the §6.4 checklist and freeze both; calibrate L1/L2 capacities from startup logs; measure one S=16 cell and re-project the budget (§7.5); freeze the matrix. | Same trace run 3× varies < 5%; frozen matrix + fingerprint saved; go/no-go on FP8 vs. fallback recorded. |
| **W2 — Knee and attribution** | Run the baseline matrix (§7.1 Stages 3–4); mark knees by the §7.3 rule; build the M0–M3 attribution (with the §6.3 overhead gate first); extract ≥ 1 premature-eviction timeline case; set Increment B's threshold N from the observed gap distribution. | Knee figure + attribution table + one timeline case exist; the B-vs-C activation decision (§9.6) is made from the attribution and recorded. |
| **W3 — Increment implementation** | Locate the cut point on the pinned version; write the increment's pseudocode unaided first (holdout), then implement: trigger, write-through ordering, failure-keeps-L1, cap. Pass the §9.3 behavioral gate. Unit/behavioral tests for the trigger and the ordering guarantee. | Behavioral gate green on the minimal trace; ablation cell definitions frozen. |
| **W4 — Increment evaluation** | Execute §9.4: C vs. C+B at the three ratios, ablation cells, S=4 regression check, D comparison from existing cells. Record negative cells as-is. Decide which story the data tells (increment stands / honest-negative). | Complete comparison tables; every negative result present in the tables, not edited out. |
| **W5 — Reproduction and write-up** | One-command reproduction from a fresh session (±10%); finalize the worklog; fill the §13 resume numbers from traced cells only; write the honest-boundaries statement (what the project did not do: M3 merged if applicable, single-GPU noise, single-engine scope). | §12 checklist fully ticked, or the unticked items explicitly carried as limitations. |

### Weekly unaided holdouts (AI off, ≈ 1–1.2 h each; fixed method)

Method, every week: **diagnose first** (write what you understand and where you are stuck) → **predict first** (write the expected answer/number direction before looking) → **hint ladder only** (level 1: which document/file to read; level 2: which function; level 3: one example — each use is logged) → **unaided redo** 2–3 days later from a blank page; only the redo counts as learned.

| Week | Holdout tasks | Pass standard |
|---|---|---|
| W1 | Draw the request lifecycle from a blank page (scheduler → match → tiered hit → insert → evict → `/close_session`), labeling the module at each step. Hand-compute Qwen3-8B's KiB/token and how many tokens fit in 10 GB of L1. State the flag-verification order and why it is ordered that way. | Lifecycle matches §3.2 step-for-step, modules named; capacity arithmetic within 10%. |
| W2 | Given an unseen hit-rate-vs-ratio curve (arm names hidden), mark the knee by the §7.3 rule and say whether the bottleneck is L1 or L2. Write the M0–M3 definitions from memory, one trace example each, including the merged-report wording for inseparable M3. | Knee call agrees with the pre-written rule; no M1/M2 confusion. |
| W3 | Write Increment B's pseudocode from a blank page: trigger, write-L2-then-release ordering, failure handling, the file and function changed. Oral drill: why not A (Dynamo shipped cap+TTL), why C is only a backup, who B can hurt (a session returning right after demote pays load-back). Explain how tlru's eviction order differs from LRU's and why D might beat C near the knee. | Ordering correct (copy confirmed before release); each drill answer ≤ 2 minutes, unaided. |
| W4 | Predict, before seeing results, how removing the trigger vs. removing the write action should each degrade the ablation; then compare. Diagnose one regressed cell: increment occupancy or measurement contamination — and give the executable test that distinguishes them (restart control / ABBA). Redraw the W1 lifecycle from memory (spaced repetition). | Prediction directions correct; the distinguishing test is executable, not verbal. |
| W5 | A 20-minute recorded mock interview: the three §13 bullets plus two follow-ups each, unaided. Write the one-command reproduction walkthrough from memory, including the step most likely to break and which log indicts it. Write the 150-word honest-boundaries statement unaided. | Every number in the mock interview can be sourced to a cell and a median; the boundaries statement reads clean without AI editing. |

---

## 12. Completion criteria (all five, or the shortfall is declared)

1. **Complete baseline table.** Four arms over the 80% and 50% buckets and the S sweep (D at least over its §7.2 subset), every cell reporting TTFT / ITL / hit rate in both the overall and private-segment cuts, as medians with variation flags.
2. **A knee conclusion.** Hit-rate and P95-TTFT curves against the working-set ratio, knees marked by the §7.3 rule, with an explicit statement of whether the L1 and L2 knees separate.
3. **Attribution.** M0–M3 shares (or M2+M3 merged with the instrumentation limit stated), the premature-eviction share of recomputed tokens, and at least one complete premature-eviction timeline case.
4. **An increment verdict.** Before/after comparison against arm C at the three §8.5 ratios, the ablation table, and the low-concurrency regression number — **or**, if the increment is ineffective or the shipped session-aware mechanism proves sufficient at this scale, the same tables presented as an honest negative result. A negative verdict with numbers is a passing outcome; an unmeasured claim is not.
5. **One-command reproduction.** Trace, harness, configuration, and pinned version are fixed such that the README's reproduction path regenerates the headline numbers within ±10% in a fresh session.

---

## 13. Resume bullets (drafts; every number is a `__` placeholder until traced to a cell)

Writing rules (fixed): three bullets for the AI-infrastructure resume version; results first (XYZ form — the quantified result leads, the method follows); each bullet ≤ 2 lines; simple grammar an HR reader parses in seconds, with the depth terms kept (they are the interview surface); the three bullets partition the evidence — diagnostic numbers appear only in bullet 1, cost only in bullet 2, improvement numbers only in bullet 3 — so the set reads as one story told once, not three tellings of one result. The wording follows the standing advice this project was planned under: quantified results first (Frank Tsai's XYZ rule), one bottleneck measured end-to-end rather than a skill assembly (Pingbang Hu), and measure-the-bottleneck-then-state-the-trade-off (Allen Lu).

### 13.1 Main version (3 bullets)

1. **Locate (diagnosis).**
   > Located the thrashing knee at __× combined L1/L2 capacity for SGLang HiCache (Qwen3-8B FP8, single NVIDIA L4) and attributed __% of recomputed tokens to premature evictions of still-active sessions (M0–M3 breakdown), by building a reproducible open-loop agentic trace generator and per-request miss-attribution instrumentation and sweeping four cache configurations (L1-only, HiCache+LRU, session-aware, tlru).

2. **Change + cost (the one increment, honestly priced).**
   > Implemented idle-triggered demote in UnifiedRadixCache's eviction path: a per-session idle counter triggers write-through of L1 KV to L2 before release (a failed write keeps the L1 copy, so demote never causes a recompute), capped at __% of L1; ablation and behavioral tests isolated the effect to the trigger, at __% slowdown under low concurrency (4 sessions).

3. **End-to-end (improvement + reproducibility).**
   > Beat the strongest baseline (tlru) by __ points of token hit rate and __% in P95 TTFT at __ concurrent sessions, with throughput +__% and ITL regression under __%, over a __-cell experiment matrix (median of __ runs); released the trace, harness, and worklog for one-command reproduction on a pinned SGLang commit.

### 13.2 Compressed version (2 bullets, for the general SWE / backend resume)

The diagnosis and the change merge into one bullet; the attribution detail and the ablation narrative are dropped from the page (they remain in the worklog and are spoken in interviews). Saves ≈ 2 lines for more relevant evidence on that version.

1. > Profiled SGLang HiCache (Qwen3-8B FP8, single NVIDIA L4) under a reproducible interleaved agentic trace and located the thrashing knee at __× L1/L2 capacity, with __% of recomputed tokens from premature evictions of active sessions; implemented an idle-triggered L1→L2 demote on the session-aware UnifiedRadixCache (cap __% of L1, __% low-concurrency cost).
2. > Raised token hit rate by __ points and cut P95 TTFT by __% at __ concurrent sessions (80% target hit-rate bucket) with ITL regression under __%; published the trace generator, benchmark harness, and worklog so the headline numbers reproduce with a single command (median of __ runs, pinned SGLang commit __).

### 13.3 Honest-negative version (if the increment does not beat the baselines)

If Week 4's verdict is that the shipped mechanisms already absorb the problem at this scale, the bullets are rewritten to sell the measurement, not an improvement that did not happen:

> Showed SGLang's built-in session-aware eviction plus L2 tiering already absorbs idle-session thrashing up to a __× working-set ratio on a single L4; the idle-demote prototype changed hit rate by only __ points, so the deliverable is the knee map and the M0–M3 miss attribution that bound where retention policies stop helping.

Paired, in that case, with bullet 1 of §13.1 (the diagnosis stands regardless of the increment's verdict).

---

## 14. Open decisions deferred to Week-1 evidence

These three decisions are deliberately *not* made in this plan, because each has a cheap, decisive Week-1 test and an expensive cost if guessed wrong. Each has a pre-written decision rule so the Week-1 outcome, not preference, decides.

| # | Decision | Candidates | Decision rule (applied in W1, then frozen) |
|---|---|---|---|
| D1 | Model serving path | Qwen3-8B-FP8 (primary) vs. a 3B-class BF16 model (fallback) | Try FP8 first on the pinned version: it must serve, open HiCache, and (for arms C/D) open the Unified path. If any of the three blocks after a bounded debugging budget (one W1 day), switch to the fallback, recompute Section 4, re-freeze the trace ratios, and never mix the two models' numbers. Whichever is chosen in W1 is final for the project. |
| D2 | SGLang version | 1.0.0 (released 2026-12-04; requires CUDA 13 — the measured Colab environment has CUDA 13.0 / torch 2.14.1+cu130) vs. 0.5.19 (the last CUDA-12-era line) | Try 1.0.0 first. It is accepted only if all four arms' flags verify under Appendix A's order and a smoke cell reproduces. On any failure, fall back to 0.5.19, **stop all other work**, re-run the full flag probe, and archive `pip freeze` before proceeding. A mid-project version change is prohibited; if one is forced, every prior cell is void. |
| D3 | Capacity calibration values | The actual L1 and L2 token capacities, and the S → working-set-ratio mapping | Read from the pinned server's startup logs/metrics under the frozen configuration (§4.2–4.3). The mapping is written into the frozen matrix file; hand-computed estimates in Section 4 are planning aids and are never quoted as capacities in results. |

Also deferred, but to Week 2 rather than Week 1: Increment B's idle threshold N (set from Stage-4 attribution, §9.1) and the demote cap value (set at implementation, ablated in §9.3). Both are frozen before the first increment cell runs.

---

## Appendix A. Flag and API verification order (binding)

AI assistants and release notes both hallucinate flags; this project treats a flag as nonexistent until it is found in a body source, checked in this exact order — harder evidence first, never skipping a level:

1. **The pinned version's actual `--help` output.** What the installed binary accepts is ground truth. A flag absent here does not exist, whatever any document or assistant says.
2. **The pinned version's source code.** Parameter definitions (e.g., `server_args.py`), the actual `mem_cache/` files at the pinned commit, and the metric names as defined in code. Cut points, function names, and metric names are taken from here.
3. **Official documentation.** Used as corroboration only; documentation may lead or lag the pinned version.

This order applies to launch flags, environment variables, metric names, file paths, and every flag quoted in the worklog or in a resume bullet. The Week-1 notebook's flag-probe results are the project's first application of this rule, and their output is archived with the environment fingerprint.

## Appendix B. AI collaboration rules (summary)

The full division of labor is in the feasibility review behind this plan; the binding summary:

- **AI drafts, the user verifies:** environment/setup scripts, the trace generator (against §5.4 assertions and one hand-computed theoretical hit rate), the harness (against the §6.4 checklist, line by line, before freezing), run orchestration, tables/plots, and the worklog's structure.
- **The user leads, AI only hints:** the M0–M3 definitions and every attribution conclusion (the user concludes first; AI may then critique), and Increment B's layer location and core logic (the user writes pseudocode first, verifies the layer behaviorally per §9.3, and reviews the final code line by line until it can be explained unaided — that is what the W3 holdout tests).
- **Hard rules:** the verification order of Appendix A binds all AI output; the harness freeze binds AI edits exactly as it binds human edits; no arm may be dropped on AI advice; any reply to an upstream maintainer, if that separate post-project decision is ever taken, is written by the user personally.
- **The fallback if these rules cannot be kept:** drop the increment and ship the measurement-only project (four arms + attribution + knee; two resume bullets). Keeping the increment while skipping the user's own verification is the one combination this plan forbids outright.
