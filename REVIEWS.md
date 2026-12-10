# Review Record

This file records the three review rounds that `README.md` and `PLAN.md` went through before being finalized. Each round states what was checked, what was actually found, and what was changed. Findings are listed whether or not they were flattering; a round that found nothing would not have been a review.

Review basis: the six locked source documents in the project archive (`README.md`, `01-sources-and-industry-survey.md`, `02-architecture.md`, `04-saturation-gap-review.md`, `05-ai-agent-feasibility.md`, `06-measurement-experiment-flow.md` of the Project-1 architecture set, 2026-12-09). Locked settings were treated as non-negotiable; where a source document itself contained a superseded value, the later correction (saturation review / feasibility review) governed.

---

## Round 1 — Factual accuracy and consistency with the locked sources

**Checked:** every number, date, URL, and version in both files against the source documents, item by item; a sweep for superseded settings being written back in (three-arm comparison as the final design; Increment A/B/C as an undecided three-way choice; 8B BF16 weights as the main plan; Hyak L40S or Colab A100/G4 as the formal GPU; 128 KiB/token applied to Qwen3-8B); a sweep for fabricated measurements (project results may only be `__` placeholders; external numbers must be attributed inline).

**Found and fixed:**

1. **Final-turn token count was internally inconsistent (the round's main catch).** §5.2's locked trace shape computes 3,072 + 256 + 7 × 448 = 6,464 tokens at the last turn, but §§4.1/4.3 had inherited the source architecture document's rougher ≈ 6,200 estimate, and every derived quantity inherited the error: total path size (0.87 → **0.89 GiB**), session-private size (0.44 → **0.47 GiB**), and the S = 64 aggregate working set (28.6 → **≈ 30 GiB**). §1.5's "~6.6K tokens" was likewise corrected to ≈ 6.5K. All values now derive from the locked shape in §5.2.
2. **L1 token capacity range was loose.** "85,000–100,000 tokens" was replaced by the arithmetic the text claims to show: 12–13 GiB ÷ 144 KiB/token = **≈ 87,000–95,000 tokens**, with the division printed.
3. **README overstated arm D's coverage.** It said four configurations "are swept" over the ratio; arm D (tlru) in fact runs the knee subset only. Wording corrected in README §"What this project does" to match PLAN §7.2.
4. **ThunderAgent and CONCUR were cited in §1.4 without full citations.** Two entries (§2.7, with dates, URLs, and their admission-layer solutions) were added, and the former §2.7 was renumbered §2.8; the one cross-reference to it (in §9.2) was updated.
5. **Verified clean (no change):** all 22 URLs in the two files match source-verified URLs verbatim; all dates checked (roadmap #42473 2026-10-04, #43098 2026-10-08, #21846 2026-04-01, #35808 2026-08-21, #21157 2026-03-23, #20415 2026-03-12, RFC #27574 with date explicitly marked "not shown on the fetched page," PR #29173 2026-06-24, tlru docs updated 2026-11-15, arXiv:2510.15152 2025-10-16, LMSYS blogs 2025-09-10 and 2026-08-11, session docs updated 2026-11-12, HiCache design docs updated 2026-12-03, Dynamo blog March 2026 and agentic page updated 2026-06-29, Mooncake 2024-07-01, LMCache 2025-10-08, Strata 2025-08-27, SGLang 1.0.0 released 2026-12-04); the 128 KiB/token figure appears exactly once, explicitly attributed to Llama-3.1-8B and explicitly forbidden for Qwen3 calculations; BF16 appears only as (a) the KV dtype and (b) the 3B fallback — never as the 8B main plan; no Hyak/L40S/RunPod anywhere; A100/G4 appear only in the factual allocation-downgrade record; every external performance number (2.9%–16.6%, 27.5%/23.9%/38.9%, 7.14×, 4.09×, 891K vs. 76K, 10,016 tokens, TTL 300–3600 s) is attributed to its source inline; all project results are `__` placeholders.

## Round 2 — Experiment-design review

**Checked:** whether the matrix and the ≈ 28-hour budget are mutually consistent; whether the knee definition is mechanically applicable; whether the M3 fallback is pre-written; whether ablation and the low-concurrency check are complete; whether contamination defenses (fresh restart, warmup, GPU mixing, disconnect splicing) are all present; whether every stage carries a pass criterion.

**Found and fixed:**

1. **The theoretical hit rate was ambiguous for exactly the case that matters most.** §5.3's original wording ("tokens that repeat the shared prefix or the session's earlier turns") left the first session's first turn undefined — under an infinite cache its shared prefix has never been computed, so it cannot count as reusable. The definition was rewritten as first-appearance accounting (shared segments reusable after their first appearance anywhere; private segments after their first appearance in the same session), and explicitly tied to §6.3's M0 accounting so the ceiling and the attribution can never disagree.
2. **Stage 3 (baseline execution) had no pass criterion** while Stages 0, 1, and 4 did. Added: every cell needs ≥ 3 accepted runs with median and variation flag, and the 0% row must read ≈ 0 for every arm — with the explicit consequence that a failed 0% row invalidates the pipeline and stops the stage, rather than being one bad row among many.
3. **The budget table's flat per-cell shorthand could hide an overrun.** Cell time scales with requests per cell (S × 8), so the largest cells cost roughly 8× the smallest. §7.5 now binds the Week-1 re-projection to be built per S value (measure S=16, scale by request count, spot-check at S=64), with the cut order applied before freezing if the projection exceeds the ceiling. The planning totals themselves (≈ 20–26 h against a ≈ 28 h ceiling) survived the check but are labeled estimates pending that re-projection.
4. **Arm D was double-counted in the increment phase.** §§7.2/9.4/W4 originally spoke of D "re-checks" at the three comparison ratios, but D's baseline subset already covers the full 80%-bucket sweep, which includes those ratios at the nearest swept S points. §8.5, §7.2's closing note, §9.4, and the W4 row now all state that the D comparison reuses existing cells and adds no runs — which also removes phantom runs from the §7.5 budget.
5. **Verified clean (no change):** knee rule is mechanical and pre-registered (§7.3: first ratio where the private-segment hit rate falls > 10 points below the theoretical ceiling; post-hoc relocation prohibited); M3 inseparability has a pre-written honest fallback (§6.3: merge M2+M3, state the limit, treat the limit as a finding); ablation has mandatory full-on/full-off ends plus a cap = 0 degeneracy cell that must reproduce arm C (§9.3); the low-concurrency regression check has a numeric reporting threshold (> 2% at S=4 must appear in the headline table, §8.5); contamination defenses are complete and mutually consistent across §6.4 and §7.1 (fresh server per cell, discarded warmup, ABBA/randomized order, ≥ 3 runs with a > 5% variation flag, whole-cell re-run on disconnect, per-session GPU verification and fingerprinting, immediate Drive persistence); the instrumentation overhead gate (< 2% on/off) precedes any trusted attribution.

## Round 3 — English and readability

**Checked:** English fluency throughout; every technical term explained in plain English at first use; whether an external reader (an interviewer opening the repository cold) can follow each section without the source documents; README ↔ PLAN consistency; uniformity of the `__` placeholder convention.

**Found and fixed:**

1. **"Knee" was used in RQ1 (§1.3) before any explanation.** A one-sentence gloss was added at first use ("the point on a curve where performance stops degrading gradually and starts collapsing"); the formal definition remains in §7.3.
2. **"AIMD" appeared unexpanded** in the CONCUR entry. Expanded to "additive-increase/multiplicative-decrease, the congestion-control rule borrowed from TCP."
3. **"Ablation" was first used (§7.2's closing note) without a gloss, several sections before its design section.** Two fixes: a short gloss was added at that first use, and §9.3 now also opens with the full one-sentence plain definition ("a controlled dismantling: the mechanism is switched off one component at a time…").
4. **README used "open-loop" before defining it.** A parenthetical gloss was added at its first README occurrence, matching PLAN §5.1's definition.
5. **Verified clean (no change):** all other first-use terms are glossed at first occurrence (KV cache, radix tree, HiCache tiers, eviction policy, LRU, TTFT, thrashing, working set, soft protection, tlru, M0–M3, premature eviction, write policies, open-loop replay); README and PLAN agree on status (planning), hardware, model, budget, the four arms, the increment, and the ±10% reproduction criterion; every placeholder in §13 is the same `__` token, and no placeholder leaked into the results-free sections in any other form (no "TBD", no invented example numbers); no non-English text remains in either file.

---

## Residual open items (not review failures — decisions the plan deliberately defers)

These are listed in PLAN §14 and are resolved by Week-1/Week-2 evidence, not by editing:

- **D1** FP8 serving path vs. 3B-class BF16 fallback (Week-1 decision rule in §14).
- **D2** SGLang 1.0.0 vs. 0.5.19 (Week-1 flag verification under Appendix A).
- **D3** Actual L1/L2 token capacities and the frozen S → ratio mapping (Week-1 calibration; §4's hand arithmetic is explicitly not a substitute).
- Increment B's idle threshold N and demote cap value (set from Week-2 attribution / at implementation; frozen before the first increment cell).
- Whether M3 separates from M2 with the available instrumentation (decided by the Week-2 overhead/separation validation; both outcomes have pre-written reporting forms).
