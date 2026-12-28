# W1 Findings — Environment, Version Pin, and Flag Probe

*Recorded 2026-12-14 (PT), from live Google Colab sessions run by the
assistant. All values below were observed in-cell; nothing here is copied
from documentation. This file resolves PLAN decision D2 and the flag
verification step of PLAN Appendix A for the flags listed.*

## Decision D2 — pinned version: SGLang 1.0.0

- `pip install "sglang[all]==1.0.0"` succeeds and imports cleanly in the
  environment below. **SGLang is pinned to 1.0.0 for the whole project.**
- The 0.5.19 fallback is therefore not used.

## Environment recipe (reproducible)

Colab's default Python (3.13.18) **cannot** install SGLang: the pinned
dependency chain `outlines==0.1.11 -> outlines_core==0.1.26` ships no
cp313 wheel and its sdist build fails. Both 1.0.0 and 0.5.19 fail the
same way on 3.13. Working recipe:

1. Colab runtime: GPU, **NVIDIA L4** (verify with `nvidia-smi` before
   anything else; Colab sometimes allocates T4 instead — disconnect and
   retry, never measure on T4).
2. Miniconda from repo.anaconda.com installed to `/opt/miniconda`.
   Create the env from **conda-forge only** (the default Anaconda
   channels demand a non-interactive ToS acceptance; do not accept it):
   `conda create -y -n sgl --override-channels -c conda-forge python=3.12`
   → Python **3.12.16**.
3. In the env, with `PYTHONPATH` unset (so Colab's preinstalled packages
   do not leak in): `pip install "sglang[all]==1.0.0"`.
4. Verified versions: sglang **1.0.0**, torch **2.14.1+cu130**
   (`torch.cuda.get_device_name(0)` → `NVIDIA L4`), Python 3.12.16.
5. Host: NVIDIA L4 23,034 MiB, driver 580.82.07, CUDA 13.0, host RAM
   52 GB, disk ~236 GB.

Compute-unit log: balance 76.59 before the W1 sessions, **69.34**
remaining after them (L4 sessions plus two T4 allocations that were
terminated at the GPU gate).

## Flag probe (source: actual `--help` of the pinned 1.0.0)

`python -m sglang.launch_server --help` → 1,523 lines, 545 flag blocks.

| Flag | Verdict | Evidence (exact help text) |
|---|---|---|
| `--enable-hierarchical-cache` | EXISTS (alias `--enable-hicache`) | "Enable hierarchical cache" |
| `--hicache-ratio` | EXISTS | "The ratio of the size of host KV cache memory pool to the size of device pool. Defaults to 2.0 in cache mode, 1.2 in buffer_only mode, or 0.2 for backup-only host-pool decode retraction." |
| `--hicache-size` | EXISTS | "The size of host KV cache memory pool in gigabytes. Overrides --hicache-ratio in either host memory mode." |
| `--enable-session-radix-cache` | EXISTS | "Track per-session references on UnifiedRadixCache KV entries so eviction can prefer entries from sessions that have ended, and report per-session hit rates." |
| `--session-radix-max-sessions` | EXISTS | "Maximum number of sessions tracked by --enable-session-radix-cache; references from the least recently active sessions are dropped beyond this." |
| `--radix-eviction-policy` | EXISTS | Choices exactly: `{lru,lfu,slru,priority,tlru,joint_lru,state_cost}`. `tlru` IS a choice ("Tail-Optimized LRU (see arXiv:2510.15152)"). No session-aware name among the choices — session awareness is the separate `--enable-session-radix-cache` flag. |
| `--radix-eviction-policy-config` | EXISTS | JSON parameters per policy; for tlru: `threshold` and `next_prompt_estimate` (in tokens). |

Other HiCache flags present (23 blocks mention hicache/hierarchical):
`--hicache-host-memory-mode`, `--hicache-mem-layout` (choices
`{layer_first,page_first,page_first_direct,page_unified}` — so arm B's
`page_first` value is valid), `--hicache-write-policy`,
`--hicache-io-backend`, `--hicache-storage-backend`,
`--hicache-storage-prefetch-policy` (choices include `session_aware`),
`--hicache-load-back-threshold`, and more.

## What this settles for the four arms (PLAN section 8)

- **Arm B** (HiCache + LRU): `--enable-hierarchical-cache` with default
  eviction. Verified at flag level.
- **Arm C** (session-aware): arm B + `--enable-session-radix-cache`.
  Verified at flag level. Note the mechanism matches the plan's "soft
  protection" reading: eviction *prefers* entries from ended sessions;
  it is not a hard pin.
- **Arm D** (tlru): `--radix-eviction-policy tlru` is a real choice in
  1.0.0. Verified at flag level.

## Resolved 2026-12-27 — how UnifiedRadixCache is selected (source check)

Checked in the pinned 1.0.0 wheel source (`sglang/srt/mem_cache/registry.py`,
Appendix A step 2). **UnifiedRadixCache is the default tree cache in
1.0.0**: `default_radix_cache_factory` falls through to
`create_unified_radix_cache(ctx)` unless LMCache, FlexKV, or a pure-SWA
model applies. HiCache is not a separate cache class either —
`create_unified_radix_cache` calls `cache.init_hicache(...)` when
`--enable-hierarchical-cache` is set. Consequences:

- No enable flag or env var is needed for the unified tree; the
  `SGLANG_ENABLE_UNIFIED_RADIX_TREE` env var in `configs/arms.yaml`
  was removed (it does not exist in 1.0.0).
- Arm definitions simplify: A = default unified tree, no HiCache;
  B = A + `--enable-hierarchical-cache` (LRU default); C = B +
  `--enable-session-radix-cache`; D = C + `--radix-eviction-policy tlru`.
- The old `RadixCache`/`HiRadixCache` classes still exist in the tree
  but are not the default selection path in 1.0.0.

## D1 and D3 — serving session results (2026-12-27/28, L4, 1.0.0)

**D1 RESOLVED: Qwen3-8B-FP8 serves successfully on the L4.** No
`--quantization` flag (checkpoint is natively FP8). Two identical
3,280-token prompts both returned HTTP 200; the second was served with
3,279 of 3,280 prompt tokens from cache (`cached_tokens_details:
{device: 3279, host: 0}`). The 3B BF16 fallback is not needed.

**D3 RESOLVED: actual capacities on this setup** (from server startup
logs, quoted in the session record):

- L1 (device) KV pool: **44,332 tokens**, K 3.04 GB + V 3.04 GB =
  6.08 GB. KV cache dtype is **bf16** (the FP8 checkpoint still uses a
  bf16 KV cache by default in 1.0.0). `max_total_num_tokens=44332`,
  `context_len=40960`.
- L2 (host) KV pool at `--hicache-ratio 2`: **88,665 tokens**,
  13.07 GB host memory (≈2.0× the device pool in tokens).
- Combined L1+L2 = **132,997 tokens**. With the locked trace shape
  (final-turn core 6,464 tokens/session), the working-set ratio is
  `S × 6,464 / 132,997 ≈ S / 20.6`: the combined capacity holds about
  20 full sessions; the device tier alone about 6.8. The S sweep
  (4–64) therefore brackets the knee on both sides.

**Environment bug found (disclosed): stock 1.0.0 HiCache crashes on
Colab.** `available_host_memory_bytes()` does not catch the
`ValueError` raised when Colab's cgroup path
(`0::/../../jupyter-children`) cannot be resolved, so the server dies
before its psutil fallback. The session applied a one-line environment
patch (also catch `ValueError`) to the installed library copy; the
patch touches only host-memory budget probing, no cache logic, and is
saved in `patches/colab-host-memory-cgroup.patch`. All HiCache numbers
in this project are produced with that patch applied and disclose it.
(Also noted: `--hicache-mem-size` does not exist in 1.0.0; the flag is
`--hicache-size`.)

**Smoke-test caveat:** the two-request test exercised only the device
tier (second request hit L1; host cached tokens stayed 0). Exercising
L2 requires eviction pressure, which is what the W2 sweep does.

## Still open after this probe (honest list)
- Accepted values of `--hicache-write-policy` and `--hicache-io-backend`,
  and the existence of `--page-size`, `--enable-cache-report`,
  `--enable-metrics`, were not individually probed in this session;
  their `verify_in_w1: true` marks stay until checked.
- ~~No server launched / D1 / D3 open~~ — resolved by the serving
  session recorded above (2026-12-27/28).
