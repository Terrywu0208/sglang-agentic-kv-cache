# Increment B Integration: Attaching the Idle-Triggered Demote to SGLang

Status: **design document, Week-3 work.** The policy logic exists and is
behavior-tested in isolation (`src/demote_policy.py`, against the simulated
cache in `src/simcache.py`). Nothing in this document has been verified
against the pinned SGLang source yet; every SGLang symbol named below is a
**TODO-verify** item under the PLAN Appendix A order (--help output of the
pinned version -> pinned source code -> official documentation). Do not
treat any name here as confirmed until the Week-1/Week-3 probe records it.

## What the policy needs from the engine (PLAN section 9.1)

1. A per-session idle counter, incremented by other sessions' admitted
   requests and reset by the session's own request. The counter lives
   wherever the engine already tracks session references (arm C's
   session-aware path), because that is the only place that sees both
   request admission and session identity.
2. A hook that fires when a counter crosses the threshold N: for each of
   the idle session's L1-resident private segments, in order --
   (a) ensure an L2 copy exists on the HiCache write path and confirm
   completion; (b) only then release the L1 copy (re-mark the tree node
   host-only); (c) on any failure, keep L1 untouched.
3. A cap counter: tokens currently held under demote management, checked
   before each segment demote.
4. Events for the attribution pipeline: demote emitted (segment, session,
   tokens), demote failed, and the existing evict/load-back events
   (PLAN section 3.3 hooks 2-3).

## Candidate cut points (to be re-verified on the pinned version)

PLAN section 8 names the surfaces; upstream `main` is mid-refactor
(issue #20415) and is **not** a reference.

- Unified path (primary, arms C/D/CB): the tree implementation under
  `mem_cache/unified_cache/` -- specifically the FULL component's
  eviction-candidate ordering and the session-reference bookkeeping
  introduced by PR #29173. The demote hook belongs next to the
  session-reference ordering, NOT inside the generic LRU ordering:
  demote is a session-lifecycle action, not an eviction-order tweak.
- HiCache write path: the controller that performs L1 -> L2 movement
  (write-through / write-back) -- the demote's step (a) must enqueue on
  this path and observe its completion signal, whatever it is called in
  the pinned source.
- Legacy path (fallback only, PLAN section 10 risk R1): if the Unified
  path cannot open HiCache on the pinned version + model, the increment
  is rebuilt on `mem_cache/hiradix_cache.py` +
  `mem_cache/evict_policy.py`, and the project's claims shrink as the
  plan prescribes. The fallback is declared in every output if used.

## Symbols to verify in the pinned source before writing any patch

Each item: record the file, the exact name, and the signature in the
Week-1 flag/symbol probe output. **None of these are verified yet.**

- [ ] Launch surface: the exact flag or environment variable that enables
      the Unified radix tree on the pinned version (arms.yaml marks the
      plan-era names `verify_in_w1`).
- [ ] The exact flag enabling session-aware radix cache, and how
      `session_id` is read from a request.
- [ ] The `/close_session` route handler and the session registry object
      it mutates (where per-session references are counted).
- [ ] The class and method that order eviction candidates for the FULL
      component (the increment's only permitted edit surface, plus the
      section 3.3 hooks).
- [ ] The field that marks a tree node as locked by a running request
      (plan-era name: `lock_ref`) -- demote must never touch a locked
      node's segment.
- [ ] The HiCache controller's write API and its completion/failure
      signal (method name unknown until probed).
- [ ] The metric names for per-tier hit counters and evicted tokens
      (needed by the M0-M3 attribution; names taken from code, per
      Appendix A, never from documentation alone).
- [ ] Whether a node can be re-marked host-only without deleting its
      tree entry (the demote's step (b) primitive); if the pinned tree
      cannot express host-only re-marking, the integration design must
      be revised before coding, and the revision recorded in the worklog.

## Behavioral gate before any increment cell runs (PLAN section 9.3)

A minimal trace -- one session, two turns, enough interleaved filler
requests to cross N -- must show, in the server logs:

1. the demote event emitted from the module that was actually modified;
2. the L1 space released after the event;
3. an L2 hit (not a recompute) on the session's return turn.

If any observation is missing, the change is in the wrong layer; all
increment results are void until the gate passes. Code review alone
never satisfies this gate.

## Mapping from the decoupled policy to the patch

| `src/demote_policy.py` | Engine patch (Week 3) |
|---|---|
| `DemotePolicy.observe_request` | Called from the admission/session bookkeeping point where a request's session is known |
| `idle_counters` | Stored alongside the engine's session references |
| `CacheInterface.write_through` | HiCache controller write call + completion check (symbol TBD per probe) |
| `CacheInterface.release_l1` | Host-only re-marking of the tree node (primitive TBD per probe) |
| `DemoteConfig.cap_fraction` | Launch-time constant for the arm-CB server (flag or env, TBD per probe) |
| `DemoteEvent` records | Emitted through the section 3.3 event-log channel |
