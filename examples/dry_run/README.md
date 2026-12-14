# Dry-Run Example Output (SIMULATED - not measurements)

Everything in this directory was produced by the harness's **simulated
backend** (`src/simcache.py`) on a machine with no GPU. The timings are
synthetic functions of token counts. These files exist to show the shape
of the pipeline's outputs and to let anyone verify the
trace -> harness -> analysis data flow end to end. **None of these numbers
are measurements and none may enter a formal table** (PLAN section 6.4
rule 9).

Configuration of this example sweep: bucket 80, L1 = 30,000 tokens,
L2 = 60,000 tokens (deliberately small so eviction pressure appears at
small session counts), S in {4, 16, 32, 64}, seed 11.

What to look at:

- `results.md` - the analysis report: hit-rate cuts (overall / shared /
  private), M0-M3 attribution (M2+M3 merged, with the reason stated),
  premature-eviction share, and the knee marked by the pre-registered
  rule (PLAN 7.3). In this simulated sweep the private-segment hit rate
  collapses after the working set crosses combined capacity while the
  shared segment stays near 1.0 -- the masking effect PLAN 6.2 warns
  about, visible in one table.
- `knee.csv` - the same curve in CSV form.
- `cells.json` - the cell manifest the analysis consumed.
- `results_S*.jsonl` / `events_S*.jsonl` - per-request records and
  evict/load-back events from the simulated backend.
- `trace_S4.jsonl`, `trace_S16.jsonl` - sample traces (the S=32/64 traces
  are omitted for size; regenerate them with the command below).

Regenerate everything:

```bash
python -m src.trace_gen --bucket 80 --sessions 32 --seed 11 --out trace.jsonl
python -m src.harness --trace trace.jsonl --dry-run \
    --l1-tokens 30000 --l2-tokens 60000 --out results.jsonl
python -m src.run_cell run --arm B --bucket 80 --sessions 16 --runs 3 \
    --mode dry-run --results-root results/
```
