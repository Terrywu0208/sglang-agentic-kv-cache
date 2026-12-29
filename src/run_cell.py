"""Experiment-cell runner: the PLAN section 7.1 per-cell protocol as code.

One cell = arm x bucket x session count. The protocol, with no skipped
steps:
  Stage 0 (per session): GPU check -- formal mode refuses to run unless
    `nvidia-smi` reports an NVIDIA L4; the environment fingerprint (GPU,
    driver, pip freeze, repo commit, trace hash) is written into the
    cell's directory.
  Stage 2 (per cell): restart the server with the arm's flags from
    configs/arms.yaml -> replay a warmup trace and discard it -> replay
    the cell trace -> persist results immediately -> repeat to >= 3 runs.
  Aggregation: per-cell medians across runs, with the PLAN section 6.4
    variation rule ((max-min)/median > 5% is flagged, never hidden).

Modes:
- formal: manages a real SGLang server via subprocess. Launch flags come
  from configs/arms.yaml; flags marked verify_in_w1 have NOT been verified
  against the pinned version's --help yet (Appendix A) -- the runner
  prints them as TODO-verify warnings instead of pretending certainty.
- dry-run: no server, no GPU requirement (a non-L4 or missing GPU only
  warns); the harness's simulated backend is used and all outputs are
  marked simulated. Dry-run validates the pipeline only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import requests
import yaml

from . import harness, trace_gen

REPO_ROOT = Path(__file__).resolve().parent.parent
ARMS_YAML = REPO_ROOT / "configs" / "arms.yaml"


# ---------------------------------------------------------------------------
# Environment checks and fingerprint (Stage 0)
# ---------------------------------------------------------------------------
def gpu_name() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15)
        return out.stdout.strip() or None
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def check_gpu(formal: bool) -> str:
    name = gpu_name()
    if formal:
        if name is None:
            raise SystemExit("REFUSING formal run: nvidia-smi not available or no GPU. "
                             "Formal numbers are L4-only (PLAN 6.4 rule 7).")
        if "L4" not in name:
            raise SystemExit(f"REFUSING formal run: GPU is '{name}', not an NVIDIA L4. "
                             "Reconnect and re-verify (PLAN 6.4 rule 7).")
    else:
        if name is None or "L4" not in name:
            print(f"WARNING (dry-run): GPU is '{name}'; proceeding with the "
                  "simulated backend only. No formal numbers are produced.")
    return name or "unknown"


def fingerprint(trace_path: Path, arm: str) -> dict:
    pip = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                         capture_output=True, text=True)
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except subprocess.SubprocessError:
        commit = ""
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=15)
        driver = drv.stdout.strip() or None
    except (FileNotFoundError, subprocess.SubprocessError):
        driver = None
    return {
        "arm": arm,
        "gpu": gpu_name(),
        "driver": driver,
        "python": sys.version.split()[0],
        "repo_commit": commit or None,
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "pip_freeze": pip.stdout.splitlines(),
    }


# ---------------------------------------------------------------------------
# Arm configuration
# ---------------------------------------------------------------------------
def load_arm(arm: str) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve an arm to (launch flags, env, TODO-verify warnings)."""
    cfg = yaml.safe_load(ARMS_YAML.read_text())
    common = cfg["common"]
    arms = cfg["arms"]
    if arm not in arms:
        raise SystemExit(f"unknown arm {arm}; arms.yaml defines {sorted(arms)}")
    warnings: list[str] = []

    def resolve(name: str, seen: tuple = ()) -> tuple[list[dict], dict]:
        if name in seen:
            raise SystemExit(f"arms.yaml reference cycle at {name}")
        spec = arms[name]
        flags: list[dict] = []
        env: dict = {}
        if "flags_ref" in spec:
            base_flags, base_env = resolve(spec["flags_ref"], seen + (name,))
            flags += base_flags
            env.update(base_env)
        flags += spec.get("flags", []) + spec.get("extra_flags", [])
        for k, v in (spec.get("env") or {}).items():
            env[k] = v
        return flags, env

    flag_specs, env_specs = resolve(arm)
    argv: list[str] = []
    for spec in flag_specs:
        name = spec["name"]
        if spec.get("verify_in_w1"):
            warnings.append(f"TODO-verify in W1 (Appendix A): flag {name}")
        if "value_from" in spec:
            value = common[spec["value_from"].split(".", 1)[1]]
            argv += [name, str(value)]
        elif "value" in spec:
            argv += [name, str(spec["value"])]
        else:
            argv.append(name)
    env: dict[str, str] = {}
    for k, v in env_specs.items():
        if isinstance(v, dict):
            if v.get("verify_in_w1"):
                warnings.append(f"TODO-verify in W1 (Appendix A): env {k}")
            env[k] = str(v["value"])
        else:
            env[k] = str(v)
    argv += ["--host", str(common["host"]), "--port", str(common["port"])]
    return argv, env, warnings


# ---------------------------------------------------------------------------
# Server lifecycle (formal mode)
# ---------------------------------------------------------------------------
class ServerManager:
    def __init__(self, arm: str, log_path: Path):
        self.argv, self.env, self.warnings = load_arm(arm)
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    def start(self, timeout_s: float = 900.0) -> None:
        cmd = [sys.executable, "-m", "sglang.launch_server"] + self.argv
        env = {**os.environ, **self.env}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("w")
        print("Launching:", " ".join(cmd))
        for w in self.warnings:
            print(" ", w)
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        base = "http://127.0.0.1:30000"
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(
                    f"server exited early (code {self.proc.returncode}); see {self.log_path}. "
                    "If a flag was rejected, resolve it via the Appendix A verification "
                    "order -- do not guess a replacement flag.")
            try:
                if requests.get(base + "/v1/models", timeout=5).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(5)
        self.stop()
        raise SystemExit(f"server did not become healthy within {timeout_s}s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# ---------------------------------------------------------------------------
# Cell execution
# ---------------------------------------------------------------------------
def cell_dir(results_root: Path, arm: str, bucket: int, sessions: int) -> Path:
    return results_root / arm / str(bucket) / f"S{sessions}"


def run_once(arm: str, bucket: int, sessions: int, run_idx: int, mode: str,
             results_root: Path, trace_path: Path, l1_tokens: int,
             l2_tokens: int) -> Path:
    out_dir = cell_dir(results_root, arm, bucket, sessions) / f"run{run_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(trace_path, arm)
    fp["mode"] = mode
    (out_dir / "fingerprint.json").write_text(json.dumps(fp, indent=2))

    trace = harness.load_trace(trace_path)
    # Warmup (PLAN 6.4 rule 3): a small 0% trace, replayed and discarded.
    warm = trace_gen.build_trace(bucket=0, sessions=2, gap_tier="tight",
                                 seed=999)
    warm_path = out_dir / "warmup_trace.jsonl"
    trace_gen.write_trace(warm, warm_path)

    if mode == "dry-run":
        harness.run_simulated(harness.load_trace(warm_path), l1_tokens, l2_tokens)
        records, events = harness.run_simulated(trace, l1_tokens, l2_tokens)
        summary = harness.summarize(records, simulated=True)
    else:
        server = ServerManager(arm, out_dir / "server.log")
        try:
            server.start()
            base = "http://127.0.0.1:30000"
            harness.run_http(harness.load_trace(warm_path), base)  # discarded
            records = harness.run_http(trace, base)
            if mode == "formal":
                harness.assert_server_cached(records)
            events = []
            summary = harness.summarize(records, simulated=False)
        finally:
            server.stop()
    (out_dir / "warmup_discarded.txt").write_text(
        "Warmup replay completed and was discarded per PLAN 6.4 rule 3.\n")
    harness.write_results(records, events, out_dir / "results.jsonl", summary)
    (out_dir / "cell_meta.json").write_text(json.dumps({
        "arm": arm, "bucket": bucket, "sessions": sessions,
        "run": run_idx, "mode": mode}, indent=2))
    print(f"run {run_idx} done -> {out_dir}  hit_rate={summary['token_hit_rate']}")
    return out_dir


def aggregate(arm: str, bucket: int, sessions: int, results_root: Path) -> dict:
    base = cell_dir(results_root, arm, bucket, sessions)
    summaries = []
    for run_dir in sorted(base.glob("run*")):
        sfile = run_dir / "results.summary.json"
        if sfile.exists():
            summaries.append(json.loads(sfile.read_text()))
    if not summaries:
        raise SystemExit(f"no runs found under {base}")
    def med(key_path):
        vals = []
        for s in summaries:
            v = s
            for k in key_path:
                v = v[k]
            if v is not None:
                vals.append(v)
        return statistics.median(vals) if vals else None
    def variation(key_path):
        vals = []
        for s in summaries:
            v = s
            for k in key_path:
                v = v[k]
            if v is not None:
                vals.append(v)
        if len(vals) < 2:
            return None
        m = statistics.median(vals)
        return (max(vals) - min(vals)) / m if m else None
    out = {
        "arm": arm, "bucket": bucket, "sessions": sessions,
        "runs": len(summaries),
        "token_hit_rate_median": med(["token_hit_rate"]),
        "ttft_p95_s_median": med(["ttft_s", "p95"]),
        "variation": {
            "token_hit_rate": variation(["token_hit_rate"]),
            "ttft_p95_s": variation(["ttft_s", "p95"]),
        },
    }
    out["variation_flag_gt5pct"] = any(
        v is not None and v > 0.05 for v in out["variation"].values())
    (base / "cell_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-cell experiment runner (PLAN section 7.1).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, choices=["A", "B", "C", "D", "CB"])
    r.add_argument("--bucket", type=int, default=80, choices=[0, 50, 80])
    r.add_argument("--sessions", type=int, default=16)
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--mode", default="formal", choices=["formal", "dry-run"])
    r.add_argument("--trace", help="trace JSONL; generated from the locked shape if omitted")
    r.add_argument("--results-root", default="results")
    r.add_argument("--l1-tokens", type=int, default=44332)
    r.add_argument("--l2-tokens", type=int, default=88665)
    r.add_argument("--tokenizer", default="Qwen/Qwen3-8B",
                   help="HF tokenizer for real-token trace sizing in formal "
                        "mode (default Qwen/Qwen3-8B); 'none' = word-count "
                        "accounting (not allowed for formal runs)")
    a = sub.add_parser("aggregate")
    a.add_argument("--arm", required=True)
    a.add_argument("--bucket", type=int, default=80)
    a.add_argument("--sessions", type=int, default=16)
    a.add_argument("--results-root", default="results")
    args = ap.parse_args(argv)

    if args.cmd == "aggregate":
        aggregate(args.arm, args.bucket, args.sessions, Path(args.results_root))
        return 0

    check_gpu(formal=(args.mode == "formal"))
    results_root = Path(args.results_root)
    if args.trace:
        trace_path = Path(args.trace)
    else:
        token_counter = None
        if args.tokenizer != "none":
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer)
            token_counter = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731
        elif args.mode == "formal":
            raise SystemExit("formal runs require real-token trace sizing "
                             "(--tokenizer); word-count traces are not "
                             "formal evidence")
        trace = trace_gen.build_trace(bucket=args.bucket, sessions=args.sessions,
                                      token_counter=token_counter)
        trace_path = results_root / "_traces" / f"trace_b{args.bucket}_S{args.sessions}.jsonl"
        trace_gen.write_trace(trace, trace_path)
    for k in range(1, args.runs + 1):
        run_once(args.arm, args.bucket, args.sessions, k, args.mode,
                 results_root, trace_path, args.l1_tokens, args.l2_tokens)
    aggregate(args.arm, args.bucket, args.sessions, results_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
