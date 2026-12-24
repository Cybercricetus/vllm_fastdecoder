"""First-order performance model for the tiered FastDecode arms.

A decode step costs T_gpu(B) on the GPU (every layer with weights, for all B
running requests) plus T_cpu(n) on the CPU (attention over the n tokens held in
the CPU tier). Synchronously the two add; with the Figure 5 pipeline they
overlap, so the step costs the larger of the two. Both are fitted as straight
lines from measurements:

  T_cpu: scripts/probe_sweep.py on the target host (x = CPU-tier tokens).
  T_gpu: bench.py runs with all KV on the GPU at several batch sizes
         (x = B, y = B / tok_per_s); fd_c0 for piecewise CUDA graphs,
         baseline_eager for the eager S/R arms.

Steady state assumes every running request sits at the average context
input_len + output_len / 2, KV fills the GPU tier first, and prefill time is
ignored.

    python scripts/perf_model.py --probe probe.jsonl --gpu-sweep sweep.jsonl \
        --bench bench_a.jsonl --bench bench_b.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# lmsys/vicuna-7b-v1.5 in fp16: 32 layers x K,V x 32 KV heads x 128 x 2 bytes.
KV_BYTES_PER_TOKEN = 524_288


@dataclass(frozen=True)
class Linear:
    """t = intercept + slope * x, in seconds."""

    intercept: float
    slope: float

    def __call__(self, x: float) -> float:
        return self.intercept + self.slope * x


@dataclass(frozen=True)
class Workload:
    num_prompts: int
    input_len: int
    output_len: int
    max_num_seqs: int
    gpu_kv_tokens: int
    cpu_kv_tokens: int


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype_bytes: int) -> int:
    return layers * 2 * kv_heads * head_dim * dtype_bytes


def fit_linear(xs: list[float], ys: list[float]) -> Linear:
    slope, intercept = statistics.linear_regression(xs, ys)
    return Linear(intercept, slope)


def steady_state(w: Workload) -> tuple[int, int]:
    """(running requests B, tokens held in the CPU tier)."""
    l_avg = w.input_len + w.output_len / 2
    fit = math.floor((w.gpu_kv_tokens + w.cpu_kv_tokens) / l_avg)
    b = min(w.max_num_seqs, w.num_prompts, fit)
    cpu_tokens = max(0, round(b * l_avg) - w.gpu_kv_tokens)
    return b, cpu_tokens


def step_time(B: int, cpu_tokens: int, gpu: Linear, cpu: Linear, pipelined: bool) -> float:
    t_gpu = gpu(B)
    t_cpu = cpu(cpu_tokens) if cpu_tokens > 0 else 0.0
    return max(t_gpu, t_cpu) if pipelined else t_gpu + t_cpu


def predict_tok_per_s(w: Workload, gpu: Linear, cpu: Linear, pipelined: bool) -> float:
    b, cpu_tokens = steady_state(w)
    return b / step_time(b, cpu_tokens, gpu, cpu, pipelined)


# ---------------------------------------------------------------- CLI

def _read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _has_cpu_tier(arm: str) -> bool:
    return arm.startswith("fastdecode")


def _gpu_line_for(arm: str) -> str:
    return "baseline_eager" if arm.endswith(("_eager", "_sr")) else "fd_c0"


def _cpu_fit(probe: list[dict], threads: int) -> tuple[Linear, str]:
    """Fit T_cpu from the probe points at `threads`, or the nearest count."""
    available = sorted({p["threads"] for p in probe})
    if not available:
        raise SystemExit("probe file has no points")
    use = threads if threads in available else min(available, key=lambda t: abs(t - threads))
    pts = [p for p in probe if p["threads"] == use]
    note = "" if use == threads else f"(cpu fit uses {use} threads, not {threads})"
    return fit_linear([p["cpu_tokens"] for p in pts], [p["step_s"] for p in pts]), note


def _gpu_fits(sweep: list[dict]) -> dict[str, Linear]:
    by_arm: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in sweep:
        b = r["config"]["num_prompts"]
        by_arm[r["arm"]].append((b, b / r["tok_per_s"]))
    return {arm: fit_linear([x for x, _ in pts], [y for _, y in pts])
            for arm, pts in by_arm.items()}


def _tokens(gib: float) -> int:
    return int(gib * (1 << 30) // KV_BYTES_PER_TOKEN)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe", required=True, help="JSONL from scripts/probe_sweep.py")
    ap.add_argument("--gpu-sweep", required=True, help="bench JSONL with fd_c0 / baseline_eager at several B")
    ap.add_argument("--bench", action="append", required=True, help="bench JSONL to predict (repeatable)")
    args = ap.parse_args()

    probe = _read_jsonl(args.probe)
    gpu = _gpu_fits(_read_jsonl(args.gpu_sweep))
    print("prefill time is ignored; error = (predicted - measured) / measured")
    print(f"{'arm':<18} {'predicted':>10} {'measured':>10} {'error':>8}  notes")
    for path in args.bench:
        print(f"# {path}")
        runs: dict[str, list[dict]] = defaultdict(list)
        for r in _read_jsonl(path):
            runs[r["arm"]].append(r)
        for arm, rs in runs.items():
            cfg = rs[0]["config"]
            line = _gpu_line_for(arm)
            if line not in gpu:
                print(f"{arm:<18} {'-':>10} {'-':>10} {'-':>8}  no {line} records in the GPU sweep")
                continue
            w = Workload(
                num_prompts=cfg["num_prompts"], input_len=cfg["input_len"],
                output_len=cfg["output_len"], max_num_seqs=cfg["max_num_seqs"],
                gpu_kv_tokens=_tokens(cfg["gpu_kv_gib"]),
                cpu_kv_tokens=_tokens(cfg["cpu_kv_gib"]) if _has_cpu_tier(arm) else 0,
            )
            cpu, note = _cpu_fit(probe, cfg.get("cpu_threads") or 0)
            pred = predict_tok_per_s(w, gpu[line], cpu, pipelined=arm.endswith("_sr"))
            meas = statistics.fmean(r["tok_per_s"] for r in rs)
            err = (pred - meas) / meas * 100
            print(f"{arm:<18} {pred:>10.1f} {meas:>10.1f} {err:>7.1f}%  {note}".rstrip())


if __name__ == "__main__":
    main()
