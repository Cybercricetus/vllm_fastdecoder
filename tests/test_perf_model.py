"""Tests for scripts/perf_model.py (standard library only; runs without torch)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from perf_model import (  # noqa: E402
    Linear,
    Workload,
    fit_linear,
    kv_bytes_per_token,
    predict_tok_per_s,
    steady_state,
    step_time,
)


def test_vicuna_kv_bytes():
    assert kv_bytes_per_token(32, 32, 128, 2) == 524_288


def test_fit_linear_exact():
    f = fit_linear([0, 1, 2], [1.0, 3.0, 5.0])
    assert f.intercept == pytest.approx(1.0) and f.slope == pytest.approx(2.0)


def test_steady_state_gpu_only_is_kv_bound():
    w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=0)
    assert steady_state(w) == (4, 0)


def test_steady_state_with_cpu_tier():
    w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=65536)
    assert steady_state(w) == (128, 128 * 512 - 2048)


def test_step_time_sync_adds_pipelined_overlaps():
    gpu, cpu = Linear(0.05, 0.0), Linear(0.03, 0.0)
    assert step_time(10, 1000, gpu, cpu, pipelined=False) == pytest.approx(0.08)
    assert step_time(10, 1000, gpu, cpu, pipelined=True) == pytest.approx(0.05)


def test_no_cpu_tokens_means_no_cpu_time():
    gpu, cpu = Linear(0.05, 0.0), Linear(0.03, 0.0)
    assert step_time(10, 0, gpu, cpu, pipelined=False) == pytest.approx(0.05)


def test_predict_tok_per_s():
    w = Workload(128, 256, 512, 128, gpu_kv_tokens=2048, cpu_kv_tokens=65536)
    assert predict_tok_per_s(w, Linear(0.05, 0.0), Linear(0.03, 0.0), pipelined=True) \
        == pytest.approx(128 / 0.05)


def _jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_cli_end_to_end(tmp_path):
    # CPU: 10 us per 1k CPU tokens at 8 threads (and a slower 4-thread line).
    probe = _jsonl(tmp_path / "probe.jsonl", [
        dict(threads=t, batch=b, ctx=c, layer_s=s / 32, cpu_tokens=b * c, step_s=s, gbps=1.0)
        for t, k in ((8, 1e-5), (4, 2e-5))
        for b, c in ((16, 512), (64, 512), (64, 2048))
        for s in (k * b * c,)
    ])
    # GPU: a flat 50 ms step for both lines.
    sweep = _jsonl(tmp_path / "sweep.jsonl", [
        dict(arm=arm, run=0, tok_per_s=B / 0.05, config=dict(num_prompts=B))
        for arm in ("fd_c0", "baseline_eager") for B in (8, 16, 32)
    ])
    cfg = dict(num_prompts=128, input_len=256, output_len=512, max_num_seqs=128,
               gpu_kv_gib=1.0, cpu_kv_gib=32.0, cpu_threads=8)
    bench = _jsonl(tmp_path / "bench.jsonl", [
        dict(arm=arm, session=s, run=0, tok_per_s=tps, config=cfg)
        for arm, tps in (("baseline", 80.0), ("fastdecode", 900.0), ("fastdecode_sr", 1500.0))
        for s in (0, 1)
    ])
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "perf_model.py"), "--probe", str(probe),
         "--gpu-sweep", str(sweep), "--bench", str(bench)],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = [line.split() for line in out.splitlines()
            if line.split() and line.split()[0] in ("baseline", "fastdecode", "fastdecode_sr")]
    assert [r[0] for r in rows] == ["baseline", "fastdecode", "fastdecode_sr"]
    for r in rows:
        predicted, measured, err = float(r[1]), float(r[2]), float(r[3].rstrip("%"))
        assert predicted > 0 and measured > 0
        assert err == pytest.approx((predicted - measured) / measured * 100, abs=0.1)
