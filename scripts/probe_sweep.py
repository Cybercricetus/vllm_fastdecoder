"""Sweep the CPU attention kernel over thread counts, batch sizes and contexts.

Same measurement as probe_cpu_attn.py, one JSON line per point, for
perf_model.py's T_cpu fit and for picking FASTDECODE_CPU_THREADS. Needs the
PoC's environment (torch + fastdecode); run on the target host.

    python scripts/probe_sweep.py --threads 8,16,24,30 --batch 16,64 \
        --ctx 512,2048 --layers 32 --out results/probe.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import torch

from fastdecode import cpu_ops


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def measure(ext, threads, n, L, H, KVH, D, BS, dtype, iters) -> float:
    """Median seconds for one layer of decode attention."""
    ext.set_num_threads(threads)
    nb = (L + BS - 1) // BS
    C = n * nb
    kc = torch.randn(C, KVH, BS, D).to(dtype)
    vc = torch.randn(C, KVH, BS, D).to(dtype)
    bt = torch.randperm(C).to(torch.int32).view(n, nb).contiguous()
    lens = torch.full((n,), L, dtype=torch.int32)
    q = torch.randn(n, H, D).to(dtype)
    out = torch.empty_like(q)
    lse = torch.empty(H, n, dtype=torch.float32)
    for _ in range(3):
        ext.decode_attn(q, kc, vc, bt, lens, D ** -0.5, out, lse)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        ext.decode_attn(q, kc, vc, bt, lens, D ** -0.5, out, lse)
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="8,16,24,30")
    ap.add_argument("--batch", default="16,64")
    ap.add_argument("--ctx", default="512,2048")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=32)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ext = cpu_ops.load_ext()
    print(f"avx2={ext.has_avx2()}", flush=True)
    dtype = getattr(torch, args.dtype)
    elem = torch.empty((), dtype=dtype).element_size()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for threads in _ints(args.threads):
            for n in _ints(args.batch):
                for L in _ints(args.ctx):
                    t = measure(ext, threads, n, L, args.heads, args.kv_heads,
                                args.head_dim, args.block_size, dtype, args.iters)
                    gbps = 2 * n * L * args.kv_heads * args.head_dim * elem / t / 1e9
                    rec = dict(threads=threads, batch=n, ctx=L, layer_s=t,
                               cpu_tokens=n * L, step_s=args.layers * t, gbps=gbps)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(json.dumps(rec), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
