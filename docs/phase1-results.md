# Phase 1 results: FastDecode on vLLM 0.36 (2026-12-27)

**The port is done.** On vLLM 0.36.0 the plugin passes every correctness check, and its speedups over stock vLLM are within 10% of Phase 0's, which was the rule set before the run. On the same machine, Qwen3-8B throughput on 0.36 and 0.31 differs by less than 0.5%.

The three systems are the same as in the [Phase 0 report](phase0-results.md):
- **Stock vLLM:** the baseline, with all KV in GPU memory.
- **PoC:** KV that doesn't fit on the GPU goes to host memory, and the CPU computes attention over it. The GPU and CPU take turns.
- **PoC + pipeline:** the PoC with the paper's Figure 5 pipeline, so the GPU and CPU work at the same time.

## Speed

Output tok/s, including prefill time. Each system has 4 independent sessions of 1 run each. Speedups over stock vLLM are in parentheses, and all are significant (Welch and Mann-Whitney, α = 0.05).

| Workload | vLLM | Block size | Stock vLLM | PoC | PoC + pipeline |
|---|---|---|---|---|---|
| vicuna-7b, 1 GiB GPU KV | 0.36.0 | 16 | 60.8 | 292.6 (4.82×) | 342.0 (**5.63×**) |
| Qwen3-8B, 5 GiB GPU KV | 0.36.0 | 16 | 510.8 | 823.2 (**1.61×**) | 662.6 (1.30×) |
| Qwen3-8B, 5 GiB GPU KV | 0.36.0 | 64 | 511.1 | 860.7 (**1.68×**) | 660.9 (1.29×) |
| Qwen3-8B, 5 GiB GPU KV (control) | 0.31.0 | 16 | 512.9 | 824.6 (**1.61×**) | 663.3 (1.29×) |

Speedups at block size 16 against Phase 0:

| Workload | System | Phase 0 | Phase 1 | Change |
|---|---|---|---|---|
| vicuna-7b, 1 GiB | PoC | 4.52× | 4.82× | +7% |
| vicuna-7b, 1 GiB | PoC + pipeline | 5.74× | 5.63× | −2% |
| Qwen3-8B, 5 GiB | PoC | 1.63× | 1.61× | −1% |
| Qwen3-8B, 5 GiB | PoC + pipeline | 1.30× | 1.30× | 0% |

- **The +7% is probably not an improvement.** In Phase 0's first run, two of the four PoC sessions were unusually slow (about 257 tok/s, against 290 for the other two). This run has no slow sessions, and its 292.6 tok/s is close to the two normal ones.
- **Block size 64, vLLM 0.36's default, makes the PoC 4.6% faster than block size 16** on Qwen3-8B. The throughput of stock vLLM and the pipeline hardly changes, but stock vLLM's median time per output token falls from 164 to 133 ms. The cause has not been investigated.
- **The pipeline is still slower than the plain PoC on Qwen3-8B at 5 GiB:** by 20% at block size 16 and 23% at 64. On vicuna-7b at 1 GiB it is 17% faster. Phase 0 showed the same pattern, and splitting only when it pays is planned for Phase 2.

Median time per output token, excluding queueing:

| Workload | Stock vLLM | PoC | PoC + pipeline |
|---|---|---|---|
| vicuna-7b, 1 GiB, block size 16 | 79 ms | 354 ms | 296 ms |
| Qwen3-8B, 5 GiB, block size 16 | 164 ms | 145 ms | 182 ms |
| Qwen3-8B, 5 GiB, block size 64 | 133 ms | 138 ms | 183 ms |

## Correctness

Each output is compared token by token with stock vLLM, using vLLM's own test rule: two outputs may diverge only where both tokens were among the likeliest candidates. "Stock vs itself" is stock vLLM with a different batch limit, and shows how much outputs vary without the plugin.

Outputs identical to stock vLLM, out of 128:

| Model | Block size | CUDA graphs | Stock vs itself | PoC | PoC + pipeline | Failures |
|---|---|---|---|---|---|---|
| vicuna-7b | 16 | off | 122 | 119 | 119 | 0 |
| vicuna-7b | 64 | off | 123 | 120 | 120 | 0 |
| vicuna-7b | 64 | on | 125 | 124 | – | 0 |
| Qwen3-8B | 16 | off | 44 | 41 | 40 | 0 |
| Qwen3-8B | 64 | off | 50 | 42 | 41 | 0 |

Every run passes the script's check against stock vLLM's own variation. However, the plugin's count is 1 to 9 lower in all five runs. No single run is significant, but the consistent direction suggests that the CPU path may add a little rounding difference of its own. Phase 0 did not show this consistently.

Other checks:
- **GPU self-test**, split attention against stock FlashAttention: pass at block sizes 16 and 64, with 32 and 8 KV heads.
- **vLLM's default settings** (block size 64, extensible KV cache requested): the engine starts, the plugin turns the extensible cache off, and all 128 answers to a simple factual prompt are right.
- **Unit tests:** 155 pass on macOS. On the AWS host 144 passed, before later fixes added 11 more; the suite was not rerun there afterwards.

## What changed in the port

- **Block size:** the plugin works with any KV block size, where it used to be tested at 16 only.
- **vLLM internals:** all patches are now in `fastdecode/compat/`. The plugin refuses to start on an unsupported vLLM version.
- **Unsupported setups fail at startup with a clear message**, including models with several KV cache groups, any attention backend other than `CUSTOM` while the CPU tier is on, mixture-of-experts models with the pipeline, and layers that share KV. The last three checks were added after the GPU runs and are covered by unit tests only.
- **The CPU kernel** is compiled as C++20, which torch 2.14 requires.
- **One bug was found only on the GPU:** vLLM 0.36 removed an attribute the plugin read, and a unit test had set it by hand. The code is fixed, and the tests now build the object the way vLLM does.

## Limits of this evidence

- **vicuna-7b has no 0.31 control.** vLLM 0.36 runs it through its Transformers modeling backend, while Qwen3-8B still uses vLLM's native code. All three systems are affected equally, and stock throughput matches Phase 0 (60.8 against 60.6 tok/s).
- **Only two of Phase 0's workloads were repeated.** vicuna-7b at 8 GiB, Qwen3-8B at 1 GiB, and the 2K and 8K inputs were not rerun on 0.36.
- **Phase 0's other limits still apply:** random prompts with a fixed output length, no long-context correctness check, chunked prefill and prefix caching off, and one machine type with one GPU. The 1 GiB case is deliberately small, so quote the 5 GiB rows as the realistic numbers.
- **Not tested:** the Docker image, and mixture-of-experts models without the pipeline. With the pipeline, the plugin now refuses them at startup, because vLLM is expected to stop at an assertion in the first split step.

## Setup

- **Host:** AWS g6.16xlarge: NVIDIA L4, driver 620.70.10; AMD EPYC 7R13 with 32 physical cores (AVX2, no AVX-512). 30 CPU attention threads.
- **Software:** vLLM 0.36.0 with torch 2.14.0+cu130. The control uses vLLM 0.31.0 with torch 2.13.0+cu130 and the Phase 0 code.
- **Benchmark workload:** 128 random-token prompts, 256 tokens in and 512 out, at most 128 running, 32 GiB of CPU KV. CUDA graphs are on for stock vLLM and the PoC; the pipeline can't use them.
- **Names in the data files:** `baseline` is stock vLLM, `fastdecode` the PoC, `fastdecode_sr` the PoC + pipeline.
- **Data:** `results/final/phase1/`. Script: `infra/aws/phase1_queue.sh`.

## Next steps

Phase 2: split a step only when it pays, support chunked prefill and prefix caching, check long-context output, and compare against a stronger stock vLLM setup.
