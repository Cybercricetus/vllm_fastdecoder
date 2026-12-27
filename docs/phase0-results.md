# Phase 0 results: FastDecode on AWS (2026-12-27)

**Decision: GO.** The proof of concept (PoC) reproduces on AWS at 4.5× stock vLLM, which meets the rule set before the run. With a realistic amount of GPU memory the gain is smaller: 1.3–1.6×, on both a model without GQA and a current GQA model.

Terms (these are benchmark arm names, not the paper's):
- *fastdecode* is the PoC's first version. It computes attention on the CPU as the paper does, but without the paper's pipeline: the GPU and CPU take turns in every layer.
- *sr* is PR #1 (`feat/sr-split`). It adds the Figure 5 pipeline, so the GPU and CPU work at the same time. This is the closer match to the paper's FastDecode. The paper's staggered admission of requests (§4.2) is not implemented in either.

*Eager* arms run without CUDA graphs; sr requires this.

## Results

Throughput in output tok/s, including prefill time. Each arm has 4 independent sessions of 1 run each. Every difference from baseline below is significant (Welch and Mann-Whitney, α = 0.05).

| Workload | GPU KV | baseline | fastdecode | sr |
|---|---|---|---|---|
| vicuna-7b, PoC settings (`master`) | 1 GiB | 60.6 | 273.8 (**4.52×** [4.25, 4.79]) | – |
| vicuna-7b | 1 GiB | 60.6 | 290.3 eager (4.79× [4.77, 4.81]) | 347.5 (**5.74×** [5.67, 5.77]) |
| vicuna-7b | 8 GiB | 279.7 | 371.1 (1.33× [1.32, 1.33]) | 433.8 (**1.55×** [1.55, 1.56]) |
| Qwen3-8B | 1 GiB | 180.0 | 628.4 eager (3.49× [3.48, 3.50]) | 697.7 (**3.88×** [3.87, 3.89]) |
| Qwen3-8B | 5 GiB | 505.2 | 821.4 (**1.63×** [1.62, 1.64]) | 658.6 (1.30× [1.29, 1.31]) |
| Qwen3-8B, 2K input | 5 GiB | 134.9 | 199.3 (1.48× [1.48, 1.48]) | 215.7 (**1.60×** [1.55, 1.63]) |
| Qwen3-8B, 8K input | 5 GiB | 38.9 | 50.7 (1.30× [1.30, 1.31]) | 55.3 (**1.42×** [1.41, 1.43]) |

Brackets are bootstrap 95% intervals. With 4 sessions per arm they are probably too narrow.

Workload: 128 random-token prompts, 256 tokens in and 512 out, at most 128 running. The 2K rows use 128 prompts and the 8K rows use 32, both with 512 out. CPU KV is 32 GiB, or 64 GiB for the 2K and 8K rows.

**Latency.** In most cases each request's tokens arrive more slowly, because far more requests run at once. Median time per output token:

| Workload | baseline | fastdecode | sr |
|---|---|---|---|
| vicuna-7b, 1 GiB | 80 ms | 356 ms (eager) | 291 ms |
| vicuna-7b, 8 GiB | 120 ms | 311 ms | 260 ms |
| Qwen3-8B, 5 GiB | 166 ms | 145 ms | 184 ms |
| Qwen3-8B, 8K input | 93 ms | 537 ms | 483 ms |

This excludes queueing, which is much longer for baseline.

**Overhead when nothing spills.** `fd_c0` against `baseline_pw`: 0.999× [0.998, 1.001]. The plugin costs nothing measurable while the CPU tier is empty.

## PR #1 (sr)

| Check | Result |
|---|---|
| Runs without hanging, and steps are really micro-batched | Pass |
| Output parity, vicuna-7b (128 prompts) | Pass: 125 exact, 3 close, 0 fail. Stock vLLM against itself: 126 exact, 2 close |
| Output parity, Qwen3-8B (128 prompts) | Pass: 40 exact, 88 close, 0 fail. Stock vLLM against itself: 38 exact, 90 close |
| Speed against `fastdecode_eager` | vicuna 1.20×, vicuna with 0.25 GiB GPU KV 1.20×, Qwen3-8B 1.11× (both 1 GiB) |

No fixes to PR #1 were needed.

**One regression.** On Qwen3-8B with 5 GiB of GPU KV, sr is 20% slower than fastdecode (0.80×), although the pipeline was active in nearly every step. The likely cause is the cost of splitting. Each half-batch is a full pass over the model's weights, so two halves cost more GPU time than one whole batch. In the vicuna sweep, two batches of 64 take 161 ms and one batch of 128 takes 109 ms. Overlap pays only when it hides more CPU time than that. Here a little over half of the KV sits on the GPU on average, so there is little CPU time to hide. The loss of CUDA graphs may add to it. This hasn't been tested directly on Qwen3-8B.

**Consequence for the design:** sr should not always be on. The plugin should split a step only when the estimated CPU time exceeds the extra GPU cost.

## Longer contexts

Longer contexts don't increase the advantage: the gain from sr is 1.60× at 2K and 1.42× at 8K. GPU memory fills sooner, but the CPU also has to read more KV for every token, so memory bandwidth (about 108 GB/s measured) becomes the limit.

## Performance model (vicuna-7b only)

| Arms | Error |
|---|---|
| fastdecode, fastdecode_eager, sr (7 cases) | −15% to +3% (target ±25%) |
| baseline, 1 GiB | +20% |
| baseline, 8 GiB | **+72%** |

The model is good enough for the FastDecode arms and not usable for baseline, so it can't yet predict speedups. Two terms are missing, both for Phase 2:
- **GPU attention time and prefill.** The GPU fit comes from very short contexts and ignores both; this is the probable reason baseline is overestimated.
- **The cost of splitting a batch in two**, described above.

It also needs a CPU probe with Qwen3-8B's KV shape before it can cover GQA models.

## Limits of this evidence

- **The 3.5–5.7× results come from a deliberately small GPU KV cache** (1 GiB). Quote the 8 and 5 GiB rows as the realistic numbers.
- **8 and 5 GiB were the first sizes tried and they worked**, so they are not proven maximums. Qwen3-8B at 5 GiB logged recoverable out-of-memory warnings, so it is close to the limit. Vicuna-7b at 8 GiB logged none and may have some room left, which would help baseline slightly.
- **Baseline is not the strongest possible vLLM.** Chunked prefill and prefix caching are off in every arm because the PoC requires it. FP8 weights and speculative decoding were not tried.
- **Long-context output was not checked for correctness.** The parity check uses short prompts only. Do this before quoting the 2K and 8K numbers.
- **Prompts are random tokens with a fixed output length.** No real workload has been run.
- **vicuna-7b is the favorable case** (512 KiB of KV per token; Qwen3-8B has 144 KiB). The two models also differ in layer count and QK normalization, so the gap between them isn't only GQA.
- **Newer models are out of reach.** Qwen3.5, Qwen3.8, Qwen4, Gemma 4, GLM-5.4 and DeepSeek-V4.1 use linear, sliding-window or compressed attention, which the plugin rejects. They also store much less KV per token, which leaves less to gain.
- **Unexplained variation:** in the PoC run, two fastdecode sessions gave about 257 tok/s and two about 290. Later runs didn't repeat this.
- **One machine type, one GPU.**

## Setup

- **Host:** AWS g6.16xlarge: NVIDIA L4, driver 620.70.10; AMD EPYC 7R13 with 32 physical cores (AVX2, no AVX-512); 242 GiB RAM. 30 CPU attention threads.
- **Software:** vLLM 0.31.0, torch 2.13.0+cu130. PoC `master` at `a360916`; every other row uses PR #1 at `d6fd91d`, where fastdecode is that branch with the pipeline off.
- **Cost:** about 14.8 instance-hours, roughly $50. About 1.8 of those hours were idle, because the AWS login expired before the automatic stop.
- **Data:** `results/final/phase0/`. Scripts: `infra/aws/phase0_queue.sh`, `infra/aws/phase0_longctx.sh`.

## Next steps

1. Decide on merging PR #1. It passed every check; the regression above can be handled in the port.
2. Start Phase 1, the port to vLLM 0.34.
3. In Phase 2, add the rule for when to split, long-context parity checks, and a comparison against a stronger baseline.
