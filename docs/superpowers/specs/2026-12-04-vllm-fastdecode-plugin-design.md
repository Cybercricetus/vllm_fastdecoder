# vllm-fastdecode: design

*Status: draft v6, 2026-12-27. Phase 0 is done and the decision is GO ([results](../../phase0-results.md)). Phase 1, the port to vLLM 0.36, meets its exit criteria ([results](../../phase1-results.md)). Builds on the existing proof of concept (PoC). Test hardware is AWS (§4). The open questions in §13 are postponed.*

**Related documents**
- [Feasibility study](../../fastdecode-vllm-feasibility.md): paper summary, vLLM's extension points with code references, rough performance estimates, risks. It was written before the PoC was read. Its architecture (§5) and plan (§7) assume all KV lives on the CPU; where it differs from this document, this document wins.
- The PoC: <https://github.com/Cybercricetus/vllm_fastdecoder>.
  - `master` (`a360916`): an unpipelined prototype on vLLM 0.31.0.
  - PR #1 (`feat/sr-split`, `d6fd91d`): adds the Figure 5 pipeline. Validated on a GPU in Phase 0.

**Terminology**
- **GPU tier / CPU tier:** KV blocks kept in GPU memory and in host memory. The scheduler sees both as one pool of block IDs. IDs at or above G (the number of GPU blocks) live in host memory.
- **P, S and F requests** (the PoC planner's classes):
  - **P:** all of the request's KV is on the GPU.
  - **S:** a decode step with some of its KV in the CPU tier.
  - **F:** a fresh prompt whose new KV goes to the CPU tier.
- **Micro-batch:** vLLM's micro-batches are the two halves of one step's batch, alternated so that CPU attention for one half overlaps GPU work for the other. The paper calls these *mini-batches A and B* (§4.1, Fig. 5). The paper's own *micro-batches* (§4.2, Alg. 1) are something else: groups of sequences started at staggered times. This document calls those *admission groups* (§7.4).

## 1. Intent

**What.** A vLLM plugin that gives vLLM a CPU tier for the KV cache and computes attention over that tier on the host's CPU cores, as in FastDecode (He & Zhai, arXiv:2403.11421). The GPU runs every layer that has weights. KV fills GPU memory first and spills into the CPU tier, so:
- while the batch fits in GPU memory, it behaves like stock vLLM;
- with a very small GPU tier, nearly all KV sits on the CPU, which is the paper's placement.

**Why.**
- FastDecode was raised inside vLLM in 2024 ([#3606](https://github.com/vllm-project/vllm/issues/3606), opened by a vLLM maintainer). Nobody designed, benchmarked or proposed it, and the stale bot closed it.
- The closest later feature, attention-FFN disaggregation (AFD), stalled as a PR to vLLM core. It now lives as an official plugin under vLLM's GitHub org, [`vllm-project/afd-plugin`](https://github.com/vllm-project/afd-plugin).
- This project follows the same route: a plugin that works on stock vLLM, built to the standard of an official `vllm-project` plugin, plus a few small generic hooks merged into vLLM core.
- A PoC by the project owner and a collaborator already shows a significant speedup on vLLM 0.31.0. Phase 0 reproduced it on AWS (§2).

**Success means:**
1. It installs on stock vLLM 0.36.x and serves supported models correctly.
2. Using the PoC's statistical method, it beats the strongest stock vLLM configuration on realistic hardware and workloads, including models with grouped-query attention (GQA). A calibrated performance model predicts where it wins and where it loses.
3. vLLM maintainers respond positively to an RFC, ideally adopting the repo into `vllm-project`, and at least one generic hook lands in vLLM core.
4. It is eventually validated on cloud GPUs paired with CPU clusters. This is the project owner's requirement.

## 2. Starting point: what the PoC already does

**Integration.** A general plugin (`fastdecode:register`), configured through environment variables.
- It registers its attention backend as `CUSTOM`. With no CPU tier configured, the backend behaves like stock FlashAttention.
- When `FASTDECODE_CPU_KV_GB` or `FASTDECODE_CPU_BLOCKS` is set, it patches three vLLM internals in the engine process:
  - `EngineCore._initialize_kv_caches`: GPU profiling settles on G blocks, then the scheduler is handed G + C.
  - `FreeKVCacheBlockQueue.prepend_n`: freed GPU blocks go to the front of the free queue and freed CPU blocks to the back, so CPU blocks are used only once the GPU tier is full.
  - The startup capacity check, so that a request spanning both tiers is allowed.
- It refuses to start with prefix caching, chunked prefill, speculative decoding, or more than one GPU.

**Worker side.**
- **CPU tier:** per-layer K and V tensors in ordinary host memory, shaped `[C, KV heads, block size, head size]`, plus pinned staging buffers for copies.
- **Planner (`plan.py`):** sorts each step's requests into P, S and F. A step with no CPU-tier work takes the stock path.
- **Backend:** a subclass of vLLM's FlashAttention backend. In each layer it:
  1. writes the new K/V: GPU slots directly on the GPU; CPU slots are copied to the host and written there;
  2. launches all GPU attention: P requests, the GPU part of S requests, and F requests from their fresh q/k/v;
  3. computes the CPU part of S requests with the C++ kernel;
  4. merges the two parts of each S request using their log-sum-exp, which is mathematically exact.
- **CPU kernel:** hand-written C++ (OpenMP plus AVX2/F16C, fp32 accumulation, with a scalar fallback), compiled on first use with `-march=native`.

**Verification and evaluation.** Worth keeping as is.
- **Tests:** 51 CPU-only tests, plus a GPU self-test that compares the split path against stock FlashAttention using real CUDA kernels. An optional online self-check is turned on with `FASTDECODE_VERIFY=1`.
- **Token-level parity:** compared against stock vLLM with vLLM's own `check_logprobs_close`. Alongside it, a measured noise floor: stock vLLM against itself with a different batch limit.
- **Task-level parity:** GSM8K, using McNemar's test and a TOST equivalence test.
- **Benchmarks:**
  - Every arm gets the same GPU KV size.
  - Sessions alternate in ABBA order, at least 4 per arm.
  - Results come with bootstrap 95% intervals, Welch's t-test and Mann-Whitney.
  - Arms: `baseline`; `baseline_pw` (piecewise CUDA graphs only); `fd_c0` (the FastDecode path with an empty CPU tier, to measure overhead); `fastdecode`.

**PR #1: the Figure 5 pipeline (validated on a GPU in Phase 0).**
- It runs vLLM's dual-batch overlap (DBO) on one GPU by patching five pieces of the V2 model runner. Three are the ones the AFD plugin patches, `maybe_build_ubatch_runner`, `dispatch_cg_and_sync_dp` and `UBatchRunner._make_forward_contexts`; the other two are `create_ubatch_slices` and `UBatchContext.__exit__`. The worker's metadata builder installs them, so other vLLM processes never import the V2 runner.
- In each layer, a micro-batch hands its CPU part to a worker thread, yields, and collects the result when it resumes. The kernels release the GIL, and each micro-batch has its own staging buffers.
- It splits a step only when a scheduled request has KV in the CPU tier and the step has no prefill. The cut goes where the two halves' CPU work (CPU blocks per request) is closest, not at the token midpoint.
- An exception in either micro-batch, on the CPU worker or in the thread itself, fails the step with its cause instead of deadlocking.
- It adds the arms `baseline_eager`, `fastdecode_eager` and `fastdecode_sr`, the test script `scripts/sr_spike.sh`, and `tests/test_sr.py`, which runs vLLM's real micro-batch threads and hand-off protocol on the CPU.
- The four limitations the PR first listed (hang on exception, midpoint split, splitting steps with no CPU work, no tests) were fixed in `d6fd91d`.

**Measured in Phase 0** (AWS g6.16xlarge, vLLM 0.31.0; [full results](../../phase0-results.md)).
- At the PoC's settings (vicuna-7b, 1 GiB of GPU KV), the PoC runs at 4.5× stock vLLM and the pipeline at 5.7×.
- With realistic GPU KV, the PoC gains 1.33× on vicuna-7b and 1.63× on Qwen3-8B (GQA). The pipeline gains 1.55× and 1.30×.
- The pipeline is slower than the plain PoC when most KV is on the GPU (Qwen3-8B, 5 GiB), so splitting must be conditional (§7.1).
- Still open: long-context output parity, a stronger stock baseline, and real workloads.

**Measured in Phase 1** (same machine type, vLLM 0.36.0; [full results](../../phase1-results.md)).
- Speedups match Phase 0 within 10%: 4.8× (PoC) and 5.6× (pipeline) on vicuna-7b at 1 GiB, 1.61× and 1.30× on Qwen3-8B at 5 GiB.
- Token parity has no failures at block sizes 16 and 64.
- At vLLM's new default block size of 64, the PoC gains 1.68× on Qwen3-8B; the pipeline is unchanged.

## 3. Goals, non-goals, anti-goals

**Goals**

| # | Goal |
|---|---|
| G1 | Works with unmodified vLLM 0.36.x (ported from 0.31.0). |
| G2 | Tiered KV: GPU first, CPU tier for overflow, attention over the CPU tier on CPU cores. The paper's placement is just a configuration (a tiny GPU tier). |
| G3 | Output parity with stock vLLM by the PoC's criteria (§8). |
| G4 | The Figure 5 pipeline from PR #1, validated and made robust. |
| G5 | Load-aware admission: the paper's load-stabilizing schedule, adapted to variable output lengths. |
| G6 | Close the PoC's main functional gaps: chunked-prefill continuation and prefix-cache hits on CPU-tier KV. |
| G7 | Reproducible benchmarks and a calibrated performance model, including GQA models. |
| G8 | Quality fit for `vllm-project`: Apache-2.0 (pending, §13), lint, tests, docs, CI, documented patches. |
| G9 | Later: CPU attention on remote CPU nodes, validated on cloud GPUs paired with CPU clusters. |

**Non-goals for the first release**
- More than one GPU: tensor, pipeline or data parallelism above 1.
- Speculative decoding, LoRA, multimodal input.
- MLA, sparse-attention, hybrid and encoder-decoder models; sliding-window attention; attention sinks.
- Interactive latency targets.
- Non-NVIDIA GPUs.

**Anti-goals.** Each of these counts as failure even if everything runs.
- **Needing a fork** or a patched vLLM build.
- **Silent wrong output.** Unsupported configurations must fail at startup.
- **Regressing stock behavior when nothing spills.** `fd_c0` must match `baseline_pw` within noise.
- **Pitching against a weak baseline** (§8).
- **Undocumented monkeypatching** (§6.3).

## 4. Constraints

**vLLM version.** The target is `0.36.*`. In that release, Model Runner V2 is the only GPU model runner.

**What the port has to change.** Checked against the v0.36.0 tag:

| What the PoC relies on in 0.31.0 | In 0.36.0 | Port action |
|---|---|---|
| `kv_cache_utils._check_enough_kv_cache_memory` and `_pool_bytes_per_block` | Moved to `vllm.v1.core.kv_cache_planning` | Apply the capacity-check patch there, with the new signature. |
| `vllm.utils.torch_utils.is_quantized_kv_cache` | Moved to `vllm.v1.kv_cache_interface` | Update the import. |
| `vllm_config.use_v2_model_runner` and `VLLM_USE_V2_MODEL_RUNNER` | Gone, since V2 is the only runner | Drop the check. |
| The GPU block count is fixed once `_initialize_kv_caches` returns | The extensible KV cache, on by default on CUDA, settles the GPU block count only after warmup | Turn it off (`--no-enable-extensible-kv-cache`) or adapt the tier boundary. The PoC's ID-based split assumes G never changes. |
| Everything else it touches: `_initialize_kv_caches`, `FreeKVCacheBlockQueue.prepend_n`/`append_n`, `KVCacheConfig.num_blocks`, the FlashAttention backend classes and helpers, the three DBO functions | Still present | Re-verify behavior, not just names. |
| The CPU kernel compiles as C++17 | torch 2.14 headers reject C++17, so it does not build | Compile as C++20. |

**Micro-batching on one GPU.** v0.36.0 splits a step on a single data-parallel rank only for tensor-parallel setups, which need two or more GPUs, so PR #1's patches remain necessary. One fewer is needed: 0.36 builds the forward contexts correctly on one GPU.

**CUDA graphs.** The backend runs attention outside CUDA graphs (piecewise mode). The pipelined mode needs fully eager execution.

**Host CPU.** The PoC kernel needs AVX2 and F16C to run fast; on CPUs without them it falls back to scalar code. AVX-512, AMX and FP8 KV would need vLLM's own CPU kernels, vendored later (§5).

**License.** The PoC repo has no license. Apache-2.0 needs both authors to agree (§13).

**Development machine.** The Mac has no CUDA. The kernel's scalar fallback may let the CPU tests run locally once OpenMP is installed; that hasn't been tried. Everything else runs on AWS, reached over SSH from the Mac.

**Test hardware: AWS.** The project owner chose AWS. The instance choices are my calls.
- **Development and Phase 0:** g6 instances (1× NVIDIA L4, 24 GB). A 24 GB GPU is FastDecode's sweet spot. Smaller g6 sizes are enough for correctness runs.
- **Benchmarks:** two setups, so the gap between them shows how much host memory bandwidth matters.
  - *Typical cloud host:* g6.16xlarge (1× L4; 64 vCPU AMD EPYC 7R13, 256 GiB; about $3.40/hr on-demand). Its CPU is older (DDR4, no AVX-512); the PoC's AVX2 kernel runs on it.
  - *Modern host:* g7.8xlarge (1× RTX PRO 4500, 32 GB; 32 vCPU Intel Xeon 6, 128 GiB).
- **Clean headline numbers:** optionally, one run on a full-host size. VM slices share memory bandwidth with other tenants, so a full host gives cleaner results.
- **Cluster phase:** AWS CPU instances on the same network.
- **Region:** one where both g6 and g7 are offered (G7 launched in US East (Ohio) and US West (Oregon)).
- **Prerequisite:** the account's "Running On-Demand G and VT instances" quota must be at least 64 vCPUs. Increases can take a day or more.

## 5. Approach (decided)

- **Build on the PoC, in its repo.** Port it to vLLM 0.36 on the branch `port-vllm-0.36`, keeping `master` and `feat/sr-split` as the 0.31 reference. *(Project owner.)*
- **A general plugin, not a platform plugin.** *(Project owner.)*
- **Tiered KV, as in the PoC.** This replaces the earlier draft's all-KV-on-CPU design. *(My call.)*
  - It can't do worse than stock vLLM until the batch spills.
  - It covers the paper's placement by configuration.
  - It needs no custom worker or KV allocator.
- **Keep the PoC's CPU kernel.** Vendor vLLM's AVX-512/AMX/FP8 CPU kernels only if measurements show the kernel limits throughput, or for FP8 KV. *(My call.)*
- **Local CPUs first, CPU clusters later.** Testing on cloud GPUs with CPU clusters is required eventually. *(Project owner.)*
- **Validate PR #1 on 0.31 before porting it.** This keeps pipeline bugs and porting bugs separate. *(My call.)*

**Alternatives rejected** (unchanged from the first draft):
- Going straight into vLLM core: likely months of review, then a redirect to a plugin, as happened with AFD.
- A fork: constant rebasing against vLLM's frequent releases.

## 6. Architecture after the port

### 6.1 Modules

| Module | Role | Port work |
|---|---|---|
| `fastdecode/__init__.py` | Entry point; registers the backend; applies patches when enabled | Keep `CUSTOM`: a backend name added at run time cannot be unpickled in vLLM's spawned processes *(my call)* |
| `fastdecode/patches.py` | G + C blocks for the scheduler, GPU-first free queue, capacity check | Move the capacity-check patch to `kv_cache_planning`; handle the extensible KV cache; add compat headers |
| `fastdecode/state.py` | CPU tier and pinned staging buffers (one set per micro-batch) | None expected |
| `fastdecode/plan.py` | Per-step P/S/F plan | Add continuation chunks (§7.2) |
| `fastdecode/backend.py` | FlashAttention subclass: split, CPU part, merge | Update imports; re-check FlashAttention internals |
| `fastdecode/cpu_ops.py`, `csrc/cpu_attn.cpp` | CPU kernel, compiled on first use | Compile as C++20 |
| `fastdecode/sr.py` (PR #1) | Micro-batching patches; CPU part on a worker thread | Port four of the five patches to 0.36's V2 runner (§7.1) |
| `fastdecode/verify.py` | Online self-check | None expected |
| `fastdecode/compat/` *(new)* | All patches of vLLM internals, each with its reason, pinned upstream reference and removal plan; a startup check for supported vLLM versions | New |
| `fastdecode/scheduler.py` *(new, Phase 3)* | Load-aware admission (§7.4) | New |

### 6.2 Per-step flow

**Unpipelined:** the four per-layer steps listed under "Worker side" in §2.

**Pipelined (Figure 5).** The step's batch is split into two micro-batches running on two threads. In each layer, a micro-batch:
1. launches its GPU work and the copies for its CPU part;
2. hands the CPU part to the worker thread and yields, so the other micro-batch's GPU work runs in the meantime;
3. on resume, waits for its CPU part, copies the result back and merges.

### 6.3 Patch policy

Every patch of a vLLM internal lives in `compat/` and is applied only when FastDecode is enabled. Each patch records:
- why it exists;
- the upstream file, function and commit it replaces;
- when it can be removed.

This is the AFD plugin's convention. The plugin refuses to start on an untested vLLM minor version unless an override is set.

### 6.4 Configuration

Keep the PoC's environment variables for now; they reach every vLLM process without extra wiring. Moving to `--additional-config` is left to the builder. Example for 0.36, unpipelined:

```bash
FASTDECODE_CPU_KV_GB=64 FASTDECODE_CPU_THREADS=24 \
vllm serve <model> --attention-backend CUSTOM \
  --no-enable-extensible-kv-cache \
  --no-enable-prefix-caching --no-enable-chunked-prefill
```

## 7. Work beyond the port

### 7.1 Make the pipeline robust

PR #1's original limitations are fixed on 0.31 (§2). What remains:
- Split a step only when the estimated CPU time exceeds the extra GPU cost of running two half-batches. In Phase 0 an unconditional split was 20% slower on Qwen3-8B with 5 GiB of GPU KV.
- Port four of its five patches to 0.36; `tests/test_sr.py` must pass there too.
- Check that the CPU-work split still balances when requests have very uneven CPU-tier lengths. If it doesn't, weigh requests by tokens on the CPU rather than blocks.

### 7.2 Chunked prefill and prefix caching

The PoC rejects any multi-token query that has earlier context in the CPU tier. Attention for such a chunk can be computed in three parts and merged exactly by log-sum-exp:
1. the CPU-tier part, on the CPU. It needs no causal mask, because all of it comes before the chunk;
2. the GPU-tier part, on the GPU;
3. the chunk itself, causally, on the GPU.

This requires the CPU kernel to handle several query tokens per request. The detailed design is left to the builder.

### 7.3 FP8 KV (later)

Needs vendored AVX-512/AMX kernels.

### 7.4 Load-aware admission (Phase 3)

This is the paper's Algorithm 1, adapted to variable output lengths:
1. Estimate each running request's remaining length.
2. Project the CPU attention load over the coming steps.
3. Admit a waiting request only while the projected peak stays under a limit.

It can be built as an `AsyncScheduler` subclass (`--scheduler-cls`), or, for offline jobs, as a driver around `LLM.generate`.

### 7.5 CPU clusters (Phase 4)

The backend reaches the CPU side only through the CPU-part function:
- **Inputs:** q, the new K/V, slot positions, CPU-tier block tables and lengths.
- **Outputs:** o and the log-sum-exp.

A remote implementation can replace that function, with one CPU tier per node.

## 8. Evaluation

Use the PoC's method (§2) unchanged, extended to vLLM 0.36 and to GQA models. On top of it *(my calls)*:
- **Natural GPU KV for headline comparisons.** Stock vLLM gets all the GPU memory it would use on its own. Shrinking the GPU tier with `--gpu-kv-gib` is only for controlled experiments.
- **Matched precision.** Both sides use the same weight and KV precision. Low-bit KV caches, FP8 weights and speculative decoding are reported for context but don't count toward the go/no-go.
- **Models:** vicuna-7b (the PoC's reference), plus Llama-3.1-8B-Instruct and Qwen3-8B (both GQA).
- **Workloads:**
  - *Calibration:* fixed lengths with `ignore_eos`: 1,024-token prompts and 512–8,192 output tokens.
  - *Headline:* Qwen3-8B in thinking mode on math prompts, stopping naturally.
- **Unit of comparison:** one GPU plus the host resources it uses. Report the CPU cores and memory bandwidth used.
- **Losing cases:** show them too, with the performance model's prediction next to each measurement.

## 9. Phases

**Phase 0: reproduce and validate on 0.31** (about 1 week, on AWS g6)
- Re-run the PoC's benchmark and record the hardware, model and numbers.
- Run PR #1's `sr_spike.sh`. It must pass these checks:
  - no hang, and some steps actually micro-batched;
  - token parity;
  - `fastdecode_sr` compared against `fastdecode_eager`.

  Fix what fails, then merge PR #1 once it passes.
- Calibrate the performance model.
- **Go/no-go:** the speedup reproduces on AWS g6. If it doesn't, the project owner decides what happens next.

**Phase 1: port to 0.36** (about 1–2 weeks)
- The changes in §4's table, `compat/` with its version check, and the C++20 build.
- **Exit:** the PoC's tests, the GPU self-test and token parity all pass on 0.36. Benchmark results match the 0.31 numbers within noise, or the difference is explained.

**Phase 2: complete and fast** (about 3–5 weeks)
- The pipeline on 0.36 (§7.1).
- Chunked prefill and prefix caching (§7.2).
- NUMA-aware thread pinning.
- GQA models and the headline benchmark.
- **Exit:** it beats the strongest stock baseline on the headline workload, with the 95% interval above 1×, and parity holds.

**Phase 3: scheduling** (about 1–2 weeks). See §7.4.

**Phase 4: CPU clusters** (about 4–8 weeks). See §7.5. Tested on cloud GPUs paired with CPU clusters.

**Outreach and upstream** (from Phase 2 on)
- An RFC to vLLM that references #3606 and the AFD precedent, with the numbers.
- Upstream hooks to propose, each of which removes one patch:
  - native micro-batching on a single GPU (AFD needs this too);
  - a hook for the KV tier or allocator;
  - a scheduler admission hook;
  - a capacity-check hook.

## 10. Risks

- **vLLM internals keep changing.** Mitigation: version pin, `compat/`, CI against vLLM `main`.
- **The pipeline can lose** when little KV is on the CPU. Mitigation: split conditionally (§7.1).
- **Newer models leave less to gain.** Many 2026 models use linear, sliding-window or compressed attention, which is out of scope (§3) and stores less KV. Standard GQA models still gain (§2).
- **The extensible KV cache interaction is subtle.** Turning it off is the safe default.
- **Host-core contention.** vLLM's own processes compete with the CPU attention threads for cores.
- **Per-token latency goes up.** This is a throughput feature.
- **Missing prerequisites:** no license yet (§13), and AWS GPU quota increases can take days.

## 11. Left to the builder

- **Port details:** the exact form of the capacity-check patch for 0.36, and whether to turn off or adapt to the extensible KV cache.
- **Configuration:** environment variables versus `--additional-config`.
- **Tuning:** kernel threading details, the micro-batch split heuristic, the admission limit, metric names.
- **Chunked prefill:** the detailed design of §7.2, within the math stated there.

## 12. Decisions made

**Made by the project owner**
- Build on the PoC in its repo, on the branch `port-vllm-0.36`.
- A general plugin, not a platform plugin.
- Eventually test on cloud GPUs paired with CPU clusters.
- Test on AWS.
- The open questions in §13 are postponed.

**My calls, open to correction**
- **Architecture and code:**
  - tiered KV instead of all KV on the CPU;
  - keep the PoC's CPU kernel and vendor vLLM's later;
  - keep the backend name `CUSTOM`.
- **Sequencing:**
  - validate PR #1 on 0.31 before the port;
  - AWS instances: g6 for development and Phase 0; g6.16xlarge and g7.8xlarge for benchmarks (§4);
  - the phases in §9.
- **Evaluation and licensing:**
  - the evaluation additions in §8;
  - Apache-2.0, which needs the co-author's agreement.

## 13. Open questions

The project owner has postponed these. Neither blocks Phase 0. Access is settled: the builder reaches the AWS instances over SSH.

1. **PoC results.** Which branch produced the speedup? On what machine (GPU, CPU, RAM), with which model and workload? How large was it? *Partly answered:* Phase 0 measured 4.5× on AWS. The details of the original run are still unknown.
2. **License.** Do both authors agree to Apache-2.0? It's needed before the RFC and before any move into `vllm-project`.
