# FastDecode as a vLLM plugin: feasibility and plan

*Draft, 2026-12-04. Research only; nothing has been built yet.*

> **Partly superseded.** This study was written before reading the existing proof of concept (PoC). Its architecture (§5) and plan (§7) assume all KV lives on the CPU. The [design doc](superpowers/specs/2026-12-04-vllm-fastdecode-plugin-design.md) builds on the PoC's tiered design instead. The paper summary, the vLLM extension points and the code references here remain current.

Checked against:
- the FastDecode paper (arXiv:2403.11421v1)
- the vLLM "Plugin System" docs (latest; the page is dated 2026-12-01)
- vLLM `main` at commit `98c7ff9` (2026-12-04). The latest release is v0.34.0 (2026-11-16).

## 1. Verdict

**FastDecode is feasible as an out-of-tree vLLM plugin, without forking vLLM. Only the first slice runs on documented plugin APIs, though. The rest subclasses or overrides vLLM internals at runtime.**

- **Documented and stable enough.** A `vllm.general_plugins` entry point loads our code in every vLLM process. The attention-backend registry lets us add a `FASTDECODE` backend that computes attention on the CPU. Together these are enough for a correct but unpipelined version: the GPU and CPU take turns instead of overlapping.
- **Reachable, but internal.** Three parts depend on internals with no compatibility promise:
  - keeping the KV cache in host RAM (needs a custom worker and model runner)
  - the paper's two-micro-batch CPU/GPU pipeline (needs Model Runner V2's dual-batch-overlap code)
  - its load-stabilizing scheduler (`--scheduler-cls`, which vLLM itself labels "not public")

  vLLM releases about every two weeks, so the plugin must pin a vLLM version and keep up with it.
- **Upstream never actually decided.**
  - vLLM's FastDecode feature request ([#3606](https://github.com/vllm-project/vllm/issues/3606)) was opened by vLLM maintainer simon-mo.
  - The same day, another core maintainer (youkaichao) commented, labelled "imo", that CPU/GPU scheduling "would be a nightmare" and "might fit better for a product, rather than an open-source project".
  - No RFC, design or PR followed. vLLM's stale bot closed the issue in November 2024 and invited a reopen.
- **The closest precedent ended up as an official plugin.** Attention-FFN disaggregation (AFD) also splits attention from the rest of the model and overlaps two micro-batches.
  - Its ~2,900-line core PR ([#29772](https://github.com/vllm-project/vllm/pull/29772)) sat in review for eight months.
  - In July 2026 it moved to [`vllm-project/afd-plugin`](https://github.com/vllm-project/afd-plugin), an official repo under vLLM's GitHub org.
  - That plugin hooks into vLLM the same way this document proposes: general-plugin entry point, its own worker and model runners, and scoped patches of vLLM internals pinned to v0.34.0.

  For this class of feature, "merged by vLLM" in practice means an official plugin plus small core hooks.
- **The payoff depends on hardware and workload, and it's smaller than the paper's 1.88–5.04× for today's models.** The paper used older models where every query head has its own key/value head. Today's models share KV heads across groups of query heads (grouped-query attention, GQA), and vLLM can store KV in FP8. Together these shrink KV 4–16×, so plain vLLM already fits far larger batches. FastDecode still wins clearly when all of these hold:
  - the GPU is memory-poor (24–48 GB class)
  - outputs or contexts are long
  - 0.2–0.5 s per token is acceptable (offline or batch work)
  - the host has plenty of DRAM bandwidth

  On an 80 GB-class GPU serving an 8B model, it loses (Section 6).

**Recommendation:** build local-first, using the GPU server's own CPU sockets as the paper's "R-workers". Gate the expensive parts (pipeline, remote CPU nodes) on a measured go/no-go.

### Alternatives considered

| Option | Verdict |
|---|---|
| **Plugin** (general plugin plus CLI flags; optional platform wrapper) | **Chosen.** No fork, keeps vLLM's serving stack, and confines internal touchpoints to one place. |
| Fork vLLM | Maximum control, but vLLM releases every ~2 weeks and keeps changing the exact files this touches (worker, model runner, scheduler). Rebasing would dominate the work. |
| Standalone system (like the paper's own prototype) | Easiest to control, but gives up vLLM's scheduler, API server, model coverage and kernels, so it isn't a vLLM extension. |

## 2. What FastDecode needs (from the paper)

| Paper element | What it means in practice |
|---|---|
| **R-part / S-part split** | The R-part is the parameter-free attention core: softmax(q·Kᵀ)·V over the KV cache. The S-part is everything with weights: QKV and output projections, MLP, norms, embeddings and the LM head. |
| **KV cache and R-part on CPUs** | "R-workers" hold the KV cache and compute attention. In the paper they are a C++ service on separate CPU nodes connected over InfiniBand. The GPU "S-worker" sends each token's q, k, v out and gets o back: about 32 KB per token per layer for Llama-7B, instead of moving the KV cache. |
| **Huge batches** | With no KV on the GPU, batches of 128–1024+ sequences fit, and the S-part matrix multiplies run efficiently. |
| **Two-stage pipeline** (Fig. 5) | Two mini-batches, A and B, alternate layer by layer: the GPU runs B's S-part while the CPUs run A's R-part. Overlap is perfect only when the two take equally long. |
| **Sequence-level load-stabilizing schedule (SLS)** (Alg. 1) | R-part cost grows with total context length, so new sequences are admitted in staggered groups to keep it flat. Measured: per-step latency settles at 66–70% of the peak without SLS, and throughput rises 8–13%. |
| **Performance model** (Eq. 7–11) | Picks batch size B and CPU count P from micro-benchmarks: P ≈ B·S·R / (2·T(B)). Here T(B) is the S-part time per layer at batch B, R is the R-part time per token per CPU, and S is the maximum sequence length. |
| **CPU kernel** | Mixed precision: fp16 KV in memory, fp32 math (via AVX2's fp16-to-fp32 conversion). Quantized KV is optional. |

**Gaps the paper leaves open**, which the plugin has to decide:
- prefill. The evaluation used short prompts and generated 1024 tokens.
- chunked prefill, prefix caching and preemption
- variable output lengths. SLS assumes every sequence generates S tokens.
- GQA and MLA models. The paper evaluated Llama-7B and 13B (one KV head per query head) and OPT-175B.
- tensor parallelism beyond two GPUs

The evaluation also extrapolated from reduced-layer models, ran on an NVIDIA A10, and compared against early-2024 vLLM, which swapped KV between GPU and host.

## 3. What changed since 2024

| Change | Effect |
|---|---|
| Grouped-query attention is standard (e.g., Llama-3 has 8 KV heads for 32 query heads) | KV per token is 4–8× smaller, so GPU-only batches are 4–8× larger and FastDecode's edge shrinks. Decode attention also does G FLOPs per byte of KV (G = query heads per KV head). That is still close to bandwidth-bound on CPUs with AVX-512 or AMX. |
| FP8 KV cache is routine in vLLM | Halves GPU KV again. The CPU side can also store FP8 (vLLM's CPU kernels support it). |
| GPUs with 80–192 GB | The memory wall mainly hurts 24–48 GB GPUs now. |
| DDR5 servers: 12 memory channels per socket, roughly 400–800 GB/s per socket, Intel AMX | 2–6× the per-socket bandwidth of the paper's CPUs (128–205 GB/s), so the GPU server's own sockets are viable R-workers. |
| Long reasoning outputs | More KV per request, which favors FastDecode. |
| vLLM V1 and Model Runner V2 (async scheduling, CUDA graphs) | A much stronger baseline, and different integration points (Section 4). |

## 4. vLLM extension points, verified in code

Paths refer to the vLLM repo at `98c7ff9`. Permalinks are in Section 11.

| # | FastDecode need | Mechanism | Status |
|---|---|---|---|
| 1 | Load code in every vLLM process | `vllm.general_plugins` entry point. The registered function must be re-entrant. | **Documented** |
| 2 | Replace attention | Call `register_backend("FASTDECODE", "<pkg>.FastDecodeBackend")`, then pass `--attention-backend FASTDECODE`. General plugins load in `add_cli_args`, before arguments are parsed, so the new name resolves. A built-in `CUSTOM` slot also exists. | **Documented.** The plugin doc's deprecation note points to this API. |
| 3 | Attention runs outside CUDA graphs | The backend's metadata builder declares `AttentionCGSupport.NEVER`, and vLLM runs with `cudagraph_mode=PIECEWISE`. Full-graph modes are rejected for backends like this. | Public backend API |
| 4 | Size the KV cache by host RAM | `--kv-cache-memory-bytes` replaces the GPU memory estimate (a compile/profile pass still runs). The worker doesn't check the value against GPU memory. It also turns off the VMM-backed "extensible" KV cache, which is otherwise on by default on CUDA. | Public config |
| 5 | Allocate the KV cache in host memory | **(a)** A custom worker (`--worker-cls`; the docstring of `Worker._make_model_runner` names it as the override point). Its model runner passes an `allocate(nbytes)` callable into `init_kv_cache` → `allocate_kv_cache` that returns pinned host memory, optionally with a GPU-addressable view from `get_accelerator_view_from_cpu_tensor`. Today that means overriding `GPUModelRunner.initialize_kv_cache`, because the allocator is a local variable there. **(b)** A KV connector loaded through `kv_connector_module_path`, whose `get_mem_pool_context()` supplies the allocation context. **(c)** vLLM has `host_resident` KV groups, but only HiSparse's second memory pool uses them. | **Internal** (a); semi-public (b); not usable (c) |
| 6 | CPU attention kernels | Vendor vLLM's CPU paged-attention kernels (`csrc/cpu/cpu_attn*.hpp`, Apache-2.0; AVX-512, AMX, FP8 and Arm NEON variants). vLLM compiles them only when `VLLM_TARGET_DEVICE=cpu`, so the CUDA wheel doesn't include them. They handle variable-length causal queries, sliding windows, attention sinks, soft-capping and FP8 KV, so prefill, chunked prefill and decode can all run on the CPU. | Vendored copy that we maintain |
| 7 | Map each batch row to its request on the CPU, without waiting on the GPU | `CommonAttentionMetadata` already carries CPU copies: `query_start_loc_cpu`, `seq_lens_cpu_upper_bound` (exact when speculative decoding is off) and `req_idx`. The block table and slot mapping are GPU tensors: copy them once per step (about 0.5 MB at batch 512), or mirror them from the scheduler's output. | Internal data class |
| 8 | Two-micro-batch pipeline | Model Runner V2's dual batch overlap (DBO). `UBatchRunner` splits the batch, builds attention metadata per micro-batch, and runs two threads that swap at every `dbo_yield()`. Our backend would submit the CPU attention, then yield. **Blocker:** on a single GPU the runner is never built. The only split schedule that works without data parallelism (`all-reduce-overlap`) is rejected unless tensor parallelism is above 1. That describes `main`; the v0.34.0 release has no single-rank split at all. DBO also rejects piecewise CUDA graphs, so pipelined serving runs without CUDA graphs. The official AFD plugin patches this same gate in `afd_plugin/compat/patches/gpu_mrv2_ubatching.py`: it patches `maybe_build_ubatch_runner`, the single-rank forward contexts, and the per-step split decision. Its stated removal plan is "when native GPU DBO supports DP1". | **Internal.** Needs scoped patches like AFD's, or a small upstream change that both plugins would use. |
| 9 | Load-stabilizing admission | Pass `--scheduler-cls` an `AsyncScheduler` subclass that wraps `schedule()`. It can hold back waiting requests, or pass its own `throttle_prefills` decision. The scheduler is about 4,150 lines, so don't reimplement `schedule()`. | **Internal.** vLLM logs that custom schedulers are "not public and compatibility may not be maintained". |
| 10 | One-switch setup (optional) | A `vllm.platform_plugins` entry that subclasses `CudaPlatform` and activates only when, say, `VLLM_FASTDECODE=1`. Its `check_and_update_config` sets the worker class, scheduler, CUDA-graph mode and KV size. An active out-of-tree platform takes precedence over the built-in CUDA one. | Documented mechanism; subclassing CUDA is unusual |
| 11 | Metrics (R-part time, pipeline bubbles, load) | `vllm.stat_logger_plugins` | **Documented** |

## 5. Proposed architecture (local-first)

```
 GPU worker process (one per GPU)
 ┌──────────────────────────────────────────────────────────────────┐
 │ GPUModelRunner subclass (Model Runner V2)                        │
 │  µbatch A thread ◄── ping-pong at dbo_yield() ──► µbatch B thread│
 │                                                                  │
 │  S-part on GPU: QKV proj ─► FASTDECODE attention ─► O proj, MLP  │
 │                               │ D2H q,k,v   ▲ H2D o              │
 │                               ▼ (copy stream, pinned staging)    │
 │  fastdecode C++ runtime (releases the GIL)                       │
 │    • thread pool pinned per NUMA node; cores reserved for vLLM   │
 │    • writes new k,v into host KV pages                           │
 │    • paged attention (vendored vLLM CPU kernels)                 │
 │                                                                  │
 │  KV cache: pinned host DRAM, sized by --kv-cache-memory-bytes,   │
 │  addressed through vLLM's own block tables                       │
 └──────────────────────────────────────────────────────────────────┘
 EngineCore: AsyncScheduler subclass = admission by R-part load (SLS)
```

**Design calls, with reasons:**

- **Index host KV with vLLM's own block IDs.** vLLM's block manager keeps handling capacity, preemption and freeing, so the plugin needs no request-lifecycle hooks. Prefix sharing also works for decode without extra code.
- **Local CPUs first.** No networking is needed, and a modern two-socket server has roughly the memory bandwidth the paper got from four extra nodes. Remote R-workers move to Phase 4.
- **Prefill.**
  - MVP: every attention call runs on the CPU, for correctness.
  - Phase 2: prompt chunks with no earlier context run on the GPU straight from the fresh q/k/v (FlashAttention varlen; no KV read), and their K/V are copied to the host. Continuation chunks and prefix-cache hits stay on the CPU.
  - Later: the GPU could read host KV over PCIe through a GPU-addressable view.
- **PCIe traffic is modest.** For Llama-3.1-8B, each token sends 12 KiB per layer to the host (q 8 KiB, k+v 4 KiB) and 8 KiB back (o). At batch 512 that's about 320 MiB per step, roughly 13 ms on PCIe 4.0 x16. A separate copy stream can overlap it with compute.
- **Threading.** DBO already ensures only one micro-batch thread runs Python at a time. CPU attention runs on C++ threads, so Python's global interpreter lock never holds up one micro-batch's R-part while the other launches GPU kernels.

## 6. Will it pay off?

These are back-of-envelope figures; Phase 0 replaces them with measurements.

Throughput ≈ min(GPU S-part ceiling, host R-part ceiling) × pipeline efficiency, where:
- the host R-part ceiling ≈ host DRAM bandwidth ÷ (average context × KV bytes per token)
- the GPU S-part ceiling ≈ achieved FLOP/s ÷ (2 × parameters)
- pipeline efficiency is about 0.75–0.85, judging from the paper's traces

Example: Llama-3.1-8B, bf16 weights, 128 KiB of KV per token, about 2k average context during decode.

| Setup | Batch that fits | Est. output throughput | Per-token latency |
|---|---|---|---|
| L4 24 GB, GPU-only vLLM, bf16 KV | ~16 | ~0.25k tok/s | ~70 ms |
| L4, GPU-only vLLM, FP8 KV | ~33 | ~0.5k tok/s | ~70 ms |
| L4 + 2-socket DDR5 host (~600 GB/s usable), FastDecode, bf16 KV | 400–1000 | ~1.7–1.9k tok/s (host-bound) | 0.2–0.5 s |
| Same, FP8 KV on host (needs a CPU with AVX-512 or AMX) | 400–1000 | ~2.5–3k tok/s (GPU-bound) | 0.15–0.4 s |
| H100 80 GB, GPU-only vLLM, bf16 KV | ~190 | ~9–10k tok/s | ~20 ms |

Rules of thumb:
- **The gain grows with context length.** At about 512 tokens of average context, the L4 advantage over the FP8 GPU-only baseline drops to about 1.3–1.5×.
- **Host bandwidth caps throughput.** One host's DRAM can't keep up with an H100-class GPU on this model, so there FastDecode is about 4× slower.
- **Host RAM must hold the whole batch's KV.** That's roughly 100–250 GiB for the L4 rows above.

## 7. Phased plan

**Phase 0: measure and spike (~1–2 weeks), ending in a go/no-go.**
- Fix the target: GPU, host CPU and RAM, model, workload (prompt and output lengths), and acceptable latency.
- Micro-benchmarks:
  - S-part time per layer, T(B), for batch sizes 64 to 2048
  - CPU attention throughput with the vendored kernels (bf16 and FP8, per socket, by NUMA placement)
  - pinned-memory copy bandwidth in both directions
- Plug the results into the performance model. Predict the gain over the *strongest* vLLM baseline (FP8 KV, CUDA graphs, prefix caching).
- Throwaway spikes on the pinned vLLM version:
  - **S1:** host-resident KV, via the `allocate` override vs. the KV-connector memory-pool route
  - **S2:** register `FASTDECODE` and select it with piecewise CUDA graphs
  - **S3:** force `UBatchRunner` on with one GPU, with a `dbo_yield()` inside attention
- **Exit:** the predicted gain clears an agreed bar (for example ≥1.5×), and S1–S3 all work.

**Phase 1: correct MVP without overlap (~2–3 weeks).**
- Package `vllm-fastdecode`:
  - general-plugin entry point that registers the backend (re-entrant)
  - custom worker that puts the KV cache in host memory
  - C++ extension: the vendored kernels plus a thin API that runs without the GIL
- The backend copies q, k, v to the host, writes K/V and runs paged attention on the CPU for every phase, then copies o back.
- Fail fast in `validate_configuration` for features out of scope: speculative decoding, LoRA, MLA, multimodal, tensor parallelism above 1.
- Tests:
  - kernel tests against a PyTorch reference; these can likely run on this Mac via the NEON path
  - end-to-end greedy-output equality against `FLASH_ATTN` on small models (e.g., Qwen3-0.6B, Llama-3.2-1B)
  - batches larger than GPU-only KV capacity, preemption, long prompts
- **Exit:** identical greedy outputs on a fixed prompt set, and batches beyond GPU-only capacity run.

**Phase 2: make it fast (~3–5 weeks).**
- GPU prefill for chunks with no earlier context, with K/V written back to the host asynchronously.
- A separate copy stream, pinned staging buffers and event-based syncs, so the main stream never stalls.
- The pipeline:
  - a model-runner subclass turns `UBatchRunner` on with one GPU
  - the backend hands the R-part to the C++ pool, calls `dbo_yield()`, and waits for the result when it resumes
  - micro-batches are split by context length rather than token count
- NUMA: pin R-part threads. Interleave KV pages across nodes first; per-node pools later.
- **Exit:** throughput within about 25% of the Phase 0 prediction, and above the strongest baseline on the target workload.

**Phase 3: scheduling (~1–2 weeks).**
- An `AsyncScheduler` subclass admits new requests only while the projected R-part load stays under a limit, W_lim. This is Algorithm 1 extended to variable lengths: project each request's length from `max_tokens` or an observed length distribution.
- For offline jobs, an admission controller wrapped around `LLM.generate` is an alternative that uses only stable APIs.
- **Exit:** flatter per-step latency, and a throughput gain on workloads where many requests start together.

**Phase 4: scale out (optional, ~4–8 weeks).**
- A remote R-worker service in C++, with TCP transport first and RDMA (UCX or NIXL) later.
- Request-to-worker placement, per-worker KV pools and failure handling.
- Tensor parallelism above 1, with one R-worker group per GPU rank (paper §5.3).

**Throughout:**
- Pin `vllm==0.34.*` and run nightly CI against vLLM `main`.
- Keep every touchpoint with vLLM internals in one adapter module.
- Propose three small upstream hooks, each of which removes an internal dependency:
  - a public hook for allocating the KV backing memory
  - a DBO schedule that lets plugins add yield points on a single GPU
  - a scheduler admission hook

## 8. Risks

| Risk | Mitigation |
|---|---|
| Internal APIs churn: Model Runner V2's design doc says it is "not yet feature-complete", and the scheduler and DBO interfaces are private | Version pin, one adapter module, nightly CI, upstream hooks |
| The gain is too small on the real hardware and workload | The Phase 0 go/no-go comes before Phases 2–4 |
| vLLM's own processes (API server, engine core, tokenization) compete for host cores | Pin cores, reserve some for vLLM, place memory by NUMA node |
| Pinning hundreds of GiB is slow or exceeds the locked-memory limit (`ulimit -l`) | Register in chunks (vLLM's `host_memory` helpers), use hugepages, budget for startup time |
| Pipelined serving runs without CUDA graphs (DBO rejects piecewise graphs, and CPU attention can't sit inside a full graph) | Large batches amortize kernel-launch overhead. Later, CUDA host-function nodes could put the R-part inside a graph. |
| Prefill cases that read earlier context (continuation chunks, prefix hits) are slow on the CPU | GPU path for chunks with no earlier context; measure how often continuations happen |
| Features left out: speculative decoding, LoRA, multimodal, MLA, pipeline parallelism | Clear validation errors. MLA can come later via vLLM's CPU MLA kernels. |
| Per-token latency of 0.15–0.5 s | Aim at throughput and offline use, and expose batch size as the latency knob |

## 9. Decisions needed

1. **Goal:** reproducing the paper's results (research), or a practical throughput tool, for offline batch jobs or online serving?
2. **Hardware:** which GPU; the host CPU (Intel with AMX, or AMD) and its RAM; any extra CPU nodes and how they connect.
3. **Models and workload:** I've assumed dense GQA models (Llama-3.x, Qwen3). What are the typical prompt and output lengths, and how much latency is acceptable?
4. **Dev setup:** this Mac can't run vLLM with CUDA. Integration work needs a Linux machine with an NVIDIA GPU and a large x86 host. Kernel unit tests can run locally.

## 10. Sources

- He & Zhai, "FastDecode: High-Throughput GPU-Efficient LLM Serving using Heterogeneous Pipelines", arXiv:2403.11421v1, 2024-03-18: https://arxiv.org/abs/2403.11421
- vLLM docs, Plugin System: https://docs.vllm.ai/en/latest/design/plugin_system.html (source file `docs/design/plugin_system.md`). Also `docs/design/dbo.md`, `model_runner_v2.md`, `attention_backends.md` and `hisparse.md`.
- vLLM issues:
  - [#3606](https://github.com/vllm-project/vllm/issues/3606): the FastDecode request, opened by simon-mo on 2024-03-25 and closed by the stale bot on 2024-11-29
  - [#29772](https://github.com/vllm-project/vllm/pull/29772): the AFD core PR (+2,855/−108 lines), closed unmerged on 2026-07-24 when the work moved to [`vllm-project/afd-plugin`](https://github.com/vllm-project/afd-plugin)
  - Attention-FFN disaggregation: [#21644](https://github.com/vllm-project/vllm/issues/21644) (closed as completed on 2025-12-04); [#22799](https://github.com/vllm-project/vllm/issues/22799), [#27584](https://github.com/vllm-project/vllm/issues/27584) and [#29485](https://github.com/vllm-project/vllm/issues/29485) (closed as not planned in 2026)
- PyPI: vllm 0.34.0, released 2026-11-16

## 11. Code references (vLLM @ `98c7ff9`)

Base URL: `https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/`

- [`docs/design/plugin_system.md`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/docs/design/plugin_system.md): plugin groups, platform-plugin guide, compatibility policy
- [`vllm/v1/attention/backends/registry.py#L362`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/attention/backends/registry.py#L362): `register_backend`; the `CUSTOM` slot is at L181
- [`vllm/engine/arg_utils.py#L3322`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/engine/arg_utils.py#L3322): general plugins load before CLI arguments are added
- [`vllm/v1/attention/backend.py#L410`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/attention/backend.py#L410): `CommonAttentionMetadata` with its CPU-side fields; `AttentionCGSupport` is at L582
- [`vllm/config/compilation.py#L1609`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/config/compilation.py#L1609): full CUDA graphs are rejected for backends that declare `NEVER`
- [`vllm/v1/worker/gpu_worker.py#L649`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/gpu_worker.py#L649): `_make_model_runner`, the override point; the `kv_cache_memory_bytes` path is at L774, `initialize_from_config` at L975
- [`vllm/config/cache.py#L391`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/config/cache.py#L391): the extensible KV cache is on by default unless `kv_cache_memory_bytes` is set
- [`vllm/v1/worker/utils.py#L596`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/utils.py#L596): `allocate_kv_cache(..., allocate=...)`
- [`vllm/v1/worker/gpu/model_runner.py#L857`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/gpu/model_runner.py#L857): `allocate_fn` is a local variable; the micro-batch runner is built at L793
- [`vllm/distributed/kv_transfer/kv_connector/v1/base.py#L309`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L309): `get_mem_pool_context`
- [`vllm/v1/kv_cache_interface.py#L682`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/kv_cache_interface.py#L682): `host_resident` groups (HiSparse pool only)
- [`vllm/utils/torch_utils.py#L907`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/utils/torch_utils.py#L907): GPU-addressable view of a pinned CPU tensor; [`vllm/utils/host_memory.py#L34`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/utils/host_memory.py#L34) pins large host ranges
- [`CMakeLists.txt#L172`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/CMakeLists.txt#L172): the CPU kernels are compiled only for the CPU target; source in [`csrc/cpu/cpu_attn.cpp`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/csrc/cpu/cpu_attn.cpp)
- [`vllm/v1/worker/gpu/ubatch_utils.py#L610`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/gpu/ubatch_utils.py#L610): `maybe_build_ubatch_runner`
- [`vllm/v1/worker/gpu/dp_utils.py#L317`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/gpu/dp_utils.py#L317): the split decision when there's no data parallelism (only `all-reduce-overlap`)
- [`vllm/config/parallel.py#L1403`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/config/parallel.py#L1403): `all-reduce-overlap` requires tensor parallelism above 1
- [`vllm/v1/worker/ubatching.py#L187`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/worker/ubatching.py#L187): `dbo_yield`
- [`vllm/config/scheduler.py#L304`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/config/scheduler.py#L304): `get_scheduler_cls` and its "not public" warning
- [`vllm/v1/core/sched/scheduler.py#L729`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/v1/core/sched/scheduler.py#L729): `schedule(throttle_prefills=...)`
- [`vllm/platforms/__init__.py#L240`](https://github.com/vllm-project/vllm/blob/98c7ff97397406a21b59494d9ce7aa4f63fff264/vllm/platforms/__init__.py#L240): platform resolution; an active out-of-tree plugin wins
