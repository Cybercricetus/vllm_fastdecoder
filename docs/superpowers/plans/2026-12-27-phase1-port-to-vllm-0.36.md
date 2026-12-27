# Phase 1: Port to vLLM 0.36 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the plugin (PoC and pipeline) run on stock vLLM 0.36.0 with correct outputs and the speedups Phase 0 measured on 0.31.0.

**Architecture:** The algorithm (planner, CPU kernel, attention split) does not change. Every patch of a vLLM internal moves into a new `fastdecode/compat/` package behind a version check and is rewritten for 0.36's interfaces. All CPU-side work is done and tested on the Mac against the real vLLM 0.36.0 source. AWS is needed only for the last two tasks.

**Tech Stack:** Python 3.12, vLLM 0.36.0, torch 2.14.0, C++20 with OpenMP, pytest, bash; AWS g6.16xlarge for GPU runs.

**Spec:** `docs/superpowers/specs/2026-12-04-vllm-fastdecode-plugin-design.md`. Read §4, §6 and §9 (Phase 1). Task 1 corrects the places where the spec is out of date; the table below says how.

## What differs from the spec

These were checked against the v0.36.0 source, and by running the existing tests against it.

| Spec says | This plan | Why |
|---|---|---|
| Target 0.34.x | Target 0.36.x | 0.36.0 came out on 2026-12-25. Every internal we patch is in both, so porting to 0.34 first would mean porting twice. |
| The capacity-check functions are gone | They moved to `vllm/v1/core/kv_cache_planning.py` | Same patch, new module and signature. |
| Register a backend named `FASTDECODE` | Keep `CUSTOM` | A backend name added at run time cannot be unpickled in vLLM's spawned processes. `CUSTOM` can. |
| Port five pipeline patches | Port four | 0.36 builds the forward contexts correctly on one GPU, so that patch is no longer needed. |
| (not mentioned) | Compile the kernel as C++20 | torch 2.14 headers reject C++17, so the kernel does not build at all without this. |

## Global Constraints

- `vllm>=0.36.0,<0.37`; `requires-python = ">=3.11,<3.15"`; torch comes from vLLM (2.14.0).
- The plugin refuses to start on an untested vLLM minor version unless `FASTDECODE_ALLOW_UNTESTED_VLLM=1`.
- Every patch of a vLLM internal lives in `fastdecode/compat/`, is applied only when FastDecode is enabled, and has a header comment with: why it exists; the upstream file and function, at commit `770a0d5eab903ce8c34f7fd24334cb190dabae94` (v0.36.0); when it can be removed.
- The PoC's environment variables keep their names. The backend stays `--attention-backend CUSTOM`.
- No algorithm changes. Conditional splitting, chunked prefill and prefix caching are Phase 2.
- No support for 0.31 after this. `master` stays as the 0.31 reference until this branch is merged.
- Docs call the three systems **Stock vLLM**, **PoC** and **PoC + pipeline**, not the script arm names.
- AWS: us-east-2, g6.16xlarge, no auto-shutdown timer (owner's decision). Run `infra/aws/ec2.sh stop` as soon as the runs finish. Check `aws sts get-caller-identity` before starting a long run, because an expired login prevents the stop.
- Commit locally per task. Push only when the owner says so.

## Review Focus

1. **KV block size 64.** It is the new default (it was 16), so it is what users will get. Outputs must be correct at 64, not only at the 16 the PoC was tested with. (Tasks 3 and 7)
2. **A model with a non-standard cache** (sliding window, sink, MLA, several groups). It must be refused at startup with a message naming the cache type, never served with wrong attention. (Task 2)
3. **The user leaves the extensible KV cache on**, which is the default on CUDA. The GPU block count must be final before the CPU tier is placed behind it. (Task 3)
4. **An untested vLLM version, with the plugin installed but not enabled.** vLLM must start normally; only an enabled FastDecode refuses. (Task 3)
5. **One micro-batch fails.** The step must raise the original error, not hang. Upstream still hangs. (Task 4)

## File Structure

| File | Responsibility |
|---|---|
| `infra/dev/mac_env.sh` (new) | Builds `.dev/` (git-ignored): vLLM 0.36.0 source, a venv, and `.dev/test.sh`, which runs pytest against them |
| `fastdecode/compat/__init__.py` (new) | `check_vllm_version` |
| `fastdecode/compat/engine_core.py` (from `patches.py`) | Scheduler sees G + C blocks; GPU-first free queue; capacity check; extensible cache off |
| `fastdecode/compat/ubatch.py` (from `sr.py`) | `apply_worker_patches`: the four pipeline patches and the per-step counters |
| `fastdecode/sr.py` | Pipeline logic only: split choice, hand-off, CPU worker thread |
| `fastdecode/config.py` | Environment, tier sizing, model validation, for 0.36's cache groups |

---

### Task 1: Local test environment, packaging, kernel build

**Files:**
- Create: `infra/dev/mac_env.sh`, `tests/test_packaging.py`
- Modify: `fastdecode/cpu_ops.py:31`, `fastdecode/backend.py:23`, `pyproject.toml`, `Dockerfile`, `infra/aws/bootstrap.sh`, `infra/aws/ec2.sh` (`cmd_sync`), `.gitignore`, the spec

**Interfaces:**
- Produces: `.dev/test.sh <pytest args>`, used by every later task. It sets `PYTHONPATH=.dev/vllm:.:tests` and gives each invocation its own `TORCH_EXTENSIONS_DIR` keyed by the first test file, so files can run in parallel.

- [ ] **Step 1: Write `infra/dev/mac_env.sh`** (idempotent, `set -euo pipefail`). It must:
  - shallow-clone `https://github.com/vllm-project/vllm.git` at tag `v0.36.0` into `.dev/vllm`;
  - create `.dev/venv` with Python 3.12 and install `torch==2.14.0`, `.dev/vllm/requirements/common.txt`, `ninja`, `pytest`, `scipy`. vLLM itself is not installed;
  - write `.dev/vllm/vllm/_version.py` with `__version__ = "0.36.0"` and `__version_tuple__ = (0, 36, 0)`. A bare checkout reports `dev`, which Task 3's version check refuses;
  - on macOS, make `.dev/test.sh` export `CXX=/opt/homebrew/opt/llvm/bin/clang++`, `CPATH=/opt/homebrew/opt/libomp/include` and `LIBRARY_PATH=/opt/homebrew/opt/libomp/lib`, because Apple clang has no OpenMP. Exit with the `brew install llvm libomp` hint if they are missing.

  Add `.dev/` to `.gitignore` and to `ec2.sh sync`'s excludes, or it is copied to the instance.

- [ ] **Step 2: Run it, then see the kernel fail**

Run: `bash infra/dev/mac_env.sh && .dev/test.sh tests/test_cpu_kernel.py -q`
Expected: 32 failed, 1 passed, with `C++20 or later compatible compiler is required to use PyTorch`.

- [ ] **Step 3: Write `tests/test_packaging.py`**

```python
def test_pins_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == ["vllm>=0.36.0,<0.37"]
    assert project["requires-python"] == ">=3.11,<3.15"
    assert "FROM vllm/vllm-openai:v0.36.0" in (ROOT / "Dockerfile").read_text()
    assert "vllm==0.36.0" in (ROOT / "infra/aws/bootstrap.sh").read_text()

def test_all_subpackages_are_shipped():
    listed = set(PYPROJECT["tool"]["setuptools"]["packages"])
    found = {".".join(p.parent.relative_to(ROOT).parts)
             for p in (ROOT / "fastdecode").rglob("__init__.py")}
    assert listed == found
```

Run: `.dev/test.sh tests/test_packaging.py -q`. Expected: `test_pins_agree` fails.

- [ ] **Step 4: Fix them.** `-std=c++20` in `cpu_ops.py`; import `is_quantized_kv_cache` from `vllm.v1.kv_cache_interface`; update the pins and the 0.31.0 comments in the three files Step 3 names.

- [ ] **Step 5: Run**

Run: `.dev/test.sh tests/test_cpu_kernel.py -q; .dev/test.sh tests/test_packaging.py -q; .dev/test.sh tests/test_plan_and_forward.py -q`
Expected: 33 passed; 2 passed; 3 failed and 16 passed. The three are `test_engine_core_patch`, `test_ensure_store_matches_engine_side` and `test_capacity_check_counts_cpu_tier`, which Tasks 2 and 3 fix.

- [ ] **Step 6: Update the spec to v6** with the five rows of "What differs from the spec": §1 success item 1, G1, §4 (table and first paragraph), §5, §6.1, §6.4 example, §9 Phase 1, §11, §12. Leave the history of what Phase 0 ran on unchanged.

- [ ] **Step 7: Commit** `build: target vLLM 0.36, compile the kernel as C++20, add a local test environment`

### Task 2: Cache groups and model validation

**Files:**
- Modify: `fastdecode/config.py`
- Test: `tests/test_config.py` (new), `tests/test_plan_and_forward.py:330` (`test_ensure_store_matches_engine_side`)

**Interfaces:**
- Produces:
  - `config.kv_bytes_per_block(kv_cache_config) -> int`, the sum of `group.page_size_bytes`;
  - `config.validate_kv_cache_config(kv_cache_config) -> None`, engine side: one group, `manager_cls is FullAttentionManager`, every layer's spec valid;
  - `config.validate_spec(spec) -> None`, worker side: `type(spec) is AttentionSpec`, no KV quantization, `head_size_v == head_size`, `tokens_per_state == 1`, `page_size_padded is None`.
- Test helper in `tests/test_config.py`, reused by Task 3: `full_attention_group(n_layers=32, block_size=16, num_kv_heads=32, head_size=128) -> KVCacheGroup`, built with `KVCacheGroup.from_layers({f"l{i}": KVCacheLayerConfig(FullAttentionManager.config(), AttentionSpec(...))})`.

The checks use exact types because `RSWAManager`, `SinkFullAttentionManager` and `HiSparseHostManager` all subclass `FullAttentionManager`, and `MLAAttentionSpec` subclasses `AttentionSpec`.

- [ ] **Step 1: Write the failing tests**

```python
def test_bytes_per_block():
    # K+V, heads, tokens, dim, fp16, layers
    assert config.kv_bytes_per_block(cfg(full_attention_group())) == 2 * 32 * 16 * 128 * 2 * 32

def test_accepts_full_attention():
    config.validate_kv_cache_config(cfg(full_attention_group()))

@pytest.mark.parametrize("group,match", [
    (sliding_window_group(), "SlidingWindowManager"),
    (sink_group(), "SinkFullAttentionManager"),
    (mla_group(), "MLAAttentionSpec"),
    (quantized_group(), "quantized"),
])
def test_refuses_other_caches(group, match):
    with pytest.raises(NotImplementedError, match=match):
        config.validate_kv_cache_config(cfg(group))

def test_refuses_two_groups():
    with pytest.raises(NotImplementedError, match="single KV cache group"):
        config.validate_kv_cache_config(cfg(full_attention_group(), full_attention_group()))
```

`cfg(*groups)` returns `KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=list(groups))`. In `test_ensure_store_matches_engine_side`, replace `FullAttentionSpec` with `AttentionSpec`; its assertions stay.

- [ ] **Step 2: Run.** `.dev/test.sh tests/test_config.py -q`. Expected: all fail, on `kv_cache_spec` or on importing `FullAttentionSpec`.
- [ ] **Step 3: Implement** the three functions as specified under Interfaces.
- [ ] **Step 4: Run.** `.dev/test.sh tests/test_config.py -q; .dev/test.sh tests/test_plan_and_forward.py -q`. Expected: all pass; 2 failed (engine core, capacity check).
- [ ] **Step 5: Commit** `feat: size and validate the KV cache with vLLM 0.36's groups`

### Task 3: `compat/`: version check and engine-core patches

**Files:**
- Create: `fastdecode/compat/__init__.py`; `fastdecode/compat/engine_core.py` (`git mv fastdecode/patches.py`)
- Modify: `fastdecode/__init__.py`, `fastdecode/backend.py`, `pyproject.toml` (packages)
- Test: `tests/test_compat.py` (new); move the three patch tests there from `tests/test_plan_and_forward.py` (engine core, block pool order, capacity check)

**Interfaces:**
- Consumes: Task 2's `config` functions and `full_attention_group`.
- Produces: `compat.TESTED_VLLM = "0.36"`; `compat.check_vllm_version(version: str) -> None` (raises `RuntimeError`); `compat.engine_core.apply_engine_core_patch() -> None`. Patched functions carry `_fastdecode_patched = True`, as today.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("v", ["0.36.0", "0.36.2", "0.36.0+cu130", "0.36.1rc1"])
def test_tested_versions_start(v):
    compat.check_vllm_version(v)

@pytest.mark.parametrize("v", ["0.31.0", "0.35.0", "0.37.0", "1.36.0", "dev"])
def test_untested_versions_are_refused(v, monkeypatch):
    with pytest.raises(RuntimeError, match="FASTDECODE_ALLOW_UNTESTED_VLLM"):
        compat.check_vllm_version(v)
    monkeypatch.setenv("FASTDECODE_ALLOW_UNTESTED_VLLM", "1")
    compat.check_vllm_version(v)  # warns instead
```

Plus these, each named for its behavior:
  - `test_version_is_checked_only_when_enabled`: with `vllm.__version__` patched to `"0.37.0"`, `fastdecode.register()` succeeds without `FASTDECODE_CPU_KV_GB` and raises with it.
  - `test_engine_core_patch`: the existing assertions with 0.36 objects. Its mock `self` now needs `model_executor`.
  - `test_extensible_cache_is_turned_off_first`: with `cache_config.enable_extensible_kv_cache=True`, the executor's `disable_extensible_kv_cache` is called once, *before* the original `_initialize_kv_caches`. With `False` it is not called.
  - `test_capacity_check_counts_cpu_tier`: patch `kv_cache_planning._max_memory_usage_bytes_from_groups` to return 128 blocks' worth and `_pool_bytes_per_block` to return `group.page_size_bytes`. With memory for 32 blocks, `_check_enough_kv_cache_memory(None, vc, groups, memory)` raises; after the patch with `FASTDECODE_CPU_KV_GB=2` (256 blocks) it passes; with `FASTDECODE_CPU_BLOCKS=16` it still raises.
  - `test_backend_writes_kv_inside_forward`: `FastDecodeBackend.supports_kv_cache_update_bypass is False` and `forward_includes_kv_cache_update is True`.
  - In `test_plan_and_forward.py`, run the split-forward test at block sizes 16 and 64 (`BS` becomes a parameter of `_scenario`).

- [ ] **Step 2: Run.** `.dev/test.sh tests/test_compat.py -q`. Expected: import error for `fastdecode.compat`.
- [ ] **Step 3: Implement.**
  - `register()` registers `CUSTOM` always, and calls `check_vllm_version(vllm.__version__)` and then `apply_engine_core_patch()` only if `config.enabled()`. An exception from `register()` stops vLLM, which is what we want.
  - The capacity patch replaces `vllm.v1.core.kv_cache_planning._check_enough_kv_cache_memory(builder, vllm_config, kv_cache_groups, available_memory, after_warmup=False)` and adds `config._resolve(per_block) * per_block` to `available_memory`, where `per_block = kv_cache_planning._pool_bytes_per_block(vllm_config, kv_cache_groups)`. Drop the `try/except`: on a pinned version a failure here is a bug, not something to hide.
  - In `_initialize_kv_caches`, turn the extensible cache off before calling the original, with the reason `"FastDecode places its CPU blocks after a fixed number of GPU blocks"`. Read the block size from `kv_cache_groups[0].block_size`.
  - Remove the `use_v2_model_runner` check.
  - Set `supports_kv_cache_update_bypass = False` on `FastDecodeBackend`.
  - Give each patch its header comment.
- [ ] **Step 4: Run.** `.dev/test.sh tests/test_compat.py -q; .dev/test.sh tests/test_plan_and_forward.py -q; .dev/test.sh tests/test_packaging.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat: move engine-core patches to compat/ and port them to vLLM 0.36`

### Task 4: Port the pipeline

**Files:**
- Create: `fastdecode/compat/ubatch.py` (`apply_worker_patches` from `fastdecode/sr.py`)
- Modify: `fastdecode/sr.py`, `fastdecode/backend.py:139`
- Test: `tests/test_sr.py`

**Interfaces:**
- Produces: `compat.ubatch.apply_worker_patches() -> None`. Per-step state (`_SPLIT`, `_STEPS`, `_STEP_CPU_BLOCKS`) stays in `sr`, and `compat.ubatch` sets it as `sr._SPLIT = …`.

- [ ] **Step 1: Update the test mocks to 0.36.** Add `dbo_schedule="dispatch-combine-overlap"` and `data_parallel_size=1` to `_step`'s config mock, and give the `UBatchRunner` mock the same `parallel_config`. Drop `_make_forward_contexts` from the `patched` fixture and call `compat.ubatch.apply_worker_patches()`. Then add:

```python
def test_slices_accept_the_uniform_token_count(patched):
    _step(tables_with_cpu_blocks([0, 0, 0, 0, 4, 4]), range(6))
    batch = _batch(6)
    s = uu.create_ubatch_slices(batch, 2, 1)
    assert [x.request_slice for x in s] == [slice(0, 5), slice(5, 6)]

def test_runner_is_built_on_one_gpu(patched, monkeypatch):
    monkeypatch.setattr(uu, "UBatchRunner", lambda *a: "runner")
    assert mr.maybe_build_ubatch_runner(vc(use_ubatching=True), *[None] * 5) == "runner"
    assert mr.maybe_build_ubatch_runner(vc(use_ubatching=False), *[None] * 5) is None

def test_only_the_patches_still_needed(patched):
    assert not hasattr(uu.UBatchRunner._make_forward_contexts, "__wrapped__")
```

- [ ] **Step 2: Run.** `.dev/test.sh tests/test_sr.py -q`. Expected: the collection fails on `compat.ubatch`.
- [ ] **Step 3: Implement.** Move the function; delete the `_make_forward_contexts` patch; give `create_ubatch_slices` the signature `(input_batch, num_ubatches, uniform_token_count=None)` and pass the third argument through to the original; pass unknown keyword arguments of `dispatch_cg_and_sync_dp` through unchanged (`dp_sync_state`, `allow_skip_drafts`). Update the `sr.py` docstring: no V2 variable, four patches, no longer "spike".
- [ ] **Step 4: Run.** `.dev/test.sh tests/test_sr.py -q`. Expected: all pass, including the 13 failure-propagation and overlap cases, with no "micro-batches deadlocked".
- [ ] **Step 5: Run every test file, in parallel.** `for f in tests/test_*.py; do .dev/test.sh $f -q & done; wait`. Expected: no failures.
- [ ] **Step 6: Commit** `feat: port the pipeline to vLLM 0.36`

### Task 5: Scripts and README

**Files:**
- Modify: `scripts/common.py`, `scripts/sr_spike.sh` (rename to `scripts/run_pipeline.sh`), `README.md`
- Test: `tests/test_arms.py` (new)

**Interfaces:**
- Produces: `--block-size` (default 16) on `bench.py` and `check_correctness.py`, passed as the engine's `block_size`. Recorded in the output's `config`, as every argument already is.

- [ ] **Step 1: Write the failing tests**

```python
def test_block_size_reaches_every_arm():
    for arm in common.ARMS:
        assert common.engine_kwargs(parse(["--block-size", "64"]), arm)["block_size"] == 64
        assert common.engine_kwargs(parse([]), arm)["block_size"] == 16  # as in Phase 0

def test_no_arm_sets_removed_variables():
    assert not any("VLLM_USE_V2_MODEL_RUNNER" in a["env"] for a in common.ARMS.values())
```

- [ ] **Step 2: Run** `.dev/test.sh tests/test_arms.py -q`. Expected: 2 failed.
- [ ] **Step 3: Implement**, then update the README (in Chinese, as it is now): version, Python and driver requirements, the V2 variable removed, the pipeline's settings, `FASTDECODE_ALLOW_UNTESTED_VLLM`, and how to run the tests on a Mac.
- [ ] **Step 4: Run** `.dev/test.sh tests/test_arms.py -q; bash -n scripts/run_pipeline.sh; grep -rn "0\.31\|V2_MODEL_RUNNER\|sr_spike" README.md scripts fastdecode Dockerfile pyproject.toml infra/aws/bootstrap.sh`. Expected: 2 passed; no syntax errors; no matches.
- [ ] **Step 5: Commit** `docs, scripts: vLLM 0.36 usage and a block-size option`

### Task 6: GPU smoke test (AWS)

**Files:** none expected. A bug found here gets a failing test on the Mac first, then the fix.

- [ ] **Step 1: Start and sync.** `infra/aws/ec2.sh start`, then sync this tree to a new directory, `~/fd-036`. Leave `~/fd-sr` alone: it is the working 0.31 environment and Task 8's control.
- [ ] **Step 2: Bootstrap.** `infra/aws/ec2.sh run boot "bash ~/fd-tools/infra/aws/bootstrap.sh ~/fd-036"`. Expected: `vllm 0.36.0`, `torch 2.14.0`, `cuda True`, and every test passes. This is the first run on real AVX2 code. If the driver is too old for the wheel, the script says so.
- [ ] **Step 3: Self-test with the real CUDA kernels.** `python scripts/gpu_selftest.py --block-size 16` and `--block-size 64`, then both again with `--kv-heads 8` (GQA). Expected: PASS four times.
- [ ] **Step 4: Pipeline smoke.** `check_correctness.py --task tokens --ref baseline_eager --arms fastdecode_sr --limit 64 --max-tokens 128 --gpu-kv-gib 0.25 --cpu-kv-gib 8 --cpu-threads 30`, under `timeout 1800`. Expected: 0 FAIL, and the log shows `micro-batch runner enabled` and a non-zero count of micro-batched steps.
- [ ] **Step 5: Default settings.** One short vicuna run through `LLM(...)` without `kv_cache_memory_bytes` or `block_size`. Expected: the log says the extensible KV cache was disabled for FastDecode, the block size is 64, and the text is sensible. The benchmarks never exercise this path.

### Task 7: Token parity (AWS)

- [ ] **Step 1: Run** `check_correctness.py --task tokens --ref baseline_eager --arms baseline_alt,fastdecode_eager,fastdecode_sr --limit 128 --max-tokens 256 --gpu-kv-gib 0.25 --cpu-kv-gib 8 --cpu-threads 30` for `lmsys/vicuna-7b-v1.5` and `Qwen/Qwen3-8B`, each at `--block-size 16` and `64`. Four runs.
- [ ] **Step 2: Run the CUDA-graph path**, `--ref baseline --arms fastdecode`, on vicuna at block size 64.

Expected in every run: 0 FAIL, and an exact-match count close to the noise floor (`baseline_alt`). A FAIL blocks Task 8; rerun with `FASTDECODE_VERIFY=1` to find the layer.

### Task 8: Benchmark, compare, report

**Files:**
- Create: `infra/aws/phase1_queue.sh` (reuses the `stage`/`bench` functions of `phase0_queue.sh`), `docs/phase1-results.md`, `results/final/phase1/`
- Modify: the spec (§2 numbers, status line)

- [ ] **Step 1: Run the queue.** Phase 0 settings: 4 sessions per arm, 1 run each, block size 16, 128 prompts, 256 in / 512 out, 30 threads, 32 GiB CPU KV.

| Run | Tree | Model | GPU KV | Arms |
|---|---|---|---|---|
| `tiered` | `fd-036` | vicuna-7b | 1 GiB | stock, PoC, PoC + pipeline |
| `natural` | `fd-036` | Qwen3-8B | 5 GiB | stock, PoC, PoC + pipeline |
| `natural-64` | `fd-036` | Qwen3-8B | 5 GiB | the same, at block size 64 |
| `control-031` | `fd-sr` | Qwen3-8B | 5 GiB | the same, on 0.31.0 |

`control-031` separates a vLLM change from a different cloud host: the instance may land on other hardware after its stop.

- [ ] **Step 2: Pull results and stop the instance.** `infra/aws/ec2.sh stop`, then confirm `stopped` with `ec2.sh status`.
- [ ] **Step 3: Compare with Phase 0.** The numbers to match, as speedup over Stock vLLM:

| Run | PoC | PoC + pipeline |
|---|---|---|
| vicuna, 1 GiB | 4.52× (4.25–4.79) | 5.74× |
| Qwen3-8B, 5 GiB | 1.63× | 1.30× |

A speedup within 10% of Phase 0 counts as matching. Anything outside must be explained in the report with evidence: from `control-031`, or from Stock vLLM itself having become faster (compare its absolute tok/s). An unexplained drop is a bug, and Phase 1 is not done.

- [ ] **Step 4: Write `docs/phase1-results.md`:** what changed, the parity table, the speed table next to Phase 0's, block size 16 against 64, and known limits.
- [ ] **Step 5: Commit** `docs: Phase 1 results on vLLM 0.36`

---

## Done when

- All unit tests pass on the Mac and on the instance.
- The GPU self-test passes and token parity has 0 FAIL, at block sizes 16 and 64.
- Speedups match Phase 0 within 10%, or the difference is explained.
- The instance is stopped.
