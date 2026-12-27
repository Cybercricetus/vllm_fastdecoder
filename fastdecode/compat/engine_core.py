"""The engine-core patches: the scheduler sees G + C KV blocks.

EngineCore._initialize_kv_caches profiles GPU memory, initializes the workers'
GPU KV cache with G blocks, and returns the KVCacheConfig the scheduler is
built from. We return a copy with num_blocks = G + C, so the unmodified
scheduler / KV cache manager hand out block ids in [0, G + C); ids >= G are
served from the CPU store by the attention backend.
"""

from __future__ import annotations

import copy
import functools
import logging

from fastdecode import config, verify

logger = logging.getLogger("fastdecode")

# Number of GPU blocks, set in the engine-core process once known.
_GPU_BLOCKS: int | None = None


# Patch: GPU-first free queue.
# Why: vLLM recycles freed blocks first, so a freed CPU block would be handed
#   out while GPU blocks are idle.
# Upstream: vllm/v1/core/kv_cache_utils.py, FreeKVCacheBlockQueue.prepend_n,
#   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
# Remove when: vLLM can allocate by memory tier (a CPU tier it manages itself).
def _apply_gpu_first_free_queue() -> None:
    """Keep every free GPU block ahead of every free CPU block.

    With prefix caching off, BlockPool.free_blocks() prepends freed blocks
    (LIFO) and get_new_blocks() pops from the front, so a just-freed CPU block
    would be handed out before an idle GPU block. Prepending only GPU blocks and
    appending CPU blocks preserves the "GPU ids first" invariant the free queue
    starts with (it is built in id order), so CPU blocks are used only when the
    GPU tier is full.
    """
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    orig = FreeKVCacheBlockQueue.prepend_n
    if getattr(orig, "_fastdecode_patched", False):
        return

    @functools.wraps(orig)
    def prepend_n(self, blocks):
        g = _GPU_BLOCKS
        if g is None or not blocks:
            return orig(self, blocks)
        gpu = [b for b in blocks if b.block_id < g]
        cpu = [b for b in blocks if b.block_id >= g]
        orig(self, gpu)
        self.append_n(cpu)

    prepend_n._fastdecode_patched = True  # type: ignore[attr-defined]
    FreeKVCacheBlockQueue.prepend_n = prepend_n


# Patch: capacity check.
# Why: vLLM refuses to start unless the *GPU* KV cache can hold one
#   max_model_len request. With a CPU tier a request may span both tiers, so
#   the CPU blocks count in that admission check too.
# Upstream: vllm/v1/core/kv_cache_planning.py, _check_enough_kv_cache_memory,
#   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
# Remove when: vLLM's sizing knows about a CPU tier for the KV cache.
def _apply_capacity_check_patch() -> None:
    from vllm.v1.core import kv_cache_planning

    orig = kv_cache_planning._check_enough_kv_cache_memory
    if getattr(orig, "_fastdecode_patched", False):
        return

    @functools.wraps(orig)
    def check(builder, vllm_config, kv_cache_groups, available_memory, after_warmup=False):
        # With no GPU memory for KV, vLLM's own refusal must still fire.
        if available_memory > 0:
            per_block = kv_cache_planning._pool_bytes_per_block(vllm_config, kv_cache_groups)
            available_memory += config._resolve(per_block) * per_block
        return orig(builder, vllm_config, kv_cache_groups, available_memory, after_warmup)

    check._fastdecode_patched = True  # type: ignore[attr-defined]
    kv_cache_planning._check_enough_kv_cache_memory = check


def _check_attention_backend(attention_config) -> None:
    """Only our backend may see block ids >= G: any other one would use them to
    index the GPU cache, which has G blocks."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    backend, per_kind = attention_config.backend, attention_config.backend_per_kind
    if backend is AttentionBackendEnum.CUSTOM and not per_kind:
        return
    found = "None (automatic selection)" if backend is None else backend.name
    if per_kind:
        overrides = ", ".join(f"{kind}={b.name}" for kind, b in per_kind.items())
        found += f" with backend_per_kind {overrides}"
    raise ValueError(
        "FastDecode prototype requires: --attention-backend CUSTOM without "
        f"backend_per_kind overrides. Found: {found}."
    )


# Patch: G + C blocks for the scheduler, with a fixed G.
# Why: the workers allocate G GPU blocks; the scheduler has to be told G + C.
#   C is added to a copy of the config, so G must be final by then: the
#   extensible KV cache, which sizes the GPU cache after warmup, is turned off.
# Upstream: vllm/v1/engine/core.py, EngineCore._initialize_kv_caches,
#   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
# Remove when: vLLM lets a plugin add KV blocks outside the GPU cache.
def apply_engine_core_patch() -> None:
    from vllm.v1.engine.core import EngineCore

    _apply_capacity_check_patch()
    orig = EngineCore._initialize_kv_caches
    if getattr(orig, "_fastdecode_patched", False):
        return

    @functools.wraps(orig)
    def _initialize_kv_caches(self, vllm_config):
        if config.enabled():
            _check_attention_backend(vllm_config.attention_config)
        if vllm_config.cache_config.enable_extensible_kv_cache:
            self.model_executor.disable_extensible_kv_cache(
                "FastDecode places its CPU blocks after a fixed number of GPU blocks"
            )
        kv_cfg = orig(self, vllm_config)
        num_cpu = config.resolve_num_cpu_blocks(kv_cfg)
        if num_cpu <= 0:
            return kv_cfg
        config.validate_kv_cache_config(kv_cfg)
        sched = vllm_config.scheduler_config
        cache = vllm_config.cache_config
        problems = []
        if cache.enable_prefix_caching:
            problems.append("enable_prefix_caching=False (--no-enable-prefix-caching)")
        if sched.enable_chunked_prefill:
            problems.append("enable_chunked_prefill=False (--no-enable-chunked-prefill)")
        if vllm_config.speculative_config is not None:
            problems.append("no speculative decoding")
        if vllm_config.parallel_config.world_size > 1:
            problems.append("tensor/pipeline parallel size 1")
        if config.sr_enabled():
            if not vllm_config.parallel_config.enable_dbo:
                problems.append("enable_dbo=True (FASTDECODE_SR=1)")
            if not vllm_config.model_config.enforce_eager:
                # micro-batched steps hand off mid-layer; never capture them
                problems.append("enforce_eager=True (FASTDECODE_SR=1)")
            if verify.enabled():
                # the verifier assumes one batch per step and is skipped in
                # split steps, so its write table would go stale
                problems.append("FASTDECODE_VERIFY unset (FASTDECODE_SR=1)")
            if vllm_config.model_config.is_moe:
                # vLLM asserts supports_dbo() in the first split step
                problems.append("no mixture-of-experts model (FASTDECODE_SR=1)")
        if problems:
            raise ValueError(
                "FastDecode prototype requires: " + "; ".join(problems)
                + ". (A request extended by >1 token while part of its KV is on "
                "the CPU is not implemented.)"
            )
        global _GPU_BLOCKS
        _GPU_BLOCKS = kv_cfg.num_blocks
        _apply_gpu_first_free_queue()
        new_cfg = copy.copy(kv_cfg)
        new_cfg.num_blocks = kv_cfg.num_blocks + num_cpu
        bs = kv_cfg.kv_cache_groups[0].block_size
        logger.warning(
            "FastDecode: scheduler KV capacity %d GPU + %d CPU blocks = %d tokens "
            "(GPU-only would be %d tokens)",
            kv_cfg.num_blocks, num_cpu, new_cfg.num_blocks * bs, kv_cfg.num_blocks * bs,
        )
        return new_cfg

    _initialize_kv_caches._fastdecode_patched = True  # type: ignore[attr-defined]
    EngineCore._initialize_kv_caches = _initialize_kv_caches
