"""The vLLM version check and the engine-core patches (fastdecode/compat/).

    python -m pytest tests/test_compat.py -q
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import vllm
from vllm.config import AttentionConfig, ModelConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
from vllm.v1.engine.core import EngineCore

import fastdecode
from fastdecode import backend, compat, config
from fastdecode.compat import engine_core
from test_config import cfg, full_attention_group


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Start without FastDecode settings; undo every patch a test applies."""
    for name in (config.ENV_CPU_BLOCKS, config.ENV_CPU_KV_GB, config.ENV_SR,
                 "FASTDECODE_ALLOW_UNTESTED_VLLM", "FASTDECODE_VERIFY"):
        monkeypatch.delenv(name, raising=False)
    for obj, name in [
        (EngineCore, "_initialize_kv_caches"), (FreeKVCacheBlockQueue, "prepend_n"),
        (kv_cache_planning, "_check_enough_kv_cache_memory"), (engine_core, "_GPU_BLOCKS"),
    ]:
        monkeypatch.setattr(obj, name, getattr(obj, name))


def _model_config(num_experts=0):
    """A real ModelConfig, so that is_moe is vLLM's own property."""
    mc = ModelConfig.__new__(ModelConfig)
    mc.model_arch_config = SimpleNamespace(num_experts=num_experts)
    mc.enforce_eager = True
    return mc


def _engine_vllm_config(extensible=False, num_experts=0, **attention):
    return SimpleNamespace(
        attention_config=AttentionConfig(**({"backend": "CUSTOM"} | attention)),
        model_config=_model_config(num_experts),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False,
                                     enable_extensible_kv_cache=extensible),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=1, enable_dbo=True),
    )


# ----------------------------------------------------------------------------
# Version check
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("v", ["0.36.0", "0.36.2", "0.36.0+cu130", "0.36.1rc1"])
def test_tested_versions_start(v):
    compat.check_vllm_version(v)


@pytest.mark.parametrize("v", ["0.31.0", "0.35.0", "0.37.0", "1.36.0", "dev"])
def test_untested_versions_are_refused(v, monkeypatch):
    with pytest.raises(RuntimeError, match="FASTDECODE_ALLOW_UNTESTED_VLLM"):
        compat.check_vllm_version(v)
    monkeypatch.setenv("FASTDECODE_ALLOW_UNTESTED_VLLM", "1")
    compat.check_vllm_version(v)  # warns instead


def test_version_is_checked_only_when_enabled(monkeypatch):
    monkeypatch.setattr(vllm, "__version__", "0.37.0")
    fastdecode.register()
    monkeypatch.setenv("FASTDECODE_CPU_KV_GB", "1")
    with pytest.raises(RuntimeError, match="0.37.0"):
        fastdecode.register()


# ----------------------------------------------------------------------------
# Engine-core patches
# ----------------------------------------------------------------------------


def test_engine_core_patch(monkeypatch):
    kv_cfg = cfg(full_attention_group())
    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", lambda self, vc: kv_cfg)
    monkeypatch.setenv("FASTDECODE_CPU_KV_GB", "2")
    engine_core.apply_engine_core_patch()
    vc = _engine_vllm_config()
    core = SimpleNamespace(model_executor=None)
    out = EngineCore._initialize_kv_caches(core, vc)
    per_block = 2 * 32 * 16 * 128 * 2 * 32  # K+V, heads, tokens, dim, fp16, layers
    assert out.num_blocks == 100 + (2 << 30) // per_block == 100 + 256
    assert kv_cfg.num_blocks == 100  # the workers' config is untouched

    vc.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix_caching"):
        EngineCore._initialize_kv_caches(core, vc)


@pytest.mark.parametrize("extensible", [True, False])
def test_extensible_cache_is_turned_off_first(monkeypatch, extensible):
    calls = []

    def init(self, vc):
        calls.append("init")
        return cfg(full_attention_group())

    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", init)
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "4")
    engine_core.apply_engine_core_patch()
    core = SimpleNamespace(model_executor=SimpleNamespace(
        disable_extensible_kv_cache=lambda reason: calls.append(reason)))
    EngineCore._initialize_kv_caches(core, _engine_vllm_config(extensible))
    reason = "FastDecode places its CPU blocks after a fixed number of GPU blocks"
    assert calls == ([reason, "init"] if extensible else ["init"])


def _patched_init(monkeypatch):
    """Install the patch over a stub of vLLM's method; returns the stub's calls."""
    calls = []

    def init(self, vc):
        calls.append("init")
        return cfg(full_attention_group())

    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", init)
    engine_core.apply_engine_core_patch()
    return calls


@pytest.mark.parametrize("attention,found", [
    (dict(backend=None), "None"),
    (dict(backend="FLASH_ATTN"), "FLASH_ATTN"),
    (dict(backend_per_kind={"full_attention": "FLASH_ATTN"}), "full_attention.*FLASH_ATTN"),
])
def test_refuses_other_attention_backends_before_profiling(monkeypatch, attention, found):
    """Stock attention would index the GPU cache with block ids >= G."""
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "4")
    calls = _patched_init(monkeypatch)
    vc = _engine_vllm_config(extensible=True, **attention)
    core = SimpleNamespace(model_executor=SimpleNamespace(
        disable_extensible_kv_cache=lambda reason: calls.append(reason)))
    with pytest.raises(ValueError, match=f"--attention-backend CUSTOM.*{found}"):
        EngineCore._initialize_kv_caches(core, vc)
    assert calls == []


def test_accepts_the_custom_backend(monkeypatch):
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "4")
    calls = _patched_init(monkeypatch)
    out = EngineCore._initialize_kv_caches(None, _engine_vllm_config())
    assert calls == ["init"] and out.num_blocks == 104


def test_any_attention_backend_without_a_cpu_tier(monkeypatch):
    calls = _patched_init(monkeypatch)
    out = EngineCore._initialize_kv_caches(None, _engine_vllm_config(backend="FLASH_ATTN"))
    assert calls == ["init"] and out.num_blocks == 100


def test_pipeline_refuses_moe(monkeypatch):
    """vLLM asserts supports_dbo() in the first split step of an MoE model."""
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "4")
    monkeypatch.setenv("FASTDECODE_SR", "1")
    _patched_init(monkeypatch)
    assert EngineCore._initialize_kv_caches(None, _engine_vllm_config()).num_blocks == 104
    with pytest.raises(ValueError, match="mixture-of-experts"):
        EngineCore._initialize_kv_caches(None, _engine_vllm_config(num_experts=8))


def test_moe_is_accepted_without_the_pipeline(monkeypatch):
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "4")
    _patched_init(monkeypatch)
    out = EngineCore._initialize_kv_caches(None, _engine_vllm_config(num_experts=8))
    assert out.num_blocks == 104


def test_block_pool_hands_out_gpu_blocks_first(monkeypatch):
    """Drive vLLM's real BlockPool through allocate/free churn: a request must
    never receive a CPU block while a GPU block is free."""
    G, C = 20, 30
    monkeypatch.setattr(engine_core, "_GPU_BLOCKS", G)
    engine_core._apply_gpu_first_free_queue()

    pool = BlockPool(num_gpu_blocks=G + C, enable_caching=False, hash_block_size=16)
    rng = random.Random(0)
    live: list[list] = []
    for _ in range(2000):
        if live and (rng.random() < 0.45 or pool.get_num_free_blocks() < 4):
            blocks = live.pop(rng.randrange(len(live)))
            pool.free_blocks(reversed(blocks))
            continue
        n = rng.randint(1, 4)
        if n > pool.get_num_free_blocks():
            continue
        free_gpu_before = sum(
            1 for b in pool.free_block_queue.get_all_free_blocks() if b.block_id < G
        )
        got = pool.get_new_blocks(n)
        n_gpu = sum(1 for b in got if b.block_id < G)
        assert n_gpu == min(n, free_gpu_before), (n, free_gpu_before, [b.block_id for b in got])
        live.append(got)


def test_capacity_check_counts_cpu_tier(monkeypatch):
    """vLLM's 'one max_model_len request must fit' check must count CPU blocks."""
    group = full_attention_group()  # 8 MiB per block
    monkeypatch.setattr(kv_cache_planning, "_max_memory_usage_bytes_from_groups",
                        lambda builder, vc, groups: 128 * group.page_size_bytes)
    monkeypatch.setattr(kv_cache_planning, "_pool_bytes_per_block",
                        lambda vc, groups: group.page_size_bytes)
    vc = SimpleNamespace(
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        model_config=SimpleNamespace(max_model_len=2048),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    gpu_mem = 32 * group.page_size_bytes

    def check(memory=gpu_mem):  # through the module global, as vLLM calls it
        kv_cache_planning._check_enough_kv_cache_memory(None, vc, [group], memory)

    with pytest.raises(ValueError):
        check()
    engine_core._apply_capacity_check_patch()
    monkeypatch.setenv("FASTDECODE_CPU_KV_GB", "2")  # +256 blocks
    check()  # passes now
    for no_memory in (0, -group.page_size_bytes):  # the CPU tier must not hide this
        with pytest.raises(ValueError, match="No available memory for the cache blocks"):
            check(no_memory)
    monkeypatch.setenv("FASTDECODE_CPU_BLOCKS", "16")  # 48 blocks in total
    with pytest.raises(ValueError):
        check()


# ----------------------------------------------------------------------------
# Backend flags vLLM reads
# ----------------------------------------------------------------------------


def test_backend_writes_kv_inside_forward():
    assert backend.FastDecodeBackend.supports_kv_cache_update_bypass is False
    assert backend.FastDecodeBackend.forward_includes_kv_cache_update is True
