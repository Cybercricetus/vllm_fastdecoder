"""Block sizing and model validation against vLLM's KV cache groups. Accepting a
model the CPU tier cannot handle means silently wrong attention.

    python -m pytest tests/test_config.py -q
"""

from __future__ import annotations

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVQuantMode,
    MLAAttentionSpec,
)

from fastdecode import config


def full_attention_group(n_layers=32, block_size=16, num_kv_heads=32, head_size=128,
                         *, manager_config=None, spec_cls=AttentionSpec,
                         dtype=torch.float16, **spec_kwargs) -> KVCacheGroup:
    manager_config = manager_config or FullAttentionManager.config()
    spec = spec_cls(block_size=block_size, num_kv_heads=num_kv_heads,
                    head_size=head_size, dtype=dtype, **spec_kwargs)
    return KVCacheGroup.from_layers(
        {f"l{i}": KVCacheLayerConfig(manager_config, spec) for i in range(n_layers)}
    )


def sliding_window_group():
    return full_attention_group(manager_config=SlidingWindowManager.config(sliding_window=64))


def sink_group():
    return full_attention_group(manager_config=SinkFullAttentionManager.config(sink_len=4))


def mla_group():
    return full_attention_group(spec_cls=MLAAttentionSpec)


def quantized_group():
    return full_attention_group(dtype=torch.uint8, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)


def cfg(*groups):
    return KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=list(groups))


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
    (full_attention_group(head_size_v=64), "head_size_v"),
    (full_attention_group(tokens_per_state=4), "tokens_per_state"),
    (full_attention_group(page_size_padded=1 << 20), "padded"),
    (full_attention_group(num_head_slots=2), "packed"),
    (full_attention_group(state_content_bytes=512), "packed"),
])
def test_refuses_other_caches(group, match):
    with pytest.raises(NotImplementedError, match=match):
        config.validate_kv_cache_config(cfg(group))


def test_refuses_bad_spec_in_any_layer():
    group = full_attention_group()
    group.kv_cache_specs["l31"] = quantized_group().kv_cache_specs["l31"]
    with pytest.raises(NotImplementedError, match="quantized"):
        config.validate_kv_cache_config(cfg(group))


def test_refuses_mixed_layers():
    group = full_attention_group()
    group.kv_cache_specs["l31"] = full_attention_group(num_kv_heads=16).kv_cache_specs["l31"]
    with pytest.raises(NotImplementedError, match="same KV layout"):
        config.validate_kv_cache_config(cfg(group))


def test_refuses_several_groups_and_names_them():
    groups = full_attention_group(), sliding_window_group()
    with pytest.raises(NotImplementedError, match="single KV cache group, got 2 "
                                                  r"\(FullAttentionManager, SlidingWindowManager\)"):
        config.validate_kv_cache_config(cfg(*groups))


@pytest.mark.parametrize("blocks,gb,expected", [
    (None, None, False),
    ("4", None, True),
    (None, "2", True),
    ("0", None, False),
    (None, "0", False),
    ("-1", None, False),
    (None, "-1", False),
    ("0", "2", False),   # FASTDECODE_CPU_BLOCKS wins, as when sizing
    ("4", "0", True),
    ("", "2", True),
])
def test_enabled_only_with_a_cpu_tier(monkeypatch, blocks, gb, expected):
    for name, value in [(config.ENV_CPU_BLOCKS, blocks), (config.ENV_CPU_KV_GB, gb)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert config.enabled() is expected
