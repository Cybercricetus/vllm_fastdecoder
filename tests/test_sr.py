"""CPU-only tests of the S/R pipeline (fastdecode/sr.py, fastdecode/compat/ubatch.py).

They run vLLM's real UBatchRunner threads and handoff protocol; only the CUDA
streams and the attention kernels are replaced.

    python -m pytest tests/test_sr.py -q
"""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fastdecode
from fastdecode import backend, plan, sr, state
from fastdecode.compat import ubatch as compat_ubatch
from test_plan_and_forward import BS, REQS, _cpu_mode, _impl, _scenario  # noqa: F401

import vllm.v1.worker.gpu.model_runner as mr
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu import ubatch_utils as uu
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.ubatch_utils import UBatchSlice

G = 10  # GPU blocks: ids >= G are on the CPU


@pytest.fixture
def patched(monkeypatch):
    """Apply the worker patches; every patched attribute is restored afterwards."""
    monkeypatch.setattr(mr.GPUModelRunner, "gather_batch_req_state",
                        lambda self, so, dummy_run: (None if dummy_run else so, 1))
    for obj, name in [
        (mr, "maybe_build_ubatch_runner"), (mr, "dispatch_cg_and_sync_dp"),
        (uu, "create_ubatch_slices"), (BlockTables, "append_block_ids"),
        (ubatching.UBatchContext, "__exit__"),
    ]:
        monkeypatch.setattr(obj, name, getattr(obj, name))
    monkeypatch.setattr(sr, "_STEPS", [0, 0])
    compat_ubatch.apply_worker_patches()
    state.STORE = SimpleNamespace(num_gpu_blocks=G)


def _parallel_config(**kw):
    """What vLLM resolves --enable-dbo to on one GPU."""
    return SimpleNamespace(**dict(
        use_ubatching=True, num_ubatches=2, data_parallel_size=1,
        dbo_schedule="dispatch-combine-overlap", dbo_decode_token_threshold=2) | kw)


def vc(**kw):
    return SimpleNamespace(parallel_config=_parallel_config(**kw),
                           model_config=SimpleNamespace(dtype=torch.float32))


# ----------------------------------------------------------------------------
# Which steps are split, and where
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("cpu_blocks,expected", [
    ([0, 0, 0, 0], None),        # nothing on the CPU: splitting only costs
    ([5], None),                 # one request cannot be split
    ([3, 3, 3, 3], 2),
    ([0, 0, 0, 0, 4, 4], 5),     # CPU-heavy tail: the token midpoint gives 0 | 8
    ([8, 1, 1, 1, 1, 1], 1),
    ([0, 0, 0, 7, 0, 0], 3),     # indivisible: stay near the token midpoint
])
def test_choose_split_balances_cpu_work(cpu_blocks, expected):
    assert sr.choose_split(np.array(cpu_blocks)) == expected


def _block_tables(n_rows=8):
    bt = BlockTables.__new__(BlockTables)
    bt.num_kv_cache_groups, bt.max_num_reqs = 1, n_rows
    bt.blocks_per_kv_block = [1]
    bt.num_blocks = SimpleNamespace(np=np.zeros((1, n_rows), dtype=np.int32))
    bt.block_tables = [SimpleNamespace(gpu=torch.zeros(n_rows, 64),
                                       stage_write=lambda *a: None)]
    return bt


def tables_with_cpu_blocks(cpu_blocks):
    """Row i holds one GPU block and cpu_blocks[i] CPU blocks."""
    bt = _block_tables()
    for row, n in enumerate(cpu_blocks):
        bt.append_block_ids(row, ([row, *range(G, G + n)],), overwrite=True)
    return bt


def _step(bt, rows, dummy_run=False, threshold=2, **kw):
    """gather -> dispatch, as GPUModelRunner.execute_model calls them."""
    runner = SimpleNamespace(block_tables=bt)
    batch = SimpleNamespace(idx_mapping_np=np.array(rows))
    mr.GPUModelRunner.gather_batch_req_state(runner, batch, dummy_run)
    n = len(rows)
    manager = SimpleNamespace(
        dispatch=lambda nr, nt, *a, **k: BatchExecutionDescriptor(CUDAGraphMode.NONE, nt, nr))
    pc = _parallel_config(dbo_decode_token_threshold=threshold)
    args = dict(parallel_config=pc, allow_ubatching=True, uniform_decode=True,
                allow_skip_drafts=False) | kw
    desc, _ = mr.dispatch_cg_and_sync_dp(manager, n, n, 1, 1, 0, **args)
    return desc


def _batch(n):
    return SimpleNamespace(num_scheduled_tokens=np.ones(n, dtype=np.int32), num_reqs=n,
                           num_tokens_after_padding=n, num_reqs_after_padding=n)


def _slices(n):
    return uu.create_ubatch_slices(_batch(n), 2)


def test_step_is_split_by_cpu_blocks_of_the_scheduled_rows(patched):
    bt = _block_tables()
    for row in range(4):
        bt.append_block_ids(row, ([row],), overwrite=True)  # GPU only
    bt.append_block_ids(4, ([4, G],), overwrite=True)
    bt.append_block_ids(4, ([G + 1],), overwrite=False)
    bt.append_block_ids(5, ([G + 2, G + 3],), overwrite=True)
    assert bt.num_blocks.np[0, 4] == 3  # the stock bookkeeping still runs

    assert _step(bt, [0, 1, 2, 3, 4, 5]).num_ubatches == 2
    assert _slices(6) == [UBatchSlice(slice(0, 5), slice(0, 5)),
                          UBatchSlice(slice(5, 6), slice(5, 6))]


def test_slices_accept_the_uniform_token_count(patched):
    _step(tables_with_cpu_blocks([0, 0, 0, 0, 4, 4]), range(6))
    batch = _batch(6)
    s = uu.create_ubatch_slices(batch, 2, 1)
    assert [x.request_slice for x in s] == [slice(0, 5), slice(5, 6)]


def test_step_without_cpu_work_is_not_split(patched):
    bt = _block_tables()
    for row in range(4):
        bt.append_block_ids(row, ([row],), overwrite=True)
    bt.append_block_ids(5, ([G],), overwrite=True)  # on the CPU but not scheduled
    assert _step(bt, [0, 1, 2, 3]).num_ubatches == 1


def test_reused_row_forgets_the_previous_requests_cpu_blocks(patched):
    bt = _block_tables()
    bt.append_block_ids(0, ([G, G + 1],), overwrite=True)
    bt.append_block_ids(0, ([1],), overwrite=True)
    bt.append_block_ids(1, ([2],), overwrite=True)
    assert _step(bt, [0, 1]).num_ubatches == 1


@pytest.mark.parametrize("kw", [
    dict(uniform_decode=False), dict(allow_ubatching=False), dict(need_eager=True),
    dict(threshold=5), dict(dummy_run=True),
])
def test_steps_that_must_not_be_split(patched, kw):
    bt = _block_tables()
    for row in range(4):
        bt.append_block_ids(row, ([G + row],), overwrite=True)
    assert _step(bt, [0, 1, 2, 3]).num_ubatches == 2
    assert _step(bt, [0, 1, 2, 3], **kw).num_ubatches == 1


def test_dummy_run_before_the_kv_cache_exists(patched):
    """Memory profiling runs the model on a runner without block tables."""
    assert mr.GPUModelRunner.gather_batch_req_state(SimpleNamespace(), None, True) == (None, 1)


def test_stats_count_a_split_step_once(patched, monkeypatch):
    logged = []
    monkeypatch.setattr(backend.logger, "warning", lambda msg, *a: logged.append(a)
                        if msg.startswith("FastDecode stats") else None)
    monkeypatch.setattr(backend.FastDecodeMetadataBuilder, "_acc", [0] * 5, raising=False)
    builders = [backend.FastDecodeMetadataBuilder.__new__(backend.FastDecodeMetadataBuilder)
                for _ in range(2)]
    bt = _block_tables()
    for row in range(4):
        bt.append_block_ids(row, ([G + row],), overwrite=True)
    for _ in range(50):
        _step(bt, [0, 1, 2, 3])
        for b in builders:
            b._log_stats(None, 2)
    assert len(logged) == 1  # 50 steps, not 100
    assert logged[0][0] == 4.0  # requests per step, not per micro-batch


# ----------------------------------------------------------------------------
# Which patches are installed, and where
# ----------------------------------------------------------------------------


def test_runner_is_built_on_one_gpu(patched, monkeypatch):
    monkeypatch.setattr(uu, "UBatchRunner", lambda *a: "runner")
    assert mr.maybe_build_ubatch_runner(vc(use_ubatching=True), *[None] * 5) == "runner"
    assert mr.maybe_build_ubatch_runner(vc(use_ubatching=False), *[None] * 5) is None


def test_only_the_patches_still_needed(patched):
    assert not hasattr(uu.UBatchRunner._make_forward_contexts, "__wrapped__")


def test_patches_are_installed_by_the_worker_not_at_plugin_load(monkeypatch):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    from fastdecode.compat import engine_core

    calls = []
    monkeypatch.setenv("FASTDECODE_CPU_KV_GB", "1")
    monkeypatch.setenv("FASTDECODE_SR", "1")
    monkeypatch.setattr(engine_core, "apply_engine_core_patch", lambda: None)
    monkeypatch.setattr(compat_ubatch, "apply_worker_patches", lambda: calls.append(1))
    monkeypatch.setattr(state, "ensure_store", lambda *a: None)
    monkeypatch.setattr(FlashAttentionMetadataBuilder, "__init__", lambda self, *a: None)
    fastdecode.register()
    assert calls == []
    spec = SimpleNamespace(block_size=16)
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=16))
    backend.FastDecodeMetadataBuilder(spec, [], vllm_config, "cpu")
    assert calls == [1]


# ----------------------------------------------------------------------------
# The handoff between the two micro-batch threads
# ----------------------------------------------------------------------------


class _DaemonThread(threading.Thread):
    def __init__(self, *a, **kw):
        super().__init__(*a, daemon=True, **kw)


@pytest.fixture
def run_ubatches(patched, monkeypatch):
    """Run model(ubatch=i) for i in (0, 1) on the real UBatchRunner."""
    stream = object()
    monkeypatch.setattr(ubatching, "current_stream", lambda: stream)
    monkeypatch.setattr(uu, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda i: None)
    # a deadlocked thread must not keep pytest alive
    monkeypatch.setattr(uu, "threading", SimpleNamespace(Thread=_DaemonThread))
    monkeypatch.setattr(uu, "slice_model_inputs", lambda inputs, s: {"ubatch": s.start})
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [])
    runner = uu.UBatchRunner.__new__(uu.UBatchRunner)
    runner.vllm_config = vc()
    runner.parallel_config = runner.vllm_config.parallel_config
    runner.num_ubatches = 2
    runner.device = SimpleNamespace(index=0)
    runner.comm_stream = object()
    runner.ready_barrier = threading.Barrier(3)
    runner.sm_control = contextlib.nullcontext()
    runner._pending_finish = None
    ubatches = uu.UBatchState(
        slices=[UBatchSlice(slice(i, i + 1), slice(i, i + 1)) for i in range(2)],
        forward_contexts=[SimpleNamespace(), SimpleNamespace()])

    def run(model, timeout=10):
        result = {}

        def target():
            try:
                result["out"] = runner.run(model, {}, ubatches)
            except BaseException as e:  # noqa: BLE001
                result["err"] = e

        t = _DaemonThread(target=target)
        t.start()
        t.join(timeout)
        assert not t.is_alive(), "the micro-batches deadlocked"
        if "err" in result:
            raise result["err"]
        return result["out"]

    return run


def _causes(e):
    while e is not None:
        yield e
        e = e.__cause__


@pytest.mark.parametrize("failing", [0, 1])
@pytest.mark.parametrize("layer", [0, 1, 2])
@pytest.mark.parametrize("where", ["cpu", "gpu"])
def test_failure_in_one_microbatch_fails_the_step(run_ubatches, failing, layer, where):
    """Any exception must end the step and name its cause, never hang it."""
    def model(ubatch):
        for i in range(3):
            fail = (ubatch, i) == (failing, layer)
            if fail and where == "gpu":  # raised by the micro-batch thread itself
                raise ValueError("boom")

            def cpu_part(fail=fail):
                if fail:
                    raise ValueError("boom")

            job = sr.submit(cpu_part)
            sr.yield_to_other()
            job.result()
        return torch.zeros(1)

    with pytest.raises(RuntimeError) as e:
        run_ubatches(model, timeout=5)
    assert any(isinstance(c, ValueError) and str(c) == "boom" for c in _causes(e.value))


def test_step_after_a_failed_step_runs(run_ubatches):
    def bad(ubatch):
        raise ValueError("boom")

    def good(ubatch):
        sr.yield_to_other()
        return torch.full((1,), float(ubatch))

    with pytest.raises(RuntimeError):
        run_ubatches(bad)
    assert run_ubatches(good).tolist() == [0.0, 1.0]


def test_two_microbatches_overlap_and_match_unified_attention(run_ubatches):
    """The real split path on both threads: same result as plain attention, and
    micro-batch 0's CPU part runs while micro-batch 1 is launching GPU work."""
    C, H, KVH, D, dtype, layers = 20, 8, 2, 64, torch.float32, 3
    cases = {(u, i): _scenario(REQS, G, C, H, KVH, D, dtype, seed=10 * u + i)
             for u in range(2) for i in range(layers)}
    state.STORE = state.CpuKVStore(
        num_gpu_blocks=G, num_cpu_blocks=C, block_size=BS, num_kv_heads=KVH,
        head_size=D, dtype=dtype, k={f"{u}.{i}": sc.cpu_k for (u, i), sc in cases.items()},
        v={f"{u}.{i}": sc.cpu_v for (u, i), sc in cases.items()})
    order = []
    other_launched = [threading.Event() for _ in range(layers)]
    real_submit = sr.submit

    def model(ubatch):
        outs = []
        for i in range(layers):
            order.append((i, ubatch))
            sc = cases[ubatch, i]
            if ubatch == 0:
                # holds the CPU worker until micro-batch 1 reaches this layer
                real_submit(lambda i=i: other_launched[i].wait(5))
            else:
                other_launched[i].set()
            hp = plan.build_host_plan(sc.qsl, sc.seq_lens, sc.bt, sc.slots, G, C, BS)
            layer = SimpleNamespace(layer_name=f"{ubatch}.{i}", _k_scale=None, _v_scale=None)
            out = torch.full_like(sc.query, float("nan"))
            _impl(H, KVH, D, sc.scale)._forward_split(
                layer, sc.query, sc.key, sc.value, sc.kv_cache,
                plan.to_device(hp, sc.bt, "cpu"), out, overlap=True)
            outs.append(out)
        return torch.stack(outs)[None]

    out = run_ubatches(model)
    assert order == [(i, u) for i in range(layers) for u in range(2)]
    assert all(e.is_set() for e in other_launched)
    for (u, i), sc in cases.items():
        torch.testing.assert_close(out[u, i].double(), sc.ref, atol=1e-5, rtol=1e-5)
