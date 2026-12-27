"""SPIKE (throwaway, feat/sr-split): FastDecode's S/R pipeline on one GPU.

The synchronous prototype makes the GPU wait for the CPU in every layer. The
paper instead runs two mini-batches out of phase, so the GPU works on one
mini-batch's shared-weight layers (S part) while the CPU computes the other
one's attention over CPU-resident KV (R part):

    GPU: | A: out-proj, MLP, next QKV | B: out-proj, MLP, next QKV | ...
    CPU: |       B: attention         |       A: attention         | ...

vLLM's dual batch overlap (DBO) already runs a step as two micro-batch threads
that hand control to each other at `dbo_yield()`. FastDecodeImpl starts its CPU
part on a worker thread, yields, and collects the result when control returns.

vLLM 0.31.0 only micro-batches MoE models under data parallelism, so these
pieces of the V2 model runner are patched to allow it on one GPU:

  1. maybe_build_ubatch_runner: drop the data_parallel_size > 1 condition.
  2. dispatch_cg_and_sync_dp: with one DP rank, split decode-only batches of at
     least --dbo-decode-token-threshold tokens into two eager micro-batches, if
     any scheduled request has KV on the CPU. Steps with a prefill are never
     split: a prompt cut across micro-batches is the chunked-prefill case that
     plan.py rejects.
  3. create_ubatch_slices: cut where the CPU work of the two halves is closest,
     not at the token midpoint. The work of a request is its number of CPU
     blocks, counted in BlockTables.append_block_ids (the block tables exist
     only on the GPU) and looked up per step in gather_batch_req_state.
  4. UBatchRunner._make_forward_contexts: build the per-micro-batch forward
     contexts without DP metadata (DPMetadata.make asserts DP > 1 or MoE).
  5. UBatchContext.__exit__: tell the other micro-batch about an exception. It
     would otherwise wait forever for a handoff from a thread that is gone.

The patches are installed by the worker's metadata builder, which vLLM creates
before the block tables and the micro-batch runner.

Engine settings it needs (scripts/common.py arm "fastdecode_sr"):
    env  VLLM_USE_V2_MODEL_RUNNER=1 FASTDECODE_SR=1 FASTDECODE_CPU_KV_GB=...
    enable_dbo=True, enforce_eager=True (micro-batched steps cannot use graphs),
    all2all_backend="deepep_low_latency" (only to pass VllmConfig's DBO assert;
    no all-to-all is created without expert parallelism)
"""

from __future__ import annotations

import functools
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from vllm.v1.worker import ubatching
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled, dbo_yield

logger = logging.getLogger("fastdecode")

_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()
_STEPS = [0, 0]  # dispatched steps, micro-batched steps

# This step's CPU blocks per request in batch order (None in dummy runs), and
# the request index it is split at (None if it is not split).
_STEP_CPU_BLOCKS: np.ndarray | None = None
_SPLIT: int | None = None


class PeerFailed(RuntimeError):
    """The other micro-batch of this step raised; its error is the __cause__."""


def active() -> bool:
    """True inside a micro-batch thread, i.e. this step is being split."""
    return dbo_enabled()


def ubatch_id() -> int:
    return dbo_current_ubatch_id()


def yield_to_other() -> None:
    """Hand control to the other micro-batch. Every micro-batch must call this
    exactly once per attention layer, or the two threads deadlock. Raises
    PeerFailed if the other one has died and will never hand control back."""
    _raise_if_peer_failed()  # it died before this thread's first yield
    dbo_yield()
    _raise_if_peer_failed()  # it died while this thread was parked


def _raise_if_peer_failed() -> None:
    ctx = ubatching._CURRENT_CONTEXTS[ubatch_id()] if active() else None
    err = getattr(ctx, "_fd_peer_error", None)
    if err is not None:
        raise PeerFailed("the other micro-batch failed") from err


def split_active() -> bool:
    """True if the current step is split, also outside the micro-batch threads."""
    return _SPLIT is not None


def choose_split(cpu_blocks: np.ndarray) -> int | None:
    """Request index that splits the batch into two halves of similar CPU work,
    or None if splitting cannot help. Ties go to the more even request count."""
    n = len(cpu_blocks)
    total = int(np.sum(cpu_blocks))
    if n < 2 or total == 0:
        return None
    k = np.arange(1, n)
    left = np.cumsum(cpu_blocks)[:-1]
    larger_half = np.maximum(left, total - left)
    return int(k[np.lexsort((np.abs(2 * k - n), larger_half))[0]])


def submit(fn) -> Future:
    """Run fn on the CPU-attention worker thread. One worker, FIFO: the CPU parts
    of the two micro-batches never compete for cores."""
    global _EXECUTOR
    if _EXECUTOR is None:
        with _EXECUTOR_LOCK:
            if _EXECUTOR is None:
                _EXECUTOR = ThreadPoolExecutor(1, thread_name_prefix="fastdecode-cpu")
    return _EXECUTOR.submit(fn)


def apply_worker_patches() -> None:
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import create_forward_context
    from vllm.v1.worker.gpu import ubatch_utils as uu
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.ubatch_utils import (
        check_ubatch_thresholds,
        get_num_ubatches,
        maybe_create_ubatch_slices,
    )

    from fastdecode import state

    orig_dispatch = mr.dispatch_cg_and_sync_dp
    if getattr(orig_dispatch, "_fastdecode_patched", False):
        return

    # 1) build the micro-batch runner even with a single DP rank
    def maybe_build_ubatch_runner(vllm_config, device, model_state, attn_groups,
                                  kv_cache_config, max_num_reqs):
        if not vllm_config.parallel_config.use_ubatching:
            return None
        logger.warning("FastDecode S/R: micro-batch runner enabled on one GPU")
        return uu.UBatchRunner(vllm_config, device, model_state, attn_groups,
                               kv_cache_config, max_num_reqs)

    # 2) decide per step; the stock version returns early when dp_size == 1.
    # First, track how many CPU blocks each block-table row holds.
    orig_append = BlockTables.append_block_ids

    @functools.wraps(orig_append)
    def append_block_ids(self, req_index, new_block_ids, overwrite):
        orig_append(self, req_index, new_block_ids, overwrite)
        store = state.STORE
        if store is None:
            return
        counts = self.__dict__.setdefault(
            "_fd_cpu_blocks", np.zeros(self.max_num_reqs, dtype=np.int64))
        if overwrite:
            counts[req_index] = 0
        # one KV cache group (config.validate_kv_cache_config)
        counts[req_index] += sum(b >= store.num_gpu_blocks for b in new_block_ids[0])

    orig_gather = mr.GPUModelRunner.gather_batch_req_state

    @functools.wraps(orig_gather)
    def gather_batch_req_state(self, scheduler_output, dummy_run):
        global _STEP_CPU_BLOCKS
        out = orig_gather(self, scheduler_output, dummy_run)
        # no block tables yet while vLLM profiles memory
        counts = getattr(getattr(self, "block_tables", None), "_fd_cpu_blocks", None)
        _STEP_CPU_BLOCKS = (
            None if out[0] is None or counts is None else counts[out[0].idx_mapping_np]
        )
        return out

    @functools.wraps(orig_dispatch)
    def dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens,
                                uniform_token_count, dp_size, dp_rank, *args, **kwargs):
        global _SPLIT
        _SPLIT = None
        desc, sync = orig_dispatch(cudagraph_manager, num_reqs, num_tokens,
                                   uniform_token_count, dp_size, dp_rank, *args, **kwargs)
        pc = kwargs.get("parallel_config")
        if dp_size != 1 or pc is None:
            return desc, sync
        _STEPS[0] += 1
        if (
            kwargs.get("allow_ubatching")
            and kwargs.get("uniform_decode")
            and not kwargs.get("need_eager")
            and _STEP_CPU_BLOCKS is not None
            and check_ubatch_thresholds(pc, num_tokens, uniform_decode=True)
        ):
            _SPLIT = choose_split(_STEP_CPU_BLOCKS)
        if _SPLIT is not None:
            _STEPS[1] += 1
            desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=kwargs.get("num_active_loras", 0),
                num_ubatches=get_num_ubatches(pc),
            )
        if _STEPS[0] % 50 == 0:
            logger.warning("FastDecode S/R: %d of the last 50 steps micro-batched",
                           _STEPS[1])
            _STEPS[1] = 0
        return desc, sync

    dispatch_cg_and_sync_dp._fastdecode_patched = True  # type: ignore[attr-defined]

    # 3) cut at _SPLIT; every request has one token, so it is a token index too
    orig_slices = uu.create_ubatch_slices

    @functools.wraps(orig_slices)
    def create_ubatch_slices(input_batch, num_ubatches):
        if _SPLIT is None:
            return orig_slices(input_batch, num_ubatches)
        return maybe_create_ubatch_slices(
            True, input_batch.num_scheduled_tokens, input_batch.num_tokens_after_padding,
            input_batch.num_reqs_after_padding, num_ubatches, split_point=_SPLIT,
        )[1]

    # 4) per-micro-batch forward contexts without DP metadata
    orig_contexts = uu.UBatchRunner._make_forward_contexts

    @functools.wraps(orig_contexts)
    def _make_forward_contexts(self, ubatch_slices, attn_metadata,
                               slot_mappings_by_layer, is_padding):
        if self.parallel_config.data_parallel_size > 1:
            return orig_contexts(self, ubatch_slices, attn_metadata,
                                 slot_mappings_by_layer, is_padding)
        return [
            create_forward_context(
                attn_metadata[i],
                self.vllm_config,
                dp_metadata=None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                slot_mapping=slot_mappings_by_layer[i],
                is_padding=is_padding[i],
            )
            for i in range(len(ubatch_slices))
        ]

    # 5) an exception ends both micro-batches: orig_exit wakes the other thread,
    # which then finds the error in yield_to_other
    orig_exit = ubatching.UBatchContext.__exit__

    @functools.wraps(orig_exit)
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_val is not None:
            for ctx in ubatching._CURRENT_CONTEXTS:
                if ctx is not None and ctx is not self:
                    ctx._fd_peer_error = exc_val
        return orig_exit(self, exc_type, exc_val, exc_tb)

    BlockTables.append_block_ids = append_block_ids
    mr.GPUModelRunner.gather_batch_req_state = gather_batch_req_state
    uu.create_ubatch_slices = create_ubatch_slices
    ubatching.UBatchContext.__exit__ = __exit__
    mr.maybe_build_ubatch_runner = maybe_build_ubatch_runner
    mr.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
    uu.UBatchRunner._make_forward_contexts = _make_forward_contexts
    logger.info("FastDecode S/R: V2 model runner patched for single-GPU micro-batching")
