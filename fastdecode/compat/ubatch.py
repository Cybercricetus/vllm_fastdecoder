"""The worker patches for the pipeline: one GPU runs a step as two micro-batches.

fastdecode/sr.py explains the pipeline and holds the split rule, the handoff and
the per-step state that these patches set.
"""

from __future__ import annotations

import functools
import logging

import numpy as np

from fastdecode import sr, state

logger = logging.getLogger("fastdecode")


def apply_worker_patches() -> None:
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker import ubatching
    from vllm.v1.worker.gpu import ubatch_utils as uu
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.ubatch_utils import (
        check_ubatch_thresholds,
        get_num_ubatches,
        maybe_create_ubatch_slices,
    )

    orig_dispatch = mr.dispatch_cg_and_sync_dp
    if getattr(orig_dispatch, "_fastdecode_patched", False):
        return

    # Patch: micro-batch runner on one GPU.
    # Why: with one DP rank, vLLM builds the runner only to overlap the
    #   all-reduces of tensor parallelism.
    # Upstream: vllm/v1/worker/gpu/ubatch_utils.py, maybe_build_ubatch_runner,
    #   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
    # Remove when: vLLM builds the runner whenever micro-batching is enabled.
    def maybe_build_ubatch_runner(vllm_config, device, model_state, attn_groups,
                                  kv_cache_config, max_num_reqs):
        if not vllm_config.parallel_config.use_ubatching:
            return None
        logger.warning("FastDecode S/R: micro-batch runner enabled on one GPU")
        return uu.UBatchRunner(vllm_config, device, model_state, attn_groups,
                               kv_cache_config, max_num_reqs)

    # Patch: count the CPU blocks of each scheduled request.
    # Why: the split needs them, and the block tables exist only on the GPU.
    # Upstream: vllm/v1/worker/gpu/block_table.py, BlockTables.append_block_ids,
    #   and vllm/v1/worker/gpu/model_runner.py,
    #   GPUModelRunner.gather_batch_req_state,
    #   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
    # Remove when: the split patches below are removed.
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
        out = orig_gather(self, scheduler_output, dummy_run)
        # no block tables yet while vLLM profiles memory
        counts = getattr(getattr(self, "block_tables", None), "_fd_cpu_blocks", None)
        sr._STEP_CPU_BLOCKS = (
            None if out[0] is None or counts is None else counts[out[0].idx_mapping_np]
        )
        return out

    # Patch: decide per step whether to split.
    # Why: with one DP rank, vLLM splits a step only to overlap all-reduces.
    # Upstream: vllm/v1/worker/gpu/dp_utils.py, dispatch_cg_and_sync_dp,
    #   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
    # Remove when: vLLM lets a plugin decide which steps are micro-batched.
    @functools.wraps(orig_dispatch)
    def dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens,
                                uniform_token_count, dp_size, dp_rank, *args, **kwargs):
        sr._SPLIT = None
        desc, sync = orig_dispatch(cudagraph_manager, num_reqs, num_tokens,
                                   uniform_token_count, dp_size, dp_rank, *args, **kwargs)
        pc = kwargs.get("parallel_config")
        if dp_size != 1 or pc is None:
            return desc, sync
        sr._STEPS[0] += 1
        if (
            kwargs.get("allow_ubatching")
            and kwargs.get("uniform_decode")
            and not kwargs.get("need_eager")
            and sr._STEP_CPU_BLOCKS is not None
            and check_ubatch_thresholds(pc, num_tokens, uniform_decode=True)
        ):
            sr._SPLIT = sr.choose_split(sr._STEP_CPU_BLOCKS)
        if sr._SPLIT is not None:
            sr._STEPS[1] += 1
            desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=kwargs.get("num_active_loras", 0),
                num_ubatches=get_num_ubatches(pc),
            )
        if sr._STEPS[0] % 50 == 0:
            logger.warning("FastDecode S/R: %d of the last 50 steps micro-batched",
                           sr._STEPS[1])
            sr._STEPS[1] = 0
        return desc, sync

    dispatch_cg_and_sync_dp._fastdecode_patched = True  # type: ignore[attr-defined]

    # Patch: cut at sr._SPLIT.
    # Why: vLLM cuts at the token midpoint, which can leave all CPU work in one
    #   half. Every request has one token, so the request index is a token index.
    # Upstream: vllm/v1/worker/gpu/ubatch_utils.py, create_ubatch_slices,
    #   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
    # Remove when: vLLM accepts a split point from the dispatch decision.
    orig_slices = uu.create_ubatch_slices

    @functools.wraps(orig_slices)
    def create_ubatch_slices(input_batch, num_ubatches, uniform_token_count=None):
        if sr._SPLIT is None:
            return orig_slices(input_batch, num_ubatches, uniform_token_count)
        return maybe_create_ubatch_slices(
            True, input_batch.num_scheduled_tokens, input_batch.num_tokens_after_padding,
            input_batch.num_reqs_after_padding, num_ubatches, split_point=sr._SPLIT,
        )[1]

    # Patch: an exception ends both micro-batches.
    # Why: vLLM leaves the other thread parked on a handoff that never comes, so
    #   the step hangs. The original __exit__ wakes that thread, which then finds
    #   the error in sr.yield_to_other.
    # Upstream: vllm/v1/worker/ubatching.py, UBatchContext.__exit__,
    #   at 770a0d5eab903ce8c34f7fd24334cb190dabae94 (v0.36.0).
    # Remove when: vLLM unwinds the other micro-batches when one fails.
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
    logger.info("FastDecode S/R: model runner patched for single-GPU micro-batching")
