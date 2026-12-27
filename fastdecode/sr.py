"""FastDecode's S/R pipeline on one GPU.

The synchronous prototype makes the GPU wait for the CPU in every layer. The
paper instead runs two mini-batches out of phase, so the GPU works on one
mini-batch's shared-weight layers (S part) while the CPU computes the other
one's attention over CPU-resident KV (R part):

    GPU: | A: out-proj, MLP, next QKV | B: out-proj, MLP, next QKV | ...
    CPU: |       B: attention         |       A: attention         | ...

vLLM's dual batch overlap (DBO) already runs a step as two micro-batch threads
that hand control to each other at `dbo_yield()`. FastDecodeImpl starts its CPU
part on a worker thread, yields, and collects the result when control returns.

Stock vLLM never splits a step this way on one GPU. Four patches of its model
runner allow it (fastdecode/compat/ubatch.py):

  1. maybe_build_ubatch_runner: build the micro-batch runner for one DP rank.
  2. dispatch_cg_and_sync_dp: split decode-only batches of at least
     --dbo-decode-token-threshold tokens into two eager micro-batches, if any
     scheduled request has KV on the CPU. Steps with a prefill are never split:
     a prompt cut across micro-batches is the chunked-prefill case that plan.py
     rejects.
  3. create_ubatch_slices: cut where the CPU work of the two halves is closest,
     not at the token midpoint. The work of a request is its number of CPU
     blocks, counted in BlockTables.append_block_ids (the block tables exist
     only on the GPU) and looked up per step in gather_batch_req_state.
  4. UBatchContext.__exit__: tell the other micro-batch about an exception. It
     would otherwise wait forever for a handoff from a thread that is gone.

The patches are installed by the worker's metadata builder, which vLLM creates
before the block tables and the micro-batch runner. They keep their per-step
state in this module.

Engine settings it needs (scripts/common.py arm "fastdecode_sr"):
    env  FASTDECODE_SR=1 FASTDECODE_CPU_KV_GB=...
    enable_dbo=True, enforce_eager=True (micro-batched steps cannot use graphs),
    all2all_backend="deepep_low_latency" (only to pass VllmConfig's DBO assert;
    no all-to-all is created without expert parallelism)
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from vllm.v1.worker import ubatching
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled, dbo_yield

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
