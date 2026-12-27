"""FastDecode for vLLM: a CPU tier for the KV cache with CPU-side attention.

Loaded automatically by vLLM through the `vllm.general_plugins` entry point,
in every vLLM process (front end, engine core, workers).
"""

__version__ = "0.1.0"

BACKEND_CLASS = "fastdecode.backend.FastDecodeBackend"


def register() -> None:
    import logging

    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    from fastdecode import config

    register_backend(AttentionBackendEnum.CUSTOM, BACKEND_CLASS)
    if config.enabled():
        import vllm

        from fastdecode.compat import check_vllm_version
        from fastdecode.compat.engine_core import apply_engine_core_patch

        check_vllm_version(vllm.__version__)  # raising here stops vLLM
        apply_engine_core_patch()
        logging.getLogger("fastdecode").info("FastDecode plugin active")
