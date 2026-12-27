"""Everything that depends on vLLM internals being those of one release.

FastDecode patches vLLM, so it starts only on the minor version it was tested
with. The patches live in this package and are applied only when FastDecode is
enabled.
"""

from __future__ import annotations

import logging
import os

TESTED_VLLM = "0.36"
ENV_ALLOW_UNTESTED = "FASTDECODE_ALLOW_UNTESTED_VLLM"

logger = logging.getLogger("fastdecode")


def check_vllm_version(version: str) -> None:
    """Raise unless `version` is a TESTED_VLLM release, or the user insists."""
    if version.split(".")[:2] == TESTED_VLLM.split("."):
        return
    message = f"FastDecode is tested with vLLM {TESTED_VLLM}.x, found {version}"
    if os.environ.get(ENV_ALLOW_UNTESTED) != "1":
        raise RuntimeError(f"{message}. Set {ENV_ALLOW_UNTESTED}=1 to try anyway.")
    logger.warning("%s; continuing because %s=1", message, ENV_ALLOW_UNTESTED)
