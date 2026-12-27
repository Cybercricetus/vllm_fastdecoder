"""Tests for the experiment arms in scripts/common.py (no torch, no GPU)."""

import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import common  # noqa: E402


def parse(argv):
    ap = argparse.ArgumentParser()
    common.add_engine_args(ap)
    return ap.parse_args(argv)


def test_block_size_reaches_every_arm():
    for arm in common.ARMS:
        assert common.engine_kwargs(parse(["--block-size", "64"]), arm)["block_size"] == 64
        assert common.engine_kwargs(parse([]), arm)["block_size"] == 16  # as in Phase 0


def test_no_arm_sets_removed_variables():
    assert not any("VLLM_USE_V2_MODEL_RUNNER" in a["env"] for a in common.ARMS.values())
