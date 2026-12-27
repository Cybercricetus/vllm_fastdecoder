"""The packaging files agree on the targeted vLLM release.

    python -m pytest tests/test_packaging.py -q
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_pins_agree():
    project = PYPROJECT["project"]
    assert project["dependencies"] == ["vllm>=0.36.0,<0.37"]
    assert project["requires-python"] == ">=3.11,<3.15"
    assert "FROM vllm/vllm-openai:v0.36.0" in (ROOT / "Dockerfile").read_text()
    assert "vllm==0.36.0" in (ROOT / "infra/aws/bootstrap.sh").read_text()


def test_all_subpackages_are_shipped():
    listed = set(PYPROJECT["tool"]["setuptools"]["packages"])
    found = {".".join(p.parent.relative_to(ROOT).parts)
             for p in (ROOT / "fastdecode").rglob("__init__.py")}
    assert listed == found
