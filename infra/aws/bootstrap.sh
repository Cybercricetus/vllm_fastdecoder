#!/usr/bin/env bash
# Runs ON the instance: build the vLLM 0.31.0 environment for one PoC tree and
# run its CPU tests.   bash ~/fd-tools/infra/aws/bootstrap.sh ~/fd-sr
set -euo pipefail

TREE="${1:?usage: bootstrap.sh <tree_dir>}"
TREE="$(cd "$TREE" && pwd)"
[[ -f "$TREE/pyproject.toml" ]] || { echo "bootstrap: $TREE is not a PoC tree" >&2; exit 1; }

# 1. The vLLM 0.31.0 wheel is built for CUDA 13, which needs driver >= 580.
drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if (( ${drv%%.*} < 580 )); then
  echo "driver $drv < 580: CUDA 13 wheels won't load; install cuda-compat-13-0 or a newer driver" >&2
  exit 1
fi

# 2. What the CPU kernel will see.
phys="$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)"
has() { grep -qw "$1" /proc/cpuinfo && echo True || echo False; }
echo "driver=$drv gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "nproc=$(nproc) physical_cores=$phys avx2=$(has avx2) f16c=$(has f16c) avx512f=$(has avx512f)"
echo "mem=$(free -g | awk '/^Mem:/ {print $2}')GiB"

# 3. Tools.
need=()
command -v tmux >/dev/null || need+=(tmux)
command -v g++ >/dev/null || need+=(g++)
if (( ${#need[@]} )); then
  sudo apt-get update -q && sudo apt-get install -y -q "${need[@]}"
fi
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# 4. One venv per tree, as the PoC README describes.
uv venv -q --allow-existing -p 3.12 "$TREE/.venv"
uv pip install -q --python "$TREE/.venv/bin/python" vllm==0.31.0 ninja datasets scipy pytest
uv pip install -q --python "$TREE/.venv/bin/python" -e "$TREE" --no-deps
# Activating the venv puts ninja on PATH (torch needs it to build the kernel) and
# gives each tree its own build dir: both trees name the extension
# "fastdecode_cpu", so in the default cache they would overwrite each other.
if ! grep -q TORCH_EXTENSIONS_DIR "$TREE/.venv/bin/activate"; then
  echo "export TORCH_EXTENSIONS_DIR='$TREE/.venv/torch_extensions'" >>"$TREE/.venv/bin/activate"
fi
# shellcheck source=/dev/null
source "$TREE/.venv/bin/activate"
python -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__, 'cuda', torch.cuda.is_available())"

# 5. The tree's own CPU-only tests (the first run JIT-compiles the kernel).
cd "$TREE"
python -m pytest tests -q
