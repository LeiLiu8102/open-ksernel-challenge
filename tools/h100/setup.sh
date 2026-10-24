#!/bin/sh
# Rebuild the judge-matched environment on a fresh (or re-provisioned, the node is preemptible) GPU box.
#   ssh <host> 'sh -s' < tools/h100/setup.sh
# Ubuntu 24.04 with an NVIDIA driver >= 580 (CUDA 13); takes ~10 minutes.
set -e
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-dev rsync  # Triton compiles a C launcher against Python.h
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q -p 3.12 ~/okc-venv
. ~/okc-venv/bin/activate
uv pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
# SGLang at the baselines' commit with its pinned kernels (sglang-kernel 0.4.9, flashinfer 0.7.0.post1, ...);
# its Rust extensions need cargo and are not used by the kernels.
SGLANG_BUILD_RUST_EXTS=none uv pip install -q \
  "sglang @ git+https://github.com/sgl-project/sglang.git@a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f#subdirectory=python" \
  "torch==2.14.1+cu130" --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
uv pip install -q "cupy-cuda13x==14.2.0"  # the judge has CuPy 14.2 (NVRTC-compiled CUDA kernels)
mkdir -p ~/okc/h100_out
python -c "import torch, triton, sgl_kernel, flashinfer; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))"
