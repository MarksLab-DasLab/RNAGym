#!/usr/bin/env bash
set -euo pipefail

# EVA's experts run on MegaBlocks and grouped-gemm, which publish only sources.
# Both setup scripts import torch, and MegaBlocks compiles its CUDA operators only
# when torch reports a CUDA build, which the PyPI wheel does and a conda build
# does not. They are therefore compiled here against the environment's torch
# rather than by the solver, with the versions the EVA authors' image uses.
packages=(grouped-gemm==0.1.6 megablocks==0.7.0)

installed() {
	python - <<'EOF' 2>/dev/null
from importlib.metadata import version

import torch  # noqa: F401  (loads the libraries the extensions link to)
import grouped_gemm_backend
import megablocks_ops

assert version("grouped_gemm") == "0.1.6"
assert version("megablocks") == "0.7.0"
EOF
}

exec 9>"$CONDA_PREFIX/.eva-moe.lock"
flock 9

if installed; then
	exit 0
fi

export CUDA_HOME=$CONDA_PREFIX
export MAX_JOBS=${MAX_JOBS:-4}
python -m pip install --no-build-isolation --no-deps --no-cache-dir "${packages[@]}"
installed
