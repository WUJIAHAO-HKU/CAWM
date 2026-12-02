#!/bin/bash
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
P=/opt/data/private/qawm_assembly
cd "$P"
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$P:$P/Mini:$P/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$P/envs/isaac-glibc235/bin/python" -u "$HERE/run.py" "$@"

