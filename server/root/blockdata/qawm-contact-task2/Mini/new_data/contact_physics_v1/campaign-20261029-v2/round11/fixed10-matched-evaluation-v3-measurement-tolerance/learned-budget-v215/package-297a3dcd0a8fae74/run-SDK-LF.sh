#!/usr/bin/env bash
set -euo pipefail
cd /opt/data/private/qawm_assembly
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:$LD_LIBRARY_PATH"
export PYTHONPATH="/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
exec /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -u "$1/run_diagnostic_native.py" --plan "$2" --output "$3" --seed "$4" --execute
