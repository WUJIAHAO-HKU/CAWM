#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
O=$P/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/operations
cd "$P"
source scripts/local_runtime.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$O:$P:$P/src"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$P/envs/isaac-glibc235/bin/python" -u "$O/queued_k16_benchmark.py"
