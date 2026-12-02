#!/usr/bin/env bash
set -euo pipefail
cd /opt/data/private/qawm_assembly
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:$LD_LIBRARY_PATH"
export PYTHONPATH="/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"
export OMNI_KIT_ACCEPT_EULA=YES NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec envs/isaac-glibc235/bin/python -u Mini/contact_physics_v1/run.py --project /opt/data/private/qawm_assembly "$@"
