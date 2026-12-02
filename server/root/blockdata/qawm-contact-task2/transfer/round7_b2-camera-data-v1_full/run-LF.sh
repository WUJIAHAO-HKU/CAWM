#!/usr/bin/env bash
set -euo pipefail
cd /opt/data/private/qawm_assembly
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:$LD_LIBRARY_PATH"
export PYTHONPATH="/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -u /opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v1/round7/b2-camera-data-v1/rerender.py --root /opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v1/round7/b2-camera-data-v1 --project /opt/data/private/qawm_assembly --source-dataset /opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v1/round6/formal-safe-public-v2/dataset/manifest.json
