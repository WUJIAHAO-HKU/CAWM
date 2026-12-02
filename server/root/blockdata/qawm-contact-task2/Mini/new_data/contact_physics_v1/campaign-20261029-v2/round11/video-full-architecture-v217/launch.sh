#!/bin/bash
set -e
R=/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAME=${1:-audit-r1}
RATE=${2:-0}
EXTRA=()
if [ "${3:-}" = release ]; then EXTRA+=(--release-diagnostic); fi
DEST=/root/blockdata/qawm-video-v217/$NAME
mkdir -p /root/blockdata/qawm-video-v217
ln -s "$DEST" "$R/video-full-architecture-v217/$NAME"
exec /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python -u "$R/video-full-architecture-v217/capture_continuous.py" --root "$R/task2-baseline-sticky-v1" --output "$DEST" --rgb-hz "$RATE" "${EXTRA[@]}"
