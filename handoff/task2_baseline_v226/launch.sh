#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=1
exec /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python -u evaluate.py "$@"
