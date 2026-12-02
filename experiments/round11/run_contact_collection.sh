#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
R=$P/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/contact-equilibrium-random-v1
cd "$P"
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:$LD_LIBRARY_PATH"
export PYTHONPATH="$P:$P/Mini:$P/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for seed in 2026111101 2026111102 2026111103 2026111104; do
  if [[ -d "$R/attempts/$seed" ]]; then continue; fi
  timeout --signal=TERM --kill-after=30 1800 "$P/envs/isaac-glibc235/bin/python" -u "$R/training_runner.py" --root "$R" --project "$P" --episode "$seed" > "$R/launch-$seed.log" 2>&1 || true
done
