set -euo pipefail
cd /root/qawm-recovery-v9-20261106
P=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0
while [ ! -f baseline-r2/RESULT.json ]; do
  if [ -f baseline-r2/FAILURE.txt ]; then cat baseline-r2/FAILURE.txt; exit 1; fi
  sleep 5
done
idle_gpu() {
  for i in $(seq 1 120); do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then return 0; fi
    sleep 1
  done
  return 1
}
idle_gpu
"$P" -u native_recovery.py --output "$PWD/restore-1200-r2" --restore "$PWD/baseline-r2/checkpoint-1200.pt" --limit 1225 > restore-1200-r2.log 2>&1
idle_gpu
"$P" -u native_recovery.py --output "$PWD/restore-3000-r2" --restore "$PWD/baseline-r2/checkpoint-3000.pt" > restore-3000-r2.log 2>&1
idle_gpu
"$P" -u native_recovery.py --output "$PWD/restore-3480-r2" --restore "$PWD/baseline-r2/checkpoint-3480.pt" --limit 3505 > restore-3480-r2.log 2>&1
"$P" verify_recovery.py "$PWD"
