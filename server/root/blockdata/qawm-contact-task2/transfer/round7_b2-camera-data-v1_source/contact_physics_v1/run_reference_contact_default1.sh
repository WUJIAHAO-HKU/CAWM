#!/usr/bin/env bash
# Prespecified diagnostic reference. This file does not launch itself.
set -euo pipefail
qawm_contact_root="${QAWM_PROJECT_ROOT:-/opt/data/private/qawm_assembly}"
qawm_contact_print=0
if [[ "${1:-}" == "--print-command" ]]; then qawm_contact_print=1; shift; fi
if [[ $# -ne 1 ]]; then printf 'Usage: %s [--print-command] NEW_OUTPUT_DIRECTORY\n' "$0" >&2; exit 2; fi
qawm_contact_output="$1"
qawm_contact_profile="$qawm_contact_root/Mini/contact_physics_v1/reference_contact_default1.json"
mapfile -d '' -t qawm_contact_args < <("$qawm_contact_root/envs/wam/bin/python" - "$qawm_contact_profile" <<'PYTHON'
import json,sys
for value in json.load(open(sys.argv[1]))['canonical_review_cli']:
    sys.stdout.buffer.write(value.encode()+b'\0')
PYTHON
)
qawm_contact_command=("$qawm_contact_root/envs/isaac-glibc235/bin/python" -u "$qawm_contact_root/Mini/contact_physics_v1/arm_review.py" --project "$qawm_contact_root" --output "$qawm_contact_output" "${qawm_contact_args[@]}")
if [[ "$qawm_contact_print" == 1 ]]; then printf '%q ' timeout --signal=TERM --kill-after=30s 900s "${qawm_contact_command[@]}"; printf '\n'; exit 0; fi
cd "$qawm_contact_root"
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="$qawm_contact_root/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$qawm_contact_root/Mini:$qawm_contact_root/src"
export OMNI_KIT_ACCEPT_EULA=YES NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec timeout --signal=TERM --kill-after=30s 900s "${qawm_contact_command[@]}"
