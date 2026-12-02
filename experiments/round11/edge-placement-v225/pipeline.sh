set -euo pipefail
P=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0
R=/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1
"$P" -u capture.py --root "$R" --output "$PWD/native-r1" >native-r1.log 2>&1
"$P" -c "import json; print(json.load(open('native-r1/result.json'))); assert json.load(open('native-r1/result.json'))['passed']"
"$P" schedule.py
("$P" -u encode.py native-r1 >encode.log 2>&1) & enc=$!
(OMP_NUM_THREADS=5 ./search  >search.log 2>&1) & srch=$!
("$P" -u belief.py >observer.log 2>&1) & obs=$!
wait "$obs"
for tick in 80 145 210 280 315 365; do "$P" -u m0_forecast.py "$tick" >"m0-$tick.log" 2>&1 & done
"$P" -u design.py 1 >design1.log 2>&1 & graph=$!
"$P" -u qat_belief.py --snapshots >qat-observe.log 2>&1
"$P" -u qat_probe.py >probe.log 2>&1
"$P" -u film.py >film.log 2>&1 & film=$!
wait "$srch"; wait "$enc"; wait "$graph"; wait "$film"
wait
"$P" -u design.py 2 >design2.log 2>&1
test -s 02_candidate_futures.mp4 && touch DONE
