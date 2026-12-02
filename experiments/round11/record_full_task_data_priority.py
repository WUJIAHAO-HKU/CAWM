"""Persist collection provenance and live counts in the native experiment journal."""
from pathlib import Path
import json, shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-task-RGB-servo-cohort-v3'
c=connection('219.223.181.7',25118)
try:
    code=r'''from pathlib import Path
import json,time
D=Path(ROOT);P=Path('/opt/data/private/qawm_assembly');doc=P/'Mini/doc';doc.mkdir(exist_ok=True)
status=json.loads((D/'STATUS.json').read_text());progress=json.loads((D/'DATASET_PROGRESS.json').read_text())
record=dict(schema='qawm-complete-task-data-priority-20261102-v2',epoch=time.time(),
 collection_root=str(D),actual_progress=progress,active_teacher=json.loads((D/'ACTIVE_TEACHER.json').read_text()),
 user_priority='Collect enough genuine complete grasp/lift/transport/place/open/withdraw/stable trajectories before more local-snippet fitting',
 data_target=dict(successful_train=200,independent_validation_attempts=40),
 native_physics=dict(hz=4000,control_hz=10,object_side_um=50,support_side_um=350,target_offset_um=150,
  force_limit_n=3e-8,adhesion_range_m=.5e-6,table_adhesion_peak_n=2e-9,finger_adhesion_peak_n=4e-9),
 observer_inputs='Unmodified dual RGB, measured optical calibration, declared robot telemetry and CAD/support priors only',
 controller='Separately identified RGB visual-servo TRAIN-data teacher; no simulator object/contact/goal reads',
 data_alignment='T actual actions, T+1 original dual RGB and public robot samples, environment scalar rewards',
 success='Post-hoc unchanged geometric/lift/release/clearance/stability endpoint; teacher-stage completion alone is insufficient',
 formal_model_SR_claim=False,simulator_truth_to_teacher=False,current_frozen_model_dataset_mutated=False,
 old_M0_A2_fits='Kept as local-data initialization fits, not evidence of complete-task learning',
 old_waiting_QAT_ablation_native_queues='Parked; full-task data first',
 first_old_collector_failure='44 controls, no true lift; completed failed episode preserved, never counted as a success',
 interrupted_v2_collection='Initial RGB and action trace preserved; uncommitted intermediate RGB held by old workers was lost on shutdown. New v3 commits10-action public RGB chunks.',
 CPU_backend_trial='Independent development-only CPU PhysX trial runs under the owned rendering lease. Backend identity differs and is recorded; no numerical-equivalence or formal SR claim.',
 monitoring='Geometry QA sampled at10Hz only and advisory. No full-rate QA claim. Native actual4000Hz physics remains unchanged.',
 limitations='Target counts are queue objectives, not collected-data counts. New model training on full-task data has not started.')
target=doc/'full_task_RGB_servo_data_20261102.json';target.write_text(json.dumps(record,indent=2))
journal=doc/'past_experiment.md';marker='### 2026-11-02: Complete grasp/place data takes priority'
text=journal.read_text() if journal.exists() else ''
if marker not in text:
 text+='\n\n'+marker+'\n\n'
 text+='The frozen20 short episodes/413 dual-view frames did not establish a complete successful Task2 demonstration. '
 text+='The user requested genuine complete-task data first. Owned waiting downstream queues were parked; existing M0/A2 fits remain initialization artifacts. '
 text+='Two independent native SDK worlds now collect training-only, public-RGB visual-servo trajectories with unchanged4kHz physics. '
 text+='The target is200 genuine successful TRAIN trajectories and40 independent validation attempts; these are targets, not completed counts. '
 text+='Every actual endpoint is scored post hoc; failures remain recorded and no teacher success is reported as learned QAWM SR. '
 text+='An initial52.5um aperture cleared the50um cube; the versioned teacher requests48um using the native actuator domain and confirms lift from fresh RGB. '
 text+='The former50.508729um command floor was a diagnostic curriculum limit, not a hardware limit. '
 text+='Read `full_task_RGB_servo_data_20261102.json` and the collection root DATASET_PROGRESS.json for current counts and source hashes.\n'
 journal.write_text(text)
marker='### 2026-11-02: Bilateral gripping and durable full-task collection v3'
text=journal.read_text()
if marker not in text:
 text+='\n\n'+marker+'\n\n'
 text+='The v2 pair of incomplete repeated grasp attempts did not establish a full success and were interrupted. '
 text+='Their initial public RGB and action traces remain; intermediate RGB held only in RAM was not committed by those old workers. '
 text+='The v3 pair now commits original public RGB/action chunks every10 completed controls and flushes interrupted trajectories. '
 text+='The teacher requests40um aperture and checks both individual jaw positions/velocities, retaining the original30nN force limit. '
 text+='Initial TRAIN approach/opening curricula shorten unnecessary motion; source CAD, mass, adhesion,4kHz stepping and nominal final resets remain unchanged. '
 text+='First-control profiling attributes most wall time to PhysX fetch_results. A separate CPU PhysX development trajectory tests throughput with the same physical settings; numerical backend is explicitly recorded. '
 text+='A local bounded archive watcher copies genuine successful public shards to A100 and exports the first original full-task video. '
 text+='This is training-data generation, not QAWM model SR. Actual counts remain in DATASET_PROGRESS.json.\n'
 journal.write_text(text)
print(json.dumps(dict(document=str(target),journal=str(journal),actual_successful_training_episodes=progress.get('actual_successful_training_episodes',0),workers=status.get('workers'))))
'''.replace('ROOT',repr(D))
    result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
    (HERE/'FULL_TASK_DATA_JOURNAL_RECEIPT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='workers'}))
finally:c.close()
