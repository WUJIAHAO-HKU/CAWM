from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,time,shlex
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
record=dict(schema='qawm-fixed10-repaired-grasp-campaign-progress-v24',epoch=time.time(),
 local_time=datetime.now(timezone(timedelta(hours=8))).isoformat(),same_training_episodes=10,new_collection=0,
 complete_main_parameters=1098888,active_variants=['M0','A2'],A2='Pooled-relation MLP replaces graph message passing',
 corrected_training_root='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2',
 backend=json.loads((H/'REPAIRED_PARALLEL_TRAINING_READY_V23.json').read_text())['backend'],
 native_package=json.loads((H/'REPAIRED_EVALUATION_V24_READY.json').read_text())['package'],
 auxiliary_updates=48,auxiliary_not_counted_as_joint_updates=True,
 training_recipe=dict(batch=4,curriculum=[[1,10],[5,10],[10,10],[1,100],[5,100],[10,100]],
   all_active_modules_trainable=True,final_corrected_backend_counts=dict(H1=100,H5=100,H10=100)),
 predictor_repairs=['Per-candidate collapsed bounds','Per-row position-projection convergence',
  'Explicit bounded current-visual/CAD interface offsets fixed along rollout',
  'Sticking-floor feasibility on the candidate velocities','Native-matched2umcontact activation',
  'Synchronous object/gripper contact integration with contact joint-velocity correction'],
 neural_modules_deleted_from_main=False,native_scene_or_endpoint_relaxed=False,
 checkpoint_relay=dict(script=str(H/'relay_repaired_training_v24.py'),status=str(H/'REPAIRED_TRAINING_RELAY_V24.json')),
 protected_test_gate='Only corrected100/100/100 exports admit the32unconsumed final seeds',
 verified_TRAIN_predictions=dict(lift_one_step_um=3.9881560802459717,requested_one_step_um=4.,hold_um=-.01641456037759781,
 lift_five_steps_um=19.984232494607568,requested_five_steps_um=20.,singleton_vs_mixed_um=0.),
 long_TRAIN_forecast='The16-control close/hold/lift forecast is feasible but does not retain the complete lift; detailed original and adaptive traces preserved separately',
 native_contact_diagnostic='At control22the running development episode has bilateral contact and nonzero simulated adhesion; not a successful lift or placement',
 formal_SR=None,full_native_pick_place_success_established=False)
live=json.loads((H/'GRASP_REPAIRED_LIVE_V23.json').read_text())
record['actual_training_status']={k:{z:v.get(z) for z in ['phase','phase_updates','actual_optimizer_updates_this_block']} for k,v in live['training'].items() if k.endswith('/status.json')}
record['native_status']={k:v for k,v in live['native']['owner'].items() if k not in ['results','attempt']}
(H/'REPAIRED_GRASP_CAMPAIGN_RECORD_V24.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
for host,port,doc in [('219.223.181.7',25118,'/opt/data/private/qawm_assembly/Mini/doc'),('10.103.9.37',50791,'/opt/qawm-contact/source-v4-kernel5/Mini/doc')]:
 c=connection(host,port);s=c.open_sftp()
 try:
  mkdir(s,doc);s.put(str(H/'REPAIRED_GRASP_CAMPAIGN_RECORD_V24.json'),doc+'/fixed10_repaired_grasp_campaign_v24_20261102.json')
  code=r'''from pathlib import Path
p=Path(DOC)/'past_experiment.md';text=p.read_text() if p.exists() else ''
heading='### 2026-11-02: Same-ten full-model and pooled-graph training on repaired contact backend'
if heading not in text:
 with p.open('a') as f:f.write('\n\n'+heading+'\n\nTwo A100owners now train complete M0and pooled-relation A2in parallel under the same batch4joint objective, original horizons and the registered10/10/10then100/100/100curriculum. Old defective-backend checkpoints and actual counters remain preserved. The48current-RGB auxiliary updates are disclosed separately from inherited and new joint counts. The corrected backend shares the deployed full contact model, per-row solver repairs and synchronized integration. Main model has1098888parameters; all18learned gradient groups have measured nonzero gradients.\n\nActual repaired training exports are hash-checked and relayed automatically to the native queue. The existing frozen development episode continues, while subsequent jobs use the registered corrected curriculum. Final32test resets remain held until the actual corrected100/100/100model exists. No final success flags are promoted.\n\nTRAIN forecast checks give3.988umfor4umcommanded lift, -0.016umunder hold,19.984umover20umlift, and zero singleton-versus-mixed-bank discrepancy for the measured lift action. A longer16-controlforecast still slips during lifting; its feasible flags are not evidence of grasp success. Native bilateral contact and nonzero adhesion at control22are separate offline diagnostics, not policy input or a completed task. Complete native pick-place and final SRare still pending. Details and checkpoint/source bindings are in fixed10_repaired_grasp_campaign_v24_20261102.json.\n')
print('journal recorded')'''.replace('DOC',repr(doc))
  execute(c,'python3 -c '+shlex.quote(code),timeout=15)
 finally:s.close();c.close()
print(json.dumps(dict(record=str(H/'REPAIRED_GRASP_CAMPAIGN_RECORD_V24.json'),formal_SR=None)))
