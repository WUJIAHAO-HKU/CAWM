"""Freeze new train-only RGB-servo demonstrations before running any outcome."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/full-task-RGB-servo-data-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);parent=R/'M0-H5-success-priority-native-v1';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not D.exists();D.mkdir();plan=json.loads((parent/'plan.json').read_text());shutil.copytree(plan['package']['path'],D/'package')
plan['split']='collector_development';plan['decisions']=300
(D/'base-plan.json').write_text(json.dumps(plan,indent=2))
print('prepared')
'''%(R,D)
 execute(c,'python3 -c '+shlex.quote(code),timeout=30)
 files={'rgb_full_task_collection_teacher.py':'rgb_full_task_collection_teacher.py',
  'current-visual-pose-fit.py':'rgb_pose_fit_reference.py','run_rgb_full_task_collection.py':'run_rgb_full_task_collection.py',
  'collection_environment_feedback.py':'collection_environment_feedback.py','actual-endpoint.py':'full_task_endpoint.py',
  'static_native_properties_v1.py':'static_native_properties_v1.py'}
 for src,dest in files.items():s.put(str(HERE/src),D+'/'+dest)
 code=r'''from pathlib import Path
import hashlib,json,sys,time,torch,numpy as np
D=Path(%r);P=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(D));from rgb_full_task_collection_teacher import Settings
for name in %r:compile((D/name).read_text(),name,'exec')
plan=json.loads((D/'base-plan.json').read_text());sensor=json.loads(Path(plan['sensor_contract']['path']).read_text())
assets=json.loads((P/'Mini/assets/manifest.json').read_text());offset=max(0,assets['needles']['contact_length_m']/2-25e-6+5e-6)
assert abs(offset-30e-6)<1e-12
import dataclasses
settings=dataclasses.asdict(Settings(grip_reference_offset_m=offset))
entries=[]
for split,seeds in [('collector_development',range(202611020001,202611020005)),('train',range(202611021001,202611021401)),('validation',range(202611022001,202611022041))]:
 for i,seed in enumerate(seeds):
  rng=np.random.default_rng(seed);obj=rng.uniform(-15e-6,15e-6,2);xy=rng.uniform(-10e-6,10e-6,2)
  near=(split=='collector_development' or (split=='train' and i<100))
  z=float(rng.uniform(60e-6,100e-6) if near else rng.uniform(250e-6,350e-6))
  entries.append(dict(episode_seed=int(seed),split=split,initially_grasped=False,
   reset_kwargs=dict(object_offset_xy_m=obj.tolist(),hand_offset_m=[*xy.tolist(),z],aperture_m=float(rng.uniform(140e-6,180e-6)))))
catalogue=dict(schema='qawm-full-task-RGB-servo-train-literal-resets-v1',episodes=entries,all_resets_ungrasped=True,
 no_existing_development_prediction_or_final_test_ID_reused=True,distribution='objectXY±15um,relativehandXY±10um; first100TRAINhandZ60-100um then250-350um; aperture140-180um',
 invalid_resets_retained_not_resampled=True,created_before_outcomes=True)
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+chr(10))
save(D/'reset-catalogue.json',catalogue)
reset_contract=dict(schema='qawm-full-task-RGB-servo-reset-contract-v1',catalogue_sha256=sha(D/'reset-catalogue.json'),
 camera_condition_sha256=plan['sensor_contract']['sha256'],scope='Separate RGB-servo collection teacher; initial states are never already held; dev/validation excluded from training',
 all_physics_and_assets_unchanged=True)
save(D/'reset-contract.json',reset_contract)
payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True);save(D/'model-config.json',payload['config'])
plan.update(episode_seeds=[e['episode_seed'] for e in entries],reset_catalogue=dict(path=str(D/'reset-catalogue.json'),sha256=sha(D/'reset-catalogue.json')),
 reset_contract=dict(path=str(D/'reset-contract.json'),sha256=sha(D/'reset-contract.json')),
 collector_policy='RGB_visual_servo_data_teacher_not_QAWM_policy',
 collector_input_boundary='Dual RGB+camera calibration+robot telemetry+declared geometry only; no env object/contact state or exact goal')
save(D/'plan.json',plan)
protocol=dict(schema='qawm-full-task-RGB-servo-data-protocol-v1',created_epoch=time.time(),
 target_successful_training_episodes=200,max_training_attempts=400,validation_attempts=40,calibration_attempts=4,
 teacher_settings=settings,teacher_source_sha256=sha(D/'rgb_full_task_collection_teacher.py'),
 teacher_inputs='PublicObservation only; image-measured object/marker and robot commanded state; no truth object/contact/adhesion inputs',
 action_provenance='Explicit deterministic RGB visual-servo demonstration generator; not learned model or baseline SR',
 completion='Observed approach/close/lift/transport/lower/release/withdraw/12-frame settle; actual private endpoint after recording must independently pass',
 maximum_controls=300,recorded_frames='actual actions+1; no truncation to fixed short windows and no padding',
 collection_termination='Public RGB/controller stage only; private endpoint never chooses an action or terminates the episode',
 formal_evaluation_300_steps_unchanged=True,physics_hz=4000,geometry_diagnostic_sample_hz=10,
 instrumentation_change_only='Retain all400original physics ticks per control; private geometric diagnostics at control boundaries',
 native_physics_and_robot_actuation_and_adhesion_and_CAD_changed=False,
 supervised_fields='Original dual RGB/robot observations, executed5Dactions, scalar environment reward; no exact pose/contact regression labels',
 reward_spec='Same scalar feedback function with failure_weight=0 under diagnostic-only native QA; source/target truth confined to reward/evaluator',
 current_frozen_training_data_or_recipe_mutated=False,same_new_data_for_all_future_comparison_models=True,
 all_failed_attempts_and_seed_assignments_retained=True,do_not_count_collection_teacher_success_as_QAWM_SR=True,
 first_passed_collector_dev_episode_unlocks_TRAIN=True)
save(D/'COLLECTION_PROTOCOL.json',protocol)
names=%r
manifest=dict(schema='qawm-full-task-RGB-servo-collector-source-v1',files={name:sha(D/name) for name in names},
 policy_never_receives_environment_or_private_labels=True)
save(D/'SOURCE_MANIFEST.json',manifest)
print(json.dumps(dict(root=str(D),protocol_sha256=sha(D/'COLLECTION_PROTOCOL.json'),source_manifest_sha256=sha(D/'SOURCE_MANIFEST.json'),
 reserved_development=4,reserved_training=400,target_successful_train=200,reserved_validation=40,SDK_started=False,actual_successful_episodes=0)))
'''%(D,P,list(files.values()),list(files.values()))
 result=json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=45))
 (HERE/'FULL_TASK_RGB_SERVO_DATA_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
