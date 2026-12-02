"""Persistent native SDK collection of full RGB-servo task demonstrations.

This is a separately identified train-data generator, not learned-model SR.
Real physics runs at4000Hz. Geometry diagnostics are sampled at10Hz and remain
outside the teacher's PublicObservation-only interface. Formal evaluation's
300-step endpoint protocol is not changed by variable-length collection.
"""
from pathlib import Path
import dataclasses,gzip,hashlib,importlib.util,json,os,signal,sys,time,traceback
import numpy as np,torch

D=Path(__file__).resolve().parent;pkg=D/'package';sys.path.insert(0,str(pkg));sys.path.insert(0,str(D))
torch.set_num_threads(2)
from diagnostic_policy import import_file,verify_source,verify_file
from rgb_full_task_collection_teacher import CollectionTeacher,Settings
from collection_environment_feedback import ScalarRewardTracker,EnvironmentRewardState,RewardSpec
from full_task_endpoint import CubeEndpointProtocol,evaluate_cube_episode
from native_output_io import install as install_output_io
install_output_io(D)

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,value):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2)+chr(10));q.replace(p)
state=dict(phase='initializing_collector',pid=os.getpid(),collector_type='RGB_visual_servo_teacher',
 learned_model_SR_claim=False,actual_successful_training_episodes=0,actual_failed_training_attempts=0)
def status(**v):state.update(v,epoch=time.time());save(D/'STATUS.json',state)
def interrupted(*_):raise KeyboardInterrupt('Owned complete-task data collection interrupted')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(48*3600)

def public_cpu(o):return {k:v.detach().cpu().clone() for k,v in o.__dict__.items()}
def endpoint_row(bridge,diagnostic):
 snapshot=bridge.geometry.snapshot('training_collection_control_boundary_only')
 row=dict(diagnostic);row['tool_minimum_surface_gap_m']=min(snapshot['actual_outer_CAD_gap_m'])
 row['finger_contact_counts']=[v['count'] for v in snapshot['native_contact_samples']]
 forces=row['adhesion_audit']['pair_magnitudes_n'];row['finger_adhesion_forces_n']=[forces['left_finger'],forces['right_finger']]
 row['collector_geometry_diagnostic']=dict(sample_hz=10,physics_hz=4000,full_rate_QA_claimed=False,
  minimum_outer_CAD_gap_m=min(snapshot['actual_outer_CAD_gap_m']),minimum_support_gap_m=snapshot['support_plane_gap_m'],
  original_mesh_crossing=any(not v['clear'] for v in snapshot['original_mesh_surface_intersection']))
 return row
def reward_state(row):
 return EnvironmentRewardState(object_position_m=tuple(row['object_position_m']),
  object_velocity_m_s=tuple(row['object_velocity_m_s']),object_angular_velocity_rad_s=tuple(row['object_angular_velocity_rad_s']),
  support_gap_m=float(row['support_gap_m']),minimum_tool_surface_gap_m=float(row['tool_minimum_surface_gap_m']),
  finger_contact_counts=tuple(row['finger_contact_counts']),finger_adhesion_magnitudes_n=tuple(row['finger_adhesion_forces_n']),
  physics_QA_passed=row['collector_geometry_diagnostic']['minimum_outer_CAD_gap_m']>=-1e-7)

def collect(bridge,entry,settings):
 seed=entry['episode_seed'];split=entry['split'];out=D/'episodes'/str(seed);out.mkdir(parents=True,exist_ok=False)
 teacher=CollectionTeacher(settings);frames=[];actions=[];rewards=[];rows=[];error=None;complete_stages=False
 record=dict(episode_id=str(seed),split=split,collector_source_sha256=sha(D/'rgb_full_task_collection_teacher.py'),
  collector_type='training_only_nonprivileged_RGB_visual_servo',started_epoch=time.time(),scope='full task data collection; not learned-model evaluation')
 try:
  bridge.plan['split']=split
  observation=bridge.reset(seed);initial=endpoint_row(bridge,bridge.last_diagnostic)
  context=bridge.endpoint_context();tracker=ScalarRewardTracker(source_position_m=context['source_center_m'],goal_position_m=context['goal_center_m'],
   spec=RewardSpec(failure_weight=0.,contract='full-task-collector-scalar-reward-v1-native-QA-diagnostic-only'))
  frames.append(public_cpu(observation));torch.save(frames[-1],out/'initial-public-observation.pt');previous=reward_state(initial)
  with (out/'teacher-trace.jsonl').open('a') as trace:
   for control in range(300):
    action,teacher_record=teacher.act(observation)
    trace.write(json.dumps(teacher_record)+chr(10));trace.flush()
    before_ticks=bridge.env.physics_ticks
    diagnostic=bridge.env.step(action)
    if bridge.env.physics_ticks-before_ticks!=400:raise RuntimeError('Actual4000Hz integration was not retained')
    bridge.control+=1;bridge.last_diagnostic=diagnostic
    observation=bridge.adapter.observe(bridge.env)
    row=endpoint_row(bridge,diagnostic);rows.append(row);current=reward_state(row)
    rewards.append(tracker.transition(previous,current,action));previous=current
    actions.append(torch.as_tensor(action.copy(),dtype=torch.float32));frames.append(public_cpu(observation))
    save(out/'STATUS.json',dict(phase='collecting_actual_full_task',episode_id=seed,split=split,
     executed_controls=len(actions),captured_frames=len(frames),teacher_stage=teacher.stage,epoch=time.time(),private_endpoint_to_teacher=False))
    status(phase='collecting_actual_full_task',current_episode=seed,current_split=split,actual_controls=len(actions),teacher_stage=teacher.stage)
    # A fixed dwell after the visible release/withdrawal stages ends TRAIN
    # recording. This does not read the private endpoint or report model SR.
    if teacher.stage=='settle' and teacher.elapsed>=12:
     complete_stages=True;break
    if teacher.stage=='withdraw_failed' and teacher.elapsed>=20:break
 except Exception as exc:error=repr(exc);record['traceback']=traceback.format_exc()
 if rows:
  protocol=CubeEndpointProtocol(decisions=len(rows))
  endpoint=evaluate_cube_episode(rows,protocol=protocol,**context)
 else:endpoint=dict(success=False,complete=False,reason='no_actual_task_controls')
 success=bool(error is None and complete_stages and endpoint.get('success'))
 record.update(actual_controls=len(actions),RGB_frames=len(frames),complete_grasp_place_stages_attempted=complete_stages,
  success=success,endpoint=endpoint,error=error,ended_epoch=time.time(),
  collection_termination='Public RGB/controller stage plus12control dwell, max300; private evaluator is post hoc only',
  formal_300_control_SR_claim=False,physics_hz=4000,geometry_QA_sample_hz=10)
 if frames:
  observations={k:torch.cat([f[k] for f in frames],0) for k in frames[0]}
  data=dict(observations=observations,actions=torch.stack(actions) if actions else torch.empty(0,5),
   rewards=torch.tensor(rewards,dtype=torch.float32).reshape(-1,1),labels={})
  shard=out/('episode-'+str(seed)+'.pt');tmp=shard.with_suffix('.pending');torch.save(data,tmp);tmp.replace(shard)
  record.update(shard=str(shard),shard_sha256=sha(shard),training_fields=list(data),actual_full_observation_action_alignment=len(frames)==len(actions)+1)
  assert all(len(v)==len(actions)+1 for v in observations.values())
 with gzip.open(out/'private-endpoint-rows.json.gz','wt') as f:json.dump(rows,f)
 save(out/'RESULT.json',record);save(out/'STATUS.json',dict(phase='complete_actual_collection_episode',**record))
 return record

bridge=None;lease=None
try:
 import fcntl,subprocess
 plan=read(D/'plan.json');contract=read(D/'COLLECTION_PROTOCOL.json');catalogue=read(D/'reset-catalogue.json')
 for key in ['framework','runtime','model_source']:
  verify_source(plan[key]);sys.path.insert(0,plan[key]['path'])
 for name,digest in read(D/'SOURCE_MANIFEST.json')['files'].items():assert sha(D/name)==digest,name
 lease=Path(plan['native_queue_lock']).open('a+')
 status(phase='waiting_exclusive_native_GPU_for_full_task_collection')
 deadline=time.time()+3600
 while time.time()<deadline:
  try:
   fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
   if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
   fcntl.flock(lease,fcntl.LOCK_UN)
  except BlockingIOError:pass
  time.sleep(5)
 else:raise TimeoutError('Priority data collection could not acquire its native GPU')
 status(phase='initializing_persistent_native_SDK')
 module=import_file('full_task_training_native_bridge',plan['native_bridge'])
 bridge=module.create_bridge(plan=dict(plan,_outer_device_lease_held=True,_model_config=read(D/'model-config.json')),output=D/'native')
 from static_native_properties_v1 import install as static_properties
 static_properties(bridge)
 # Only monitoring changes: original tick/force/controller physics retained.
 bridge.env._physics_tick=bridge._tick
 bridge.env.cfg=dataclasses.replace(bridge.env.cfg,physics_rate_contact_audit=False)
 settings=Settings(**contract['teacher_settings']);entries=catalogue['episodes'];all_records=[];success_count=0;development_success=False
 for entry in entries:
  if entry['split']=='collector_development' and development_success:continue
  if entry['split']!='collector_development' and not development_success:
   status(phase='collector_requires_RGB_servo_revision_before_train_collection',records=all_records,
    actual_successful_training_episodes=0);break
  if entry['split']=='train' and success_count>=contract['target_successful_training_episodes']:continue
  record=collect(bridge,entry,settings);all_records.append(record)
  if entry['split']=='collector_development' and record['success']:development_success=True
  if entry['split']=='train' and record['success']:success_count+=1
  dataset=dict(schema='qawm-full-task-RGB-servo-data-v1',episodes=all_records,
   actual_successful_training_episodes=success_count,all_failures_retained=True,formal_model_SR_claim=False,
   collection_protocol_sha256=sha(D/'COLLECTION_PROTOCOL.json'),current_frozen_training_dataset_mutated=False,
   same_dataset_required_for_all_main_baseline_and_ablation_methods=True)
  save(D/'DATASET_PROGRESS.json',dataset)
  status(phase='completed_actual_collection_episode',current_episode=entry['episode_seed'],actual_successful_training_episodes=success_count,
   actual_completed_episodes=len(all_records),development_success=development_success,
   actual_failed_training_attempts=sum(r['split']=='train' and not r['success'] for r in all_records))
 else:status(phase='frozen_collection_catalogue_exhausted',actual_successful_training_episodes=success_count,actual_completed_episodes=len(all_records))
except BaseException as error:status(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if bridge is not None:bridge.close()
 if lease is not None:
  import fcntl
  fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
