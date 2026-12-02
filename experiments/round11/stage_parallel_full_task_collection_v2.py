"""Prepare two full-task data streams with original4kHz physics unchanged."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/full-task-RGB-servo-cohort-v2'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import json,shutil
R=Path(%r);D=Path(%r);old=R/'full-task-RGB-servo-data-v1'
assert not D.exists();(D/'releases').mkdir(parents=True)
for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','model-config.json']:
 shutil.copy2(old/name,D/name)
shutil.copytree(old/'package',D/'package')
for name in ['base-plan.json','COLLECTION_PROTOCOL.json','reset-catalogue.json']:shutil.copy2(old/name,D/('parent-'+name))
print('prepared')
'''%(R,D)
 execute(c,'python3 -c '+shlex.quote(code),timeout=30)
 s.put(str(HERE/'parallel_full_task_collection_owner.py'),D+'/parallel_full_task_collection_owner.py')
 s.put(str(HERE/'rgb_full_task_collection_teacher_v2.py'),D+'/releases/rgb_teacher_v2.py')
 text=(HERE/'run_rgb_full_task_collection.py').read_text(encoding='utf-8')
 old="    "
 anchor=" teacher=CollectionTeacher(settings);frames=[];actions=[];rewards=[];rows=[];error=None;complete_stages=False"
 replacement=""" cohort=Path(os.environ['QAWM_COLLECTION_COHORT_ROOT'])
 descriptor=read(cohort/'ACTIVE_TEACHER.json');policy_path=Path(descriptor['path']).resolve()
 assert (cohort/'releases').resolve() in policy_path.parents and sha(policy_path)==descriptor['sha256']
 name='RGB_collection_teacher_'+descriptor['sha256'][:16]
 if name not in sys.modules:
  spec=importlib.util.spec_from_file_location(name,policy_path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
 m=sys.modules[name];values=dataclasses.asdict(settings);values.update(descriptor.get('controller_settings_overrides',{}))
 teacher=m.CollectionTeacher(m.Settings(**values));frames=[];actions=[];rewards=[];rows=[];error=None;complete_stages=False"""
 assert text.count(anchor)==1;text=text.replace(anchor,replacement,1)
 text=text.replace("collector_source_sha256=sha(D/'rgb_full_task_collection_teacher.py'),", "collector_source_sha256=descriptor['sha256'],collector_controller_settings=values,")
 start=text.index(" lease=Path(plan['native_queue_lock']).open('a+')")
 stop=text.index(" status(phase='initializing_persistent_native_SDK')",start)
 replace=""" inherited=os.environ.get('QAWM_COLLECTION_LEASE_FD')
 if inherited is None:raise RuntimeError('A shared collection-cohort lease is required')
 fd=int(inherited);actual=os.fstat(fd);expected=os.stat(plan['native_queue_lock'])
 if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):raise RuntimeError('Wrong inherited collection lease')
 lease=os.fdopen(fd,'a+',closefd=False)
 fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
"""
 text=text[:start]+replace+text[stop:]
 text=text.replace(" if lease is not None:\n  import fcntl\n  fcntl.flock(lease,fcntl.LOCK_UN);lease.close()", " if lease is not None:lease.close()  # Parent exclusively owns the group lease.")
 old="""  if entry['split']!='collector_development' and not development_success:
   status(phase='collector_requires_RGB_servo_revision_before_train_collection',records=all_records,
    actual_successful_training_episodes=0);break
"""
 assert text.count(old)==1
 text=text.replace(old,"""  cohort=Path(os.environ['QAWM_COLLECTION_COHORT_ROOT'])
  while (cohort/'PAUSE_BETWEEN_EPISODES.json').exists():
   status(phase='waiting_recorded_RGB_teacher_revision_between_episodes',actual_successful_training_episodes=success_count)
   time.sleep(2)
""",1)
 compile(text,'parallel_full_task_worker.py','exec')
 with s.open(D+'/run_rgb_full_task_collection.py','w') as f:f.write(text)
 code=r'''from pathlib import Path
import hashlib,json,shutil,os,subprocess,time
D=Path(%r);P=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+chr(10))
release=D/'releases/rgb_teacher_v2.py';active=dict(path=str(release),sha256=sha(release),
 controller_settings_overrides=dict(contact_speed_m_s=80e-6,approach_speed_m_s=180e-6),
 role='Training data RGB-servo teacher, not learned model SR',source_observations='Public RGB/calibration/robot only')
save(D/'ACTIVE_TEACHER.json',active)
parent_plan=json.loads((D/'parent-base-plan.json').read_text());catalogue=json.loads((D/'parent-reset-catalogue.json').read_text())
contract=json.loads((D/'parent-COLLECTION_PROTOCOL.json').read_text())
contract.update(schema='qawm-two-independent-full-task-collection-v2',target_successful_training_episodes=100,max_training_attempts=200,
 validation_attempts=20,calibration_attempts=0,first_passed_collector_dev_episode_unlocks_TRAIN=False,
 data_validation='Each actual completed trajectory is independently scored after actions; no fake global readiness flag',
 concurrency='Two independent SDK worlds, one exclusively owned GPU lease; no deployed-model latency claim',
 active_policy_per_episode_recorded=True,current_model_architecture_or_native4kHz_physics_changed=False)
helper_names=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','run_rgb_full_task_collection.py']
for slot in [0,1]:
 w=D/('worker'+str(slot));w.mkdir();(w/'package').symlink_to(D/'package',target_is_directory=True)
 for name in helper_names:shutil.copy2(D/name,w/name)
 shutil.copy2(release,w/'rgb_full_task_collection_teacher.py');shutil.copy2(D/'model-config.json',w/'model-config.json')
 entries=[e for i,e in enumerate([x for x in catalogue['episodes'] if x['split']=='train']) if i%%2==slot]
 entries += [e for i,e in enumerate([x for x in catalogue['episodes'] if x['split']=='validation']) if i%%2==slot]
 reset=dict(catalogue,episodes=entries);save(w/'reset-catalogue.json',reset)
 reset_contract=dict(schema='qawm-full-task-parallel-collection-reset-v2',catalogue_sha256=sha(w/'reset-catalogue.json'),
  camera_condition_sha256=parent_plan['sensor_contract']['sha256'],all_resets_ungrasped=True,seed_partition_slot=slot,
  heldout_and_final_test_IDs_not_used=True)
 save(w/'reset-contract.json',reset_contract)
 plan=dict(parent_plan,split='train',decisions=300,episode_seeds=[e['episode_seed'] for e in entries],
  reset_catalogue=dict(path=str(w/'reset-catalogue.json'),sha256=sha(w/'reset-catalogue.json')),
  reset_contract=dict(path=str(w/'reset-contract.json'),sha256=sha(w/'reset-contract.json')))
 save(w/'plan.json',plan);save(w/'COLLECTION_PROTOCOL.json',contract)
 names=helper_names+['rgb_full_task_collection_teacher.py'];manifest=dict(schema='qawm-two-worker-collector-source-v2',files={n:sha(w/n) for n in names})
 save(w/'SOURCE_MANIFEST.json',manifest)
source=dict(schema='qawm-cohort-collection-v2-root-source',owner_sha256=sha(D/'parallel_full_task_collection_owner.py'),
 actual_root_policy_initial=active,physics_hz=4000,learned_model_architecture_changed=False,
 successful_training_target_total=200,validation_attempts_total=40,all_failures_retained=True)
save(D/'SOURCE_MANIFEST.json',source)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'parallel_full_task_collection_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),target_successful_train=200,actual_successful_train=0,
 source_manifest_sha256=sha(D/'SOURCE_MANIFEST.json'),waits_current_v1_episode_completion_before_handoff=True,
 next_workers=2,physics_hz=4000,learned_model_SR_claim=False,epoch=time.time());save(D/'DEPLOY.json',v);print(json.dumps(v))
'''%(D,P)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=40));(HERE/'PARALLEL_FULL_TASK_DATA_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
