"""Replace unproductive collection retries with bilateral gripping and durable RGB chunks."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R+'/full-task-RGB-servo-cohort-v2';D=R+'/full-task-RGB-servo-cohort-v3'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    with s.open(OLD+'/worker0/run_rgb_full_task_collection.py') as f:driver=f.read().decode()
    driver=driver.replace('import dataclasses,gzip,hashlib,importlib.util,json,os,signal,sys,time,traceback',
        'import cProfile,dataclasses,gzip,hashlib,importlib.util,io,json,os,pstats,signal,sys,time,traceback')
    driver=driver.replace('rows=[];error=None;complete_stages=False','rows=[];error=None;complete_stages=False;interrupted_episode=False',1)
    old="    diagnostic=bridge.env.step(action)"
    new="""    physics_started=time.monotonic()
    if not getattr(bridge,'_collection_physics_profile_captured',False):
     profile=cProfile.Profile();diagnostic=profile.runcall(bridge.env.step,action)
     stream=io.StringIO();pstats.Stats(profile,stream=stream).sort_stats('cumulative').print_stats(30)
     (bridge.output/'physics-first-control-profile.txt').write_text(stream.getvalue())
     bridge._collection_physics_profile_captured=True
    else:diagnostic=bridge.env.step(action)
    physics_wall_s=time.monotonic()-physics_started"""
    assert driver.count(old)==1;driver=driver.replace(old,new,1)
    old="    status(phase='collecting_actual_full_task',current_episode=seed,current_split=split,actual_controls=len(actions),teacher_stage=teacher.stage)"
    new="""    status(phase='collecting_actual_full_task',current_episode=seed,current_split=split,actual_controls=len(actions),teacher_stage=teacher.stage,last_physics_control_wall_s=physics_wall_s)
    if len(actions)%10==0:
     chunks=out/'public-chunks';chunks.mkdir(exist_ok=True);first=len(actions)-10
     sample=dict(first_control_index=first,
      observations={k:torch.cat([f[k] for f in frames[first:len(actions)+1]],0) for k in frames[0]},
      actions=torch.stack(actions[first:]),rewards=torch.tensor(rewards[first:],dtype=torch.float32).reshape(-1,1),labels={})
     chunk=chunks/('controls-'+str(first)+'-'+str(len(actions))+'.pt');pending=chunk.with_suffix('.pending')
     torch.save(sample,pending);pending.replace(chunk)"""
    assert driver.count(old)==1;driver=driver.replace(old,new,1)
    old=" except Exception as exc:error=repr(exc);record['traceback']=traceback.format_exc()"
    new=""" except BaseException as exc:
  error=repr(exc);record['traceback']=traceback.format_exc();interrupted_episode=isinstance(exc,(KeyboardInterrupt,SystemExit))
  if interrupted_episode:
   T=min(len(actions),len(rows),len(rewards),max(0,len(frames)-1))
   actions=actions[:T];rows=rows[:T];rewards=rewards[:T];frames=frames[:T+1]
 record['interrupted_episode']=interrupted_episode"""
    assert driver.count(old)==1;driver=driver.replace(old,new,1)
    old="  status(phase='completed_actual_collection_episode',current_episode=entry['episode_seed'],actual_successful_training_episodes=success_count,"
    assert driver.count(old)==1
    # Stop only after the interrupted public shard/result has been committed.
    anchor="   actual_failed_training_attempts=sum(r['split']=='train' and not r['success'] for r in all_records))"
    assert driver.count(anchor)==1
    driver=driver.replace(anchor,anchor+"\n  if record.get('interrupted_episode'):break",1)
    compile(driver,'durable_full_task_collection.py','exec')
    owner=(HERE/'parallel_full_task_collection_owner.py').read_text(encoding='utf-8')
    start=owner.index("  first=R/'full-task-RGB-servo-data-v1'")
    stop=owner.index("  lock_path=",start)
    owner=owner[:start]+"  previous=None\n"+owner[stop:]
    old="""    if len(train)>=4 and success==0:
     pause=D/'PAUSE_BETWEEN_EPISODES.json'
     if not pause.exists():pause.write_text(json.dumps(dict(reason='First4actual training attempts contain no complete task success; adjust RGB collector before more collection',epoch=time.time()),indent=2))"""
    new="""    ack_path=D/'REVIEW_ACKNOWLEDGEMENT.json';ack=read(ack_path) if ack_path.exists() else {}
    reviewed=int(ack.get('reviewed_training_attempts',0))
    recent=train[reviewed:]
    if len(recent)>=4 and not any(r['success'] for r in recent):
     pause=D/'PAUSE_BETWEEN_EPISODES.json'
     if not pause.exists():pause.write_text(json.dumps(dict(reason='Four newly completed TRAIN attempts have no actual full-task success',reviewed_training_attempts=reviewed,actual_completed_training_attempts=len(train),epoch=time.time()),indent=2))"""
    assert owner.count(old)==1;owner=owner.replace(old,new,1)
    compile(owner,'complete_task_cohort_owner.py','exec')
    code=r'''from pathlib import Path
import json,shutil
D=Path(DEST);old=Path(OLD)
assert not (D/'DEPLOY.json').exists() and not (D/'worker0').exists();(D/'releases').mkdir(parents=True,exist_ok=True)
for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','model-config.json']:
 shutil.copy2(old/name,D/name)
if not (D/'package').exists():shutil.copytree(old/'package',D/'package')
for name in ['parent-base-plan.json','parent-COLLECTION_PROTOCOL.json','parent-reset-catalogue.json']:shutil.copy2(old/name,D/name)
print('prepared')
'''.replace('DEST',repr(D)).replace('OLD',repr(OLD))
    execute(c,'python3 -c '+shlex.quote(code),timeout=30)
    for name,text in [('run_rgb_full_task_collection.py',driver),('parallel_full_task_collection_owner.py',owner)]:
        with s.open(D+'/'+name,'w') as f:f.write(text)
    s.put(str(HERE/'rgb_full_task_collection_teacher_v4.py'),D+'/releases/rgb_teacher_v4.py')
    code=r'''from pathlib import Path
import hashlib,json,os,signal,shutil,subprocess,time
D=Path(DEST);old=Path(OLD);P=Path(PROJECT);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+chr(10))
release=D/'releases/rgb_teacher_v4.py'
active=dict(path=str(release),sha256=sha(release),controller_settings_overrides=dict(close_aperture_m=40e-6,
 lift_m=30e-6,retreat_m=60e-6,contact_speed_m_s=80e-6,approach_speed_m_s=180e-6,maximum_retries=1),
 role='Nonprivileged RGB visual-servo TRAIN-data teacher, not learned model result',
 native_force_physics_CAD_unchanged=True,each_jaw_must_show_loaded_robot_tracking_error=True,
 reason='A48um target leaves little margin for RGB center error;40um command allows both force-limited jaws to contact. Real30nN force limit remains unchanged.',epoch=time.time())
save(D/'ACTIVE_TEACHER.json',active)
base=json.loads((D/'parent-base-plan.json').read_text());catalogue=json.loads((D/'parent-reset-catalogue.json').read_text());contract=json.loads((D/'parent-COLLECTION_PROTOCOL.json').read_text())
entries=catalogue['episodes'];train=[x for x in entries if x['split']=='train'];validation=[x for x in entries if x['split']=='validation']
import numpy as np
rng=np.random.default_rng(202611023)
newtrain=[];newval=[]
for i,row in enumerate(train):
 x=dict(row);x['reset_kwargs']=dict(row['reset_kwargs']);x['episode_seed']=202611023001+i
 # All starts remain ungrasped. Only TRAIN approach/opening curricula change.
 x['reset_kwargs']['hand_offset_m']=list(x['reset_kwargs']['hand_offset_m']);x['reset_kwargs']['hand_offset_m'][2]=float(rng.uniform(40e-6,70e-6) if i<100 else rng.uniform(250e-6,350e-6))
 x['reset_kwargs']['aperture_m']=float(rng.uniform(70e-6,90e-6));newtrain.append(x)
for i,row in enumerate(validation):
 x=dict(row);x['episode_seed']=202611024001+i;newval.append(x)
contract.update(schema='qawm-durable-bilateral-full-task-collection-v3',target_successful_training_episodes=100,
 max_training_attempts=200,validation_attempts=20,teacher_settings=dict(contract['teacher_settings'],**active['controller_settings_overrides']),
 source_native_physics_hz=4000,source_force_limit_n=3e-8,original_CAD_solver_or_model_modules_removed=False,
 public_chunk_actions=10,interrupted_completed_control_samples_preserved=True,
 collection_reset_curriculum='First100 TRAIN starts40-70um above grasp reference; later TRAIN250-350um; initial opening70-90um. No initial grasp.',
 nominal_final_evaluation_reset_or_metric_changed=False,first_control_CPU_profiling_for_throughput=True)
helpers=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','run_rgb_full_task_collection.py']
for slot in [0,1]:
 w=D/('worker'+str(slot));w.mkdir();(w/'package').symlink_to(D/'package',target_is_directory=True)
 for name in helpers:shutil.copy2(D/name,w/name)
 shutil.copy2(release,w/'rgb_full_task_collection_teacher.py');shutil.copy2(D/'model-config.json',w/'model-config.json')
 tr=newtrain[slot::2];va=newval[slot::2];ordered=[]
 for j,row in enumerate(tr):
  ordered.append(row)
  if (j+1)%10==0:ordered.append(va[(j+1)//10-1])
 reset=dict(catalogue,episodes=ordered);save(w/'reset-catalogue.json',reset)
 save(w/'reset-contract.json',dict(schema='qawm-ungrasped-bilateral-train-curriculum-v3',catalogue_sha256=sha(w/'reset-catalogue.json'),
  camera_condition_sha256=base['sensor_contract']['sha256'],nominal_final_resets_changed=False,heldout_test_IDs_used=False))
 plan=dict(base,split='train',decisions=300,episode_seeds=[x['episode_seed'] for x in ordered],
  reset_catalogue=dict(path=str(w/'reset-catalogue.json'),sha256=sha(w/'reset-catalogue.json')),
  reset_contract=dict(path=str(w/'reset-contract.json'),sha256=sha(w/'reset-contract.json')))
 save(w/'plan.json',plan);save(w/'COLLECTION_PROTOCOL.json',contract)
 save(w/'SOURCE_MANIFEST.json',dict(schema='qawm-durable-full-task-source-v3',files={n:sha(w/n) for n in helpers+['rgb_full_task_collection_teacher.py']}))
save(D/'SOURCE_MANIFEST.json',dict(schema='qawm-bilateral-complete-task-cohort-v3',owner_sha256=sha(D/'parallel_full_task_collection_owner.py'),initial_teacher=active,
 target_successful_train_total=200,validation_attempts_total=40,public_chunk_actions=10,all_native_physics_values_retained=True))
oldstatus=json.loads((old/'STATUS.json').read_text());pid=int(oldstatus['pid']);cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists() and str(old/'parallel_full_task_collection_owner.py').encode() in cmd.read_bytes().split(bytes([0])):
 partial=[]
 for w in [old/'worker0',old/'worker1']:
  st=json.loads((w/'STATUS.json').read_text());ep=w/'episodes'/str(st.get('current_episode'));trace=ep/'teacher-trace.jsonl'
  partial.append(dict(status=st,trace_sha256=sha(trace) if trace.exists() else None,
   scope='Interrupted collection attempt, not completed grasp/place data; old v2 worker held intermediate RGB in RAM',
   initial_public_RGB_and_action_trace_preserved=True,uncommitted_intermediate_RGB_lost_on_old_worker_shutdown=True))
 save(old/'INTERRUPTED_INCOMPLETE_RETRIES.json',dict(reason='Switch to bilateral force-limited grip, shorter ungrasped approach and durable10-step RGB chunks',attempts=partial,epoch=time.time()))
 os.kill(pid,signal.SIGTERM)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'parallel_full_task_collection_owner.py')+'"'])
proc=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=proc.pid,root=str(D),source_manifest_sha256=sha(D/'SOURCE_MANIFEST.json'),physics_hz=4000,
 native_grip_force_n=3e-8,target_successful_train=200,actual_successful_train=0,old_owned_incomplete_retries_interrupted=True,
 architecture_changed=False,nominal_final_resets_changed=False,epoch=time.time());save(D/'DEPLOY.json',receipt);print(json.dumps(receipt))
'''.replace('DEST',repr(D)).replace('OLD',repr(OLD)).replace('PROJECT',repr(P))
    value=json.loads(execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=40))
    (HERE/'FULL_TASK_COHORT_V3_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value))
finally:s.close();c.close()
