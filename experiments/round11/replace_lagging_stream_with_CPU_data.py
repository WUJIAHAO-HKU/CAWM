"""Keep the advanced GPU stream; replace the lagging SDK with a CPU-physics stream.

CPU collection first needs one genuinely complete development task, then uses
new disjoint TRAIN/validation IDs in the same resident SDK. Original physical
parameters stay unchanged; CPU backend is explicit provenance.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
C=R+'/full-task-RGB-servo-cohort-v3';OLD=R+'/full-task-CPU-physics-throughput-dev-v1';D=R+'/full-task-CPU-physics-data-v2'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    with s.open(OLD+'/run_rgb_full_task_collection.py') as f:driver=f.read().decode()
    anchor="  if entry['split']=='collector_development' and development_success:continue"
    assert driver.count(anchor)==1
    driver=driver.replace(anchor,anchor+"\n  if entry['split']!='collector_development' and not development_success:\n   status(phase='CPU_development_task_not_completed_no_TRAIN_collected',actual_successful_training_episodes=0);break",1)
    compile(driver,'CPU_full_task_data_v2.py','exec')
    code=r'''from pathlib import Path
import shutil
D=Path(DEST);old=Path(OLD);assert not D.exists();D.mkdir()
(D/'package').symlink_to(old/'package',target_is_directory=True)
for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','model-config.json','COLLECTION_PROTOCOL.json','rgb_full_task_collection_teacher.py','CPU_native_bridge.py']:
 shutil.copy2(old/name,D/name)
print('prepared')
'''.replace('Path(DEST)','Path('+repr(D)+')').replace('Path(OLD)','Path('+repr(OLD)+')')
    execute(c,'python3 -c '+shlex.quote(code),timeout=20)
    with s.open(D+'/run_rgb_full_task_collection.py','w') as f:f.write(driver)
    code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
D=Path(DEST);cohort=Path(COHORT);old=Path(OLD);P=Path(PROJECT);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+chr(10))
plan=json.loads((old/'plan.json').read_text());base=json.loads((cohort/'worker0/reset-catalogue.json').read_text())
tr=[x for x in base['episodes'] if x['split']=='train'];va=[x for x in base['episodes'] if x['split']=='validation'];entries=[]
dev=dict(tr[0],episode_seed=202611026002,split='collector_development');entries.append(dev)
for i,row in enumerate(tr):
 entries.append(dict(row,episode_seed=202611027001+i,split='train'))
 if (i+1)%10==0:entries.append(dict(va[(i+1)//10-1],episode_seed=202611028001+(i+1)//10-1,split='validation'))
base['episodes']=entries;save(D/'reset-catalogue.json',base)
save(D/'reset-contract.json',dict(schema='qawm-CPU-PhysX-full-task-data-v2',catalogue_sha256=sha(D/'reset-catalogue.json'),camera_condition_sha256=plan['sensor_contract']['sha256'],initially_grasped=False,numerical_backend='CPU PhysX, original4kHz physical settings'))
plan.update(native_bridge=dict(path=str(D/'CPU_native_bridge.py'),sha256=sha(D/'CPU_native_bridge.py')),
 reset_catalogue=dict(path=str(D/'reset-catalogue.json'),sha256=sha(D/'reset-catalogue.json')),
 reset_contract=dict(path=str(D/'reset-contract.json'),sha256=sha(D/'reset-contract.json')),episode_seeds=[x['episode_seed'] for x in entries])
save(D/'plan.json',plan)
contract=json.loads((D/'COLLECTION_PROTOCOL.json').read_text());contract.update(target_successful_training_episodes=100,
 CPU_backend_explicit=True,successful_complete_development_task_required_before_TRAIN=True,
 same_native_dt_forces_CAD_and_solver_iterations=True,source_parent_cohort=str(cohort))
save(D/'COLLECTION_PROTOCOL.json',contract)
names=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','run_rgb_full_task_collection.py','rgb_full_task_collection_teacher.py']
save(D/'SOURCE_MANIFEST.json',dict(schema='qawm-CPU-complete-task-data-v2',files={n:sha(D/n) for n in names}))
st=json.loads((cohort/'worker0/STATUS.json').read_text());pid=int(st['pid']);p=Path('/proc')/str(pid)/'cmdline'
if p.exists() and str(cohort/'worker0/run_rgb_full_task_collection.py').encode() in p.read_bytes().split(bytes([0])):
 save(cohort/'LAGGING_STREAM_CPU_HANDOFF.json',dict(previous_state=st,owned_pid=pid,
  reason='Third SDK exceeded64GB; keep advanced GPU stream while replacing lagging GPU physics with same-parameter CPU PhysX trial',
  partial_public_shard_and_chunks_are_flushed_by_v3_worker=True,epoch=time.time()));os.kill(pid,signal.SIGTERM)
launcher=r''' + '"""' + r'''from pathlib import Path
import json,os,signal,subprocess,time
D=Path(__file__).resolve().parent;root=Path(COHORT);pid=OLDPID;deadline=time.time()+240
while time.time()<deadline:
 p=Path('/proc')/str(pid)/'cmdline'
 if not p.exists() or str(root/'worker0/run_rgb_full_task_collection.py').encode() not in p.read_bytes().split(bytes([0])):break
 time.sleep(3)
else:
 result=root/'worker0/episodes'/str(EPISODE)/'RESULT.json'
 if not result.exists():raise RuntimeError('Owned prior worker has not committed its interrupted public data; no forced handoff')
 p=Path('/proc')/str(pid)/'cmdline'
 if p.exists() and str(root/'worker0/run_rgb_full_task_collection.py').encode() in p.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGKILL)
 time.sleep(5)
command=COMMAND
cores=CORES
os.sched_setaffinity(0,set(cores))
os.execv('/bin/bash',['bash','-lc',command])
''' + '"""' + r'''
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"','export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export QAWM_COLLECTION_COHORT_ROOT="'+str(cohort)+'"','export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'run_rgb_full_task_collection.py')+'"'])
cores=sorted(os.sched_getaffinity(0))[-20:-12]
launcher=launcher.replace('Path(COHORT)','Path('+repr(str(cohort))+')').replace('OLDPID',repr(pid)).replace('EPISODE',repr(st['current_episode'])).replace('COMMAND',repr(command)).replace('CORES',repr(cores))
compile(launcher,'CPU_handoff.py','exec');(D/'CPU_handoff.py').write_text(launcher)
proc=subprocess.Popen(['python3','-u',str(D/'CPU_handoff.py')],stdout=(D/'worker.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=proc.pid,root=str(D),phase='waiting_committed_lagging_stream_handoff_then_CPU_startup',advanced_GPU_stream_interrupted=False,
 CPU_affinity=cores,first_development_episode=202611026002,target_successful_TRAIN=100,
 native_physics_hz=4000,native_grip_force_n=3e-8,numerical_backend='CPU PhysX; original physical parameters',
 no_model_architecture_change=True,actual_successful_TRAIN=0,epoch=time.time())
save(D/'DEPLOY.json',receipt);save(cohort/'REGISTERED_CPU_DATA_PARTICIPANT.json',receipt);print(json.dumps(receipt))
'''.replace('Path(DEST)','Path('+repr(D)+')').replace('Path(COHORT)','Path('+repr(C)+')').replace('Path(OLD)','Path('+repr(OLD)+')').replace('Path(PROJECT)','Path('+repr(P)+')')
    value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
    (HERE/'CPU_FULL_TASK_DATA_V2_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
finally:s.close();c.close()
