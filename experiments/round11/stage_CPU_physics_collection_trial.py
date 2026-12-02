"""Try CPU PhysX for tiny-scene throughput while both GPU-physics streams continue.

This is a separate development trajectory, with unchanged4kHz/192-iteration
physical parameters. It is registered under the already owned collection GPU
lease (rendering only) and cannot survive that lease owner's lifetime.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
COHORT=R+'/full-task-RGB-servo-cohort-v3';D=R+'/full-task-CPU-physics-throughput-dev-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    with s.open(COHORT+'/worker0/run_rgb_full_task_collection.py') as f:driver=f.read().decode()
    start=driver.index(" inherited=os.environ.get('QAWM_COLLECTION_LEASE_FD')")
    stop=driver.index(" status(phase='initializing_persistent_native_SDK')",start)
    replacement=""" cohort=Path(os.environ['QAWM_COLLECTION_COHORT_ROOT'])
 leader=read(cohort/'STATUS.json');leader_pid=int(leader['pid'])
 leader_path=Path('/proc')/str(leader_pid)/'cmdline'
 if not leader_path.exists() or str(cohort/'parallel_full_task_collection_owner.py').encode() not in leader_path.read_bytes().split(bytes([0])):
  raise RuntimeError('The registered collection GPU lease owner is absent')
 inode=os.stat(plan['native_queue_lock']).st_ino
 rows=Path('/proc/locks').read_text().splitlines()
 if not any(str(leader_pid) in line.split() and (':'+str(inode)+' ') in line for line in rows):
  raise RuntimeError('The actual group lease is not held by its registered leader')
"""
    driver=driver[:start]+replacement+driver[stop:]
    anchor="   for control in range(300):"
    replacement=anchor+"\n    if not leader_path.exists() or str(cohort/'parallel_full_task_collection_owner.py').encode() not in leader_path.read_bytes().split(bytes([0])):\n     raise KeyboardInterrupt('Registered collection lease owner ended')"
    assert driver.count(anchor)==1;driver=driver.replace(anchor,replacement,1)
    # Independent backend provenance is explicit; physical conditions are not
    # silently called numerically identical across CPU and GPU PhysX.
    driver=driver.replace("record.update(actual_controls=len(actions),", "record.update(physics_numerical_backend='CPU PhysX; GPU cameras; separate development trial',actual_controls=len(actions),",1)
    compile(driver,'CPU_physics_collection_development.py','exec')
    code=r'''from pathlib import Path
import hashlib,json,shutil
D=Path(DEST);cohort=Path(COHORT)
assert not (D/'DEPLOY.json').exists();D.mkdir(exist_ok=True)
if not (D/'package').exists():(D/'package').symlink_to(cohort/'package',target_is_directory=True)
for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','model-config.json','COLLECTION_PROTOCOL.json']:
 shutil.copy2(cohort/'worker0'/name,D/name)
active=json.loads((cohort/'ACTIVE_TEACHER.json').read_text());shutil.copy2(active['path'],D/'rgb_full_task_collection_teacher.py')
plan=json.loads((cohort/'worker0/plan.json').read_text());src=Path(plan['native_bridge']['path']);text=src.read_text()
assert text.count('self.env=ArmBallEnv(cfg)')==1
text=text.replace('self.env=ArmBallEnv(cfg)',"self.env=ArmBallEnv(cfg,device='cpu')",1)
compile(text,'CPU_native_bridge.py','exec');(D/'CPU_native_bridge.py').write_text(text)
print('prepared')
'''.replace('Path(DEST)','Path('+repr(D)+')').replace('Path(COHORT)','Path('+repr(COHORT)+')')
    execute(c,'python3 -c '+shlex.quote(code),timeout=20)
    with s.open(D+'/run_rgb_full_task_collection.py','w') as f:f.write(driver)
    code=r'''from pathlib import Path
import hashlib,json,subprocess,time,os
D=Path(DEST);cohort=Path(COHORT);P=Path(PROJECT);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+chr(10))
plan=json.loads((cohort/'worker0/plan.json').read_text());catalogue=json.loads((cohort/'worker0/reset-catalogue.json').read_text())
entry=dict(catalogue['episodes'][0],episode_seed=202611026001,split='collector_development')
catalogue['episodes']=[entry];save(D/'reset-catalogue.json',catalogue)
save(D/'reset-contract.json',dict(schema='qawm-CPU-PhysX-throughput-development-v1',catalogue_sha256=sha(D/'reset-catalogue.json'),camera_condition_sha256=plan['sensor_contract']['sha256'],heldout_or_TRAIN_IDs_used=False))
plan.update(native_bridge=dict(path=str(D/'CPU_native_bridge.py'),sha256=sha(D/'CPU_native_bridge.py')),
 reset_catalogue=dict(path=str(D/'reset-catalogue.json'),sha256=sha(D/'reset-catalogue.json')),
 reset_contract=dict(path=str(D/'reset-contract.json'),sha256=sha(D/'reset-contract.json')),episode_seeds=[202611026001])
save(D/'plan.json',plan)
names=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','run_rgb_full_task_collection.py','rgb_full_task_collection_teacher.py']
save(D/'SOURCE_MANIFEST.json',dict(schema='qawm-CPU-backend-throughput-dev-v1',files={n:sha(D/n) for n in names}))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"','export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export QAWM_COLLECTION_COHORT_ROOT="'+str(cohort)+'"','export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'run_rgb_full_task_collection.py')+'"'])
cores=sorted(os.sched_getaffinity(0))[-4:]
p=subprocess.Popen(['taskset','--cpu-list',','.join(map(str,cores)),'bash','-lc',command],stdout=(D/'worker.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=p.pid,root=str(D),scope='CPU PhysX throughput development trial only, not TRAIN or learned-model SR',
 physics_hz=4000,grip_force_n=3e-8,geometry_force_timestep_and_iteration_config_changed=False,
 numerical_backend_changed=True,group_leader_pid=json.loads((cohort/'STATUS.json').read_text())['pid'],CPU_affinity=cores,epoch=time.time())
save(D/'DEPLOY.json',receipt);save(cohort/'REGISTERED_CPU_PHYSICS_DEVELOPMENT_PARTICIPANT.json',receipt);print(json.dumps(receipt))
'''.replace('Path(DEST)','Path('+repr(D)+')').replace('Path(COHORT)','Path('+repr(COHORT)+')').replace('Path(PROJECT)','Path('+repr(P)+')')
    value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
    (HERE/'CPU_PHYSICS_COLLECTION_DEV_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value))
finally:s.close();c.close()
