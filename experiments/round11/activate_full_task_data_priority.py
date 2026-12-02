"""Park owned downstream old-data queues and give native GPU to full-task data."""
from pathlib import Path
import hashlib,json,shlex,subprocess,time
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';D=R+'/full-task-RGB-servo-data-v1'
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'

def main():
 # No GPU trainer is interrupted. These owners are verified idle before park.
 a=connection('10.103.9.37',50791)
 try:
  code=r'''from pathlib import Path
import json,os,signal,time
T=Path(%r);B=T.parents[1]
read=lambda p:json.loads(Path(p).read_text())
assert read(T/'operations/QAT-owner-status.json')['phase']=='awaiting_matched_full_M0'
assert not (T/'QAT/seed0/calibration/status.json').exists() and not (T/'QAT/seed0/fit/status.json').exists()
paths=[T/'qat_owner_v12_float_entry_binding.py',B/'round11/remaining-ablations-shared-pretraining-v1/queue-source/remaining_ablation_owner.py',B/'round11/additional-seeds-joint-handoff-v1/additional_seed_joint_owner.py']
owned=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[x.decode() for x in p.read_bytes().split(bytes([0])) if x]
 except (OSError,UnicodeDecodeError):continue
 if any(str(path) in args for path in paths):owned.append(dict(pid=int(p.parent.name),argv=args))
for x in owned:
 if any(v.endswith('/remaining_ablation_owner.py') for v in x['argv']):
  assert read(B/'round11/remaining-ablations-shared-pretraining-v1/QUEUE_STATUS.json')['phase']=='waiting_actual_A2_completion_and_GPU1_teardown'
 if any(v.endswith('/additional_seed_joint_owner.py') for v in x['argv']):
  gpu=x['argv'][x['argv'].index('--gpu')+1];assert read(B/'round11/additional-seeds-joint-handoff-v1'/('GPU'+gpu+'-STATUS.json'))['phase']=='waiting_actual_primary_completion_and_own_seed_resources'
value=dict(reason='User prioritizes collecting complete successful grasp/place trajectories before further old-data fitting/QAT',
 parked_owned_waiting_processes=owned,primary_M0_A2_trainers_interrupted=False,any_formal_QAT_updates=0,epoch=time.time())
(T/'operations/FULL_TASK_DATA_PRIORITY_QUEUE_PARK.json').write_text(json.dumps(value,indent=2))
for x in owned:os.kill(x['pid'],signal.SIGTERM)
print(json.dumps(value))
'''%T
  parked=json.loads(execute(a,'python3 -c '+shlex.quote(code),timeout=30))
 finally:a.close()
 # The complete-teacher native handoff also waits for the data revision.
 watcher=json.loads((HERE/'COMPLETED_NATIVE_V17_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
 assert watcher['phase'] in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']
 pid=int(watcher['pid']);command=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v17.py')) {throw 'Watcher identity changed'};Stop-Process -Id "+str(pid)+" -ErrorAction Stop;}")
 subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
 n=connection('219.223.181.7',25118)
 try:
  code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
P=Path(%r);R=Path(%r);D=Path(%r);read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,digest in read(D/'SOURCE_MANIFEST.json')['files'].items():assert sha(D/name)==digest,name
expected=[R/'M0-H5-full-task-recording-native-v1/run_full_task_recording_owner.py',R/'native-CPU-grounding-offload-v1/native_CPU_grounding_owner.py',R/'M0-H5-success-priority-native-v1/run_H5_native_development_owner.py']
owned=[]
for target in expected:
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=[x.decode() for x in p.read_bytes().split(bytes([0])) if x]
  except (OSError,UnicodeDecodeError):continue
  if str(target) in args:owned.append(dict(pid=int(p.parent.name),argv=args))
snapshot=read(R/'M0-H5-success-priority-native-v1/seed202610902/status.json')
cutoff=dict(reason='Owned development inference yields GPU to high-priority complete-task TRAIN-data collection',
 interrupted_owned_processes=owned,actual_prior_development_state=snapshot,old_data_and_checkpoints_preserved=True,formal_SR=None,epoch=time.time())
(D/'PRIORITY_RESOURCE_HANDOFF.json').write_text(json.dumps(cutoff,indent=2))
(R/'M0-H5-success-priority-native-v1/FULL_TASK_DATA_PRIORITY_CUTOFF.json').write_text(json.dumps(cutoff,indent=2))
for x in owned:os.kill(x['pid'],signal.SIGTERM)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'run_rgb_full_task_collection.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'collector.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),source_manifest_sha256=sha(D/'SOURCE_MANIFEST.json'),protocol_sha256=sha(D/'COLLECTION_PROTOCOL.json'),
 actual_successful_complete_task_episodes_at_launch=0,mode='RGB_visual_servo_training_data_teacher_not_model_SR',
 primary_A100_trainers_interrupted=False,epoch=time.time())
(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(dict(deployment=v,resource_handoff=cutoff)))
'''%(P,R,D)
  native=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=40))
 finally:n.close()
 result=dict(A100_waiting_queues=parked,native=native,parked_native_complete_teacher_watcher=watcher,
  user_priority='Complete successful full-task data first',primary_M0_A2_training_kept=True)
 (HERE/'FULL_TASK_DATA_PRIORITY_ACTIVE.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
