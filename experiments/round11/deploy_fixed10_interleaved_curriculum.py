from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 s.put(str(H/'fixed10_interleaved_training_owner.py'),A+'/fixed10_interleaved_training_owner.py')
 code=r'''from pathlib import Path
import json,os,signal,subprocess,time
D=Path(__ROOT__);owned=[]
for gpu in [0,1]:
 state=json.loads((D/('OWNER_GPU'+str(gpu)+'.json')).read_text())
 for pid,entry in [(state['pid'],D/'fixed10_training_owner.py'),(state.get('child_pid'),D/'entry/train_full_joint.py')]:
  if not pid:continue
  q=Path('/proc')/str(pid)/'cmdline'
  if q.exists() and str(entry).encode() in q.read_bytes().split(bytes([0])):
   owned.append(dict(pid=pid,cmd=q.read_bytes().replace(bytes([0]),b' ').decode()));os.kill(pid,signal.SIGTERM)
deadline=time.time()+15
while time.time()<deadline:
 live=[a for a in owned if (Path('/proc')/str(a['pid'])/'cmdline').exists() and (Path('/proc')/str(a['pid'])/'cmdline').read_bytes()]
 if not live:break
 time.sleep(.25)
for a in live:
 q=Path('/proc')/str(a['pid'])/'cmdline'
 if q.exists() and q.read_bytes().replace(bytes([0]),b' ').decode()==a['cmd']:os.kill(a['pid'],signal.SIGKILL)
amendment=dict(schema='fixed10-common-interleaved-curriculum-v1',schedule=[[1,100],[5,10],[10,10],[5,100],[10,100]],
 final_actual_targets=dict(H1=100,H5=100,H10=100),same10_training_episodes_and_full_joint_loss=True,
 trainer_entry_architecture_optimizer_and_dataset_unchanged=True,
 reason='Publish actual short multi-step-trained checkpoints earlier while retaining the full final training budget',
 old_owners_preserved=owned,epoch=time.time())
(D/'CURRICULUM_AMENDMENT.json').write_text(json.dumps(amendment,indent=2))
actors=[]
for gpu in [0,1]:
 p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'fixed10_interleaved_training_owner.py'),str(gpu)],
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=(D/('interleaved-owner-GPU'+str(gpu)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 actors.append(dict(gpu=gpu,pid=p.pid))
v=dict(actors=actors,amendment=amendment,root=str(D),epoch=time.time());(D/'INTERLEAVED_TRAINING_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('__ROOT__',repr(A))
 output=execute(c,'python3 -c '+shlex.quote(code),timeout=35)
 v=json.loads(output.strip().splitlines()[-1]);(H/'FIXED10_INTERLEAVED_TRAINING_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
