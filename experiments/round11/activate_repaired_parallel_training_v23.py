from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import os,json,time,signal,subprocess,hashlib
B=Path('/opt/qawm-contact');old=B/'round11/full-task-fixed10-matched-v1';N=B/'round11/fixed10-grasp-repaired-v2'
assert (N/'REPAIRED_TRAINING_PROTOCOL.json').exists();assert not (N/'ACTIVATION.json').exists()
record=dict(reason='Keep complete M0/A2 architecture and ten data episodes, migrate from diagnosed defective contact time stepping',previous=[],new=[],epoch=time.time())
for gpu in [0,1]:
 state=json.loads((old/('OWNER_GPU'+str(gpu)+'.json')).read_text());pid=state['pid'];child=state.get('child_pid')
 cmd=Path('/proc')/str(pid)/'cmdline'
 if not cmd.exists():record['previous'].append(dict(gpu=gpu,status=state,already_exited=True));continue
 assert b'fixed10_interleaved_training_owner.py' in cmd.read_bytes() and str(old).encode() in cmd.read_bytes()
 record['previous'].append(dict(gpu=gpu,status=state,old_checkpoints_and_counts_preserved=True))
 os.kill(pid,signal.SIGSTOP)
 if child:
  target=Path('/proc')/str(child)/'cmdline'
  if target.exists():
   content=target.read_bytes();assert b'run_canonical_backend.py' in content and str(old).encode() in content
   os.kill(child,signal.SIGINT);deadline=time.time()+15
   while target.exists() and time.time()<deadline:time.sleep(.1)
   if target.exists():os.kill(child,signal.SIGTERM)
 os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 deadline=time.time()+10
 while cmd.exists() and time.time()<deadline:time.sleep(.1)
env=dict(os.environ,PYTHONPATH=str(B/'source-v4-kernel5')+':'+str(B),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
for gpu in [0,1]:
 p=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(N/'fixed10_interleaved_training_owner.py'),str(gpu)],
  env=env,cwd=str(B),stdout=(N/('owner-gpu'+str(gpu)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 record['new'].append(dict(gpu=gpu,owner_pid=p.pid,variant='M0' if gpu==0 else 'A2'))
(N/'ACTIVATION.json').write_text(json.dumps(record,indent=2));(old/'REPLACED_BY_CORRECTED_BACKEND.json').write_text(json.dumps(record,indent=2))
doc=B/'source-v4-kernel5/Mini/doc';doc.mkdir(parents=True,exist_ok=True)
(doc/'fixed10_corrected_parallel_training_20261102.json').write_text(json.dumps(record,indent=2))
print(json.dumps(dict(new=record['new'],all_original_checkpoints_preserved=True,corrected_recipe=str(N/'REPAIRED_TRAINING_PROTOCOL.json'),new_data=0,formal_SR=None)))
'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=80))
 (H/'REPAIRED_PARALLEL_TRAINING_ACTIVATION_V23.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
