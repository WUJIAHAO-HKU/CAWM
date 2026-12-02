from pathlib import Path
import json,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'fixed10_native_evaluation_owner.py'),N+'/fixed10_native_evaluation_owner.py')
 code=r'''from pathlib import Path
import json,os,subprocess,time
D=Path(DEST);P=Path('/opt/data/private/qawm_assembly');assert not (D/'EVALUATION_DEPLOY.json').exists()
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),phase='automatic_actual_checkpoint_evaluation_queue_started',
 GPU='RTX4090',fixed10_training_only=True,paired_final_resets=32,search=dict(H=5,K=16,I=1),epoch=time.time())
(D/'EVALUATION_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(N)+')')
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));(H/'FIXED10_EVALUATION_QUEUE_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
child=subprocess.Popen([sys.executable,'-u',str(H/'relay_fixed10_trained_checkpoints.py')],cwd=str(H),
 stdout=(H/'fixed10-evaluation-relay.log').open('ab'),stderr=(H/'fixed10-evaluation-relay.err').open('ab'),creationflags=subprocess.CREATE_NO_WINDOW)
time.sleep(.5);assert child.poll() is None
(H/'FIXED10_EVALUATION_RELAY_DEPLOY.json').write_text(json.dumps(dict(pid=child.pid,epoch=time.time()),indent=2),encoding='utf-8');print(json.dumps(dict(relay_pid=child.pid)))

c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json,subprocess,os,time
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
ready=(D/'DATA_READY.json').exists();actors=[]
for gpu in [0,1]:
 p=D/('OWNER_GPU'+str(gpu)+'.json');state=json.loads(p.read_text())
 if ready and state['phase']=='failed':
  child=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'fixed10_training_owner.py'),str(gpu)],
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/('owner-GPU'+str(gpu)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
  actors.append(dict(gpu=gpu,pid=child.pid))
v=dict(data_ready=ready,restarted_owners=actors,epoch=time.time());(D/'DATA_READY_TRAINING_RESTART.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
finally:c.close()
