from pathlib import Path
import shlex,json
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
 for remote,name in [(R+'/full-task-60substep-data-v1/native_bridge_600Hz.py','fixed10-600Hz-bridge.py'),
  (R+'/M0-H5-success-priority-native-v1/package/episode_runner.py','fixed10-episode-runner.py'),
  (R+'/M0-H5-success-priority-native-v1/package/static_native_properties_v1.py','fixed10-static-native-properties.py')]:
  try:s.get(remote,str(H/name))
  except OSError as e:print(str(e),remote)
finally:s.close();c.close()
c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import json,os,subprocess,time
D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
v=json.loads((D/'DATA_PREPARATION_STATUS.json').read_text());out={'data':{k:v.get(k) for k in ['phase','training_episode_count','observations','actions','error']}}
if (D/'DATA_READY.json').exists():
 actors=[]
 for gpu in [0,1]:
  state=json.loads((D/('OWNER_GPU'+str(gpu)+'.json')).read_text())
  if state['phase']=='failed':
   p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'fixed10_training_owner.py'),str(gpu)],env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/('owner-GPU'+str(gpu)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
   actors.append(dict(gpu=gpu,pid=p.pid))
 out['restarted_actual_owners']=actors
 (D/'DATA_READY_TRAINING_RESTART.json').write_text(json.dumps(dict(actors=actors,epoch=time.time()),indent=2))
print(json.dumps(out))'''
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=25))
finally:c.close()
