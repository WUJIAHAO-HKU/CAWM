from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'replay_contact_phase_observations.py'),N+'/replay_contact_phase_observations.py')
 code=r'''from pathlib import Path
import json,os,subprocess,time
D=Path(__ROOT__);rows=[]
for job in ['M0-H1-U10','M0-H1-U50']:
 p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'replay_contact_phase_observations.py'),job],
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=(D/('RGB_HISTORY_'+job+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 rows.append(dict(pid=p.pid,job=job,CPU_only=True))
print(json.dumps(dict(actors=rows,epoch=time.time())))'''.replace('__ROOT__',repr(N))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));(H/'CONTACT_PHASE_REPLAY_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
