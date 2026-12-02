from pathlib import Path
import hashlib,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:s.get('/opt/qawm-contact/round11/full-task-fixed10-matched-v1/labels/episode-202611030002-labels.pt',str(H/'one-train-RGB-fit-labels.pt'))
finally:s.close();c.close()
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['one-train-RGB-fit-labels.pt','grasp_RGB_fit_physics_counterfactual_v6.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,json,subprocess
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','600',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(G/'grasp_RGB_fit_physics_counterfactual_v6.py')],
    env=env,cwd=str(P),stdout=(G/'RGB-fit-physics-counterfactual-v6.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='CPU TRAIN-only perception/physics isolation, not model evaluation')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
