from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 name='grasp_single_train_trace_v2.py';s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,json,subprocess
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(G/'grasp_single_train_trace_v2.py')],
    env=env,cwd=str(P),stdout=(G/'single-train-trace-v2.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='CPU-only one successful TRAIN trajectory replay',new_data=0,training_interrupted=False)))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
