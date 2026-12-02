from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'grasp_long_segment_trace_v30.py'),G+'/grasp_long_segment_trace_v30.py')
 s.put(str(H/'residual_force_normalization_v30.py'),G+'/residual_force_normalization_v30.py')
 code=r'''from pathlib import Path
import subprocess,os,json
G=Path(GPATH);P=Path('/opt/data/private/qawm_assembly')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(G/'grasp_long_segment_trace_v30.py')],
env=env,cwd=str(P),stdout=(G/'long-segment-trace-v30.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='TRAIN-only full-architecture forecast trace, independent CPU, native rollout and two A100 trainers uninterrupted')))'''.replace('GPATH',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
