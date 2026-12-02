from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import os,json,subprocess
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_single_train_trace_v2.py').read_text().replace("'SINGLE_TRAIN_TRACE_STATUS.json'","'SINGLE_TRAIN_PREDICTION_STATUS.json'").replace("'SINGLE_TRAIN_TRACE.json'","'SINGLE_TRAIN_PREDICTION.json'")
text=text.replace('frame=20;b=beliefs[frame]','frame=24;b=beliefs[frame]')
text=text.replace("['demonstrated_lift','hold','open']","['demonstrated_transport','hold','open']")
# Use the actual demonstrated post-lift transition; do not fabricate a valid frame20.
p=G/'grasp_single_train_prediction_v3.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],
    env=env,cwd=str(P),stdout=(G/'single-train-prediction-v3.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='CPU same observed grasp state: demonstrated transport versus hold versus open',environment_actions=0)))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
 q=r'''from pathlib import Path
import json
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
v=json.loads((S/'EVALUATION_STATUS.json').read_text());job=S/'jobs'/v['job'];logs=sorted(job.glob('native-*.log'),key=lambda p:p.stat().st_mtime)
print(json.dumps(dict(owner={k:v[k] for k in ['job','seed','worker_pid','current'] if k in v},last_native_log=logs[-1].read_text(errors='replace')[-4500:] if logs else None)))
'''
 print(execute(c,'python3 -c '+shlex.quote(q),timeout=15))
finally:s.close();c.close()
