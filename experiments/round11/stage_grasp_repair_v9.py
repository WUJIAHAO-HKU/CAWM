from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['pose_position_projection_v7.py','physics_state_precision_v8.py','actuator_tracking_v9.py','grasp_repair_v9_fixture_check.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','1200',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(G/'grasp_repair_v9_fixture_check.py')],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v9.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='Complete model persistent-target tracking and pose projection, existing TRAIN data only')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
