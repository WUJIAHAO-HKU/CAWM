from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'grasp_visual_pose_repair_v1.py'),G+'/grasp_visual_pose_repair_v1.py')
 s.put(str(H/'grasp-train-joint_losses.py'),G+'/grasp_current_visual_losses.py')
 code=r'''from pathlib import Path
import os,subprocess,json,shutil
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');D=G/'visual-pose-repair-v1';D.mkdir(exist_ok=False)
shutil.copy2(G/'grasp_visual_pose_repair_v1.py',D/'grasp_visual_pose_repair_v1.py')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
p=subprocess.Popen(['timeout','--signal=TERM','1800',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(D/'grasp_visual_pose_repair_v1.py')],env=env,cwd=str(P),
 stdout=(D/'training.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,scope='Separately counted current-RGB pose correction on an existing TRAIN episode, main GPU joint runs unchanged')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
