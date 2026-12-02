from transfer_public_targets import connection
from transfer_completed_native import execute
import shlex
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');D=G/'visual-pose-repair-A2-v1';D.mkdir(exist_ok=False)
text=(G/'grasp_visual_pose_repair_v1.py').read_text().replace('M0-H10-contact-v6-U10','A2-H10-contact-v6-U10')
p=D/'grasp_visual_pose_repair_v1.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','1800',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(D/'training.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,variant='A2',same_visual_repair_updates=48,same_existing_TRAIN_episode=202611030002,main_GPU_joint_training_unchanged=True)))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
