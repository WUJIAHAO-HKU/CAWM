from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['pose_position_projection_v7.py','finite_pose_position_projection_v10.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_repair_v9_fixture_check.py').read_text().replace('GRASP_REPAIR_V9','GRASP_REPAIR_V10')
anchor="    physics.step=MethodType(physics._adaptive_numerical_reference_step,physics)"
text=text.replace(anchor,"    from finite_pose_position_projection_v10 import install as actual_gaps\n    report['repairs']['actual_SAT']=actual_gaps(physics)\n"+anchor)
p=G/'grasp_repair_v10_fixture_check.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','1200',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v10.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Actual separating-axis angular Jacobian, full-model lift check')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
