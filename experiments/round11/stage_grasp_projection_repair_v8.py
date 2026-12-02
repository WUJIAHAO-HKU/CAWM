from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['pose_position_projection_v7.py','physics_state_precision_v8.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_projection_repair_v7_check.py').read_text()
text=text.replace("'POSE_REPAIR_V7_STATUS.json'","'POSE_REPAIR_V8_STATUS.json'").replace("'POSE_REPAIR_V7.json'","'POSE_REPAIR_V8.json'")
anchor="    reference=physics._adaptive_numerical_reference_step;physics.step=MethodType(reference,physics)"
assert text.count(anchor)==1
text=text.replace(anchor,"""    from physics_state_precision_v8 import install as double_state
    report['repairs']['SI_precision']=double_state(physics)
    reference=physics._adaptive_numerical_reference_step;physics.step=MethodType(reference,physics)
    from dataclasses import fields
    fixture=dict(belief={f.name:getattr(b,f.name) for f in fields(b) if f.name!='physical'},
        physical={f.name:getattr(b.physical,f.name) for f in fields(b.physical)},
        raw_observation={k:v[20:21] for k,v in raw['observations'].items()},actions=raw['actions'][20:21],
        RGB_fit_physical={f.name:getattr(fitted.physical,f.name) for f in fields(fitted.physical)})
    torch.save(fixture,D/'TRAIN_GRASP20_PUBLIC_BELIEF.pt')""")
p=G/'grasp_projection_repair_v8_check.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(G/'pose-repair-v8.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Pose projection with line search and SI-double solve; unchanged NN')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
