from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['sticking_floor_feasibility_v13.py','estimated_contact_geometry_v12.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json,hashlib,shutil
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
names=['contact_batch_independence_v7.py','physics_state_precision_v8.py','actuator_tracking_v9.py','estimated_contact_geometry_v12.py','sticking_floor_feasibility_v13.py']
files={n:hashlib.sha256((G/n).read_bytes()).hexdigest() for n in names};tag=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
source=G/('source-v14-'+tag[:12]);source.mkdir(exist_ok=True)
for name in names:shutil.copy2(G/name,source/name)
(source/'source-manifest.json').write_text(json.dumps(dict(files=files),indent=2))
text=(G/'grasp_repair_v12_fixture_check.py').read_text().replace('GRASP_REPAIR_V12','GRASP_REPAIR_V14')
anchor='    physics.step=MethodType(physics._adaptive_numerical_reference_step,physics)'
text=text.replace(anchor,"    from sticking_floor_feasibility_v13 import install as floor_candidate\n    report['repairs']['sticking_floor']=floor_candidate(physics)\n"+anchor)
anchor="    save('complete')"
addition="""    bank=torch.stack([saved['actions'][0],torch.zeros(5),torch.tensor([0.,0.,0.,0.,1.])])[:,None]
    save('check_mixed_teacher_hold_open_candidates')
    with torch.no_grad():pred=model.imagine(b.repeat_interleave(3),bank,mode='hybrid')
    report['tests'].append(dict(label='neural_mixed_bank',validity=val(pred.step_validity),
        displacement_um=val((pred.object_position_m[:,0]-b.physical.object_position_m)*1e6),audits=val(physics.last_integrated_physics_audit)))
"""
text=text.replace(anchor,addition+anchor)
p=G/'grasp_repair_v14_fixture_check.py';p.write_text(text)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','600',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v14.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,frozen_source=str(source),scope='Original full grasp impulse candidate checked against actual predicted floor feasibility')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
