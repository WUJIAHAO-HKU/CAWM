from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 for name in ['contact_batch_independence_v7.py','pose_position_projection_v7.py']:s.put(str(H/name),G+'/'+name)
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_RGB_fit_physics_counterfactual_v6.py').read_text()
text=text.replace("'RGB_FIT_PHYSICS_CF_STATUS.json'","'POSE_REPAIR_V7_STATUS.json'").replace("'RGB_FIT_PHYSICS_CF.json'","'POSE_REPAIR_V7.json'")
anchor='    physics=model.physics;reference=physics._adaptive_numerical_reference_step;physics.step=MethodType(reference,physics)'
assert text.count(anchor)==1
text=text.replace(anchor,"""    physics=model.physics
    from contact_batch_independence_v7 import install as fix_boxes
    from pose_position_projection_v7 import install as fix_pose
    report['repairs']=dict(boxes=fix_boxes(physics),pose=fix_pose(physics))
    reference=physics._adaptive_numerical_reference_step;physics.step=MethodType(reference,physics)""")
# Compare a mixed teacher/hold/open bank against separate singletons as well.
anchor="    save('complete')"
addition="""    bank=torch.stack([raw['actions'][20].clone(),torch.zeros(5),torch.tensor([0.,0.,0.,0.,1.])])[:,None]
    active=dict(label='neural_mixed_bank',mode='hybrid',microsteps=0,first_microsteps=[])
    save('compare_same_grasp_mixed_action_bank')
    with torch.no_grad():mixed=model.imagine(b.repeat_interleave(3),bank,mode='hybrid')
    active.update(validity=small(mixed.step_validity),displacement_um=small((mixed.object_position_m[:,0]-b.physical.object_position_m)*1e6))
    report['tests'].append(active)
"""
assert text.count(anchor)==1;text=text.replace(anchor,addition+anchor)
p=G/'grasp_projection_repair_v7_check.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(G/'pose-repair-v7.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Full-model pose-projection and per-row box correction; TRAIN CPU verification',new_data=0)))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
