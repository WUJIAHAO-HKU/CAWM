"""Add an explicit XY precision term using the already declared5um task scale."""
from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
def revised_source():
 source=(HERE/'visual-potential-release-v39-source-v87.py').read_text()
 source=source.replace('Prediction-only release score aligned with the frozen target/support region.','Prediction-only task score with explicit XY precision and release membership.')
 source=source.replace('It modifies the smooth completion membership in the terminal geometry score.','It retains the original3D goal term and adds XY precision at the declared task scale.')
 anchor='    goal_term=-p.goal_weight*torch.log1p(distance/p.distance_scale_m)'
 assert source.count(anchor)==1
 source=source.replace(anchor,'''    goal_3d_term=-p.goal_weight*torch.log1p(distance/p.distance_scale_m)
    # A3D distance at an elevated pose can have almost no XY gradient near
    # the target. The existing5um task scale keeps lateral alignment valuable
    # while the object is lifted; no observation or endpoint gate is changed.
    goal_xy_precision_term=-p.goal_weight*torch.log1p(xy/p.goal_xy_scale_m)
    goal_term=goal_3d_term+goal_xy_precision_term''')
 source=source.replace('return total,dict(goal=goal_term,reach=reach_term,lift=lift_term,release=release_term,',
  'return total,dict(goal=goal_term,goal_3d=goal_3d_term,goal_xy_precision=goal_xy_precision_term,reach=reach_term,lift=lift_term,release=release_term,')
 source=source.replace('qawm-predicted-visual-terminal-task-score-release-v39','qawm-predicted-visual-terminal-task-score-precision-v89')
 source=source.replace('Smooth target/support-region membership suppresses grasp-reaching cost after predicted supported placement',
  'Retain3D goal, reach, lift and release; add explicitXY precision at the existing5um task scale')
 ast.parse(source);return source

CPU_TEST=r'''
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,sys,time
import torch
torch.set_num_threads(1)
F=Path(__file__).resolve().parent;S=F.parent;P=S/'package-precision-score-v89'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
old=load('old_terminal_geometry',S/'package-static-clearance-v68/visual_task_potential_v1.py')
new=load('new_terminal_geometry',P/'visual_task_potential_v1.py')
class Physics:
 def gaps_and_normals(self,state):
  count=len(state.object_position_m);height=state.object_position_m[:,2]-25e-6
  gap=state.finger_gap.expand(count,2)
  return torch.cat((gap,height[:,None]),1),None,None
physics=Physics()
def potential(module,xy,height,gap=0.):
 xy=torch.as_tensor(xy,dtype=torch.float64).flatten();z=torch.full_like(xy,25e-6+height)
 state=SimpleNamespace(object_position_m=torch.stack((xy,torch.zeros_like(xy),z),1),finger_gap=torch.tensor(gap,dtype=torch.float64).reshape(1,1))
 goal=state.object_position_m.new_tensor([0.,0.,25e-6])[None].expand(len(xy),-1)
 return module.geometry_potential(state,goal,physics=physics,cfg=None,settings=module.TaskPotential())
xy=torch.linspace(0,150e-6,601,dtype=torch.float64)
checks={}
for height in [0.,5e-6,20e-6,50e-6,100e-6]:
 values,_=potential(new,xy,height)
 checks['XY_alignment_monotonic_at_height_'+str(height)]=bool((values[1:]<values[:-1]).all())
old_values,_=potential(old,torch.tensor([0.,4e-6]),20e-6)
new_values,_=potential(new,torch.tensor([0.,4e-6]),20e-6)
checks['original_elevated_pose_prefers_lateral_offset']=bool(old_values[1]>old_values[0])
checks['repaired_elevated_pose_prefers_lateral_alignment']=bool(new_values[0]>new_values[1])
checks['far_target_still_rewards_lifting']=bool(potential(new,[150e-6],20e-6)[0]>potential(new,[150e-6],0.)[0])
checks['aligned_supported_pose_still_rewards_release']=bool(potential(new,[0.],0.,30e-6)[0]>potential(new,[0.],0.,0.)[0])
checks['all_declared_weights_and_scales_unchanged']=old.TaskPotential().__dict__==new.TaskPotential().__dict__
left=potential(old,xy,20e-6)[1];right=potential(new,xy,20e-6)[1]
for key in ['reach','lift','release','predicted_completed_region_membership']:
 checks[key+'_unchanged']=torch.equal(left[key],right[key])
assert all(checks.values()),checks
assert not torch.cuda.is_initialized()
proof=dict(schema='qawm-explicit-lateral-task-precision-CPU-v89',epoch=time.time(),checks=checks,
 score_source_sha256=hashlib.sha256((P/'visual_task_potential_v1.py').read_bytes()).hexdigest(),
 original_score_source_sha256=hashlib.sha256((S/'package-static-clearance-v68/visual_task_potential_v1.py').read_bytes()).hexdigest(),
 regression_values=dict(old=old_values.tolist(),repaired=new_values.tolist(),XY_m=[0.,4e-6],height_m=20e-6),
 actual_optimizer_updates=0,CUDA_started=False,NN_physics_and_success_endpoint_changed=False,formal_SR=None,
 test_scope='Objective geometry, not task success. All later deployments must use the same frozen score before fresh independent tests.')
(F/'CPU_VALIDATION.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
'''

PREPARE=r'''
from pathlib import Path
import hashlib,json,shutil,subprocess,os,time
S=Path(SROOT);F=S/'precision-score-v89';P=S/'package-precision-score-v89'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
bind=lambda p:dict(path=str(p),sha256=sha(p));save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert not P.exists(),'Preserve existing source, inspect its qualification instead'
shutil.copytree(S/'package-static-clearance-v68',P,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(F/'visual_task_potential_v1.py',P/'visual_task_potential_v1.py')
manifest=read(P/'source-manifest.json');manifest['files']['visual_task_potential_v1.py']=sha(P/'visual_task_potential_v1.py')
manifest.update(schema='qawm-complete-architecture-task-precision-score-v89',parent_package=read(S/'UNIFIED_NATIVE_PACKAGE_V68.json')['package'],
 task_score_change='AddXY precision using declared5um scale; preserve original3D goal, weights, other components and all learned heads',
 neural_modules_weights_physics_and_endpoint_unchanged=True)
save(P/'source-manifest.json',manifest)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
python='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
with (F/'mathematical-cpu.log').open('w') as log:
 job=subprocess.run([python,str(F/'validate_precision_objective_cpu.py')],env=env,cwd='/opt/data/private/qawm_assembly',stdout=log,stderr=subprocess.STDOUT,timeout=120)
if job.returncode:raise RuntimeError((F/'mathematical-cpu.log').read_text()[-4000:])
# The existing actual full-model integration also checks the new score wrapper.
plan=read(S/'static-clearance-v68/CPU_TEST_PLAN.json')
package=bind(P/'source-manifest.json');package['path']=str(P)
plan.update(package=package,development_source=package,policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'))
plan['visual_task_potential'].update(source=bind(P/'visual_task_potential_v1.py'),CPU_validation=bind(F/'CPU_VALIDATION.json'))
save(F/'CPU_TEST_PLAN.json',plan)
test=(S/'static-clearance-v68/full_model_cpu_integration.py').read_text()
test=test.replace('qawm-full-model-static-constraint-integration-CPU-v68','qawm-full-model-task-precision-score-integration-CPU-v89')
test=test.replace("assert digest()==before", "assert policy.model._visual_task_potential_receipt['source_sha256']==plan['visual_task_potential']['source']['sha256']\nassert digest()==before")
(F/'full_model_cpu_integration.py').write_text(test)
with (F/'full-model-cpu.log').open('w') as log:
 job=subprocess.run([python,str(F/'full_model_cpu_integration.py')],env=env,cwd='/opt/data/private/qawm_assembly',stdout=log,stderr=subprocess.STDOUT,timeout=300)
if job.returncode:raise RuntimeError((F/'full-model-cpu.log').read_text()[-5000:])
record=dict(package=package,CPU_objective_validation=bind(F/'CPU_VALIDATION.json'),
 full_model_CPU_integration=bind(F/'FULL_MODEL_CPU_INTEGRATION.json'),neural_training_repeated=False,
 GPUs_not_started=True,active_native_episode_unchanged=True,required_package_not_changed=True,formal_SR=None,epoch=time.time())
save(F/'PREPARED.json',record);print(json.dumps(record))
'''

if __name__=='__main__':
 source=revised_source();(HERE/'precision_task_potential_v89.py').write_text(source,encoding='utf8')
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  root=S+'/precision-score-v89';mkdir(s,root)
  with s.open(root+'/visual_task_potential_v1.py','w') as f:f.write(source)
  with s.open(root+'/validate_precision_objective_cpu.py','w') as f:f.write(CPU_TEST)
  result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(PREPARE.replace('SROOT',repr(S))),360))
 finally:s.close();c.close()
 (HERE/'PRECISION_SCORE_PREPARED_V89.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
