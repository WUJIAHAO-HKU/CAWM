"""Prepare common collision-aware inference, retaining full float/QAT support."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'

REMOTE=r"""
from pathlib import Path
import hashlib,json,shutil,subprocess,os,time,py_compile
S=Path(SROOT);F=S/'static-clearance-v66';P=S/'package-static-clearance-v66'
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
parent=read(S/'NATIVE_QAT_PACKAGE_V48.json')['package'];old=Path(parent['path'])
assert sha(old/'source-manifest.json')==parent['sha256']
if P.exists():raise RuntimeError('Preserve an existing package; use an explicit repair version')
F.mkdir(exist_ok=True);shutil.copytree(old,P,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['declared_tool_static_clearance_v65.py','deferred_residual_finite_candidate_v57.py']:
 shutil.copy2(F/name,P/name)
(P/'dynamic_source_recording_v66.py').write_text('''from contextlib import contextmanager
import builtins,linecache
@contextmanager
def record():
    original=builtins.compile
    def capture(source,filename,*args,**kwargs):
        result=original(source,filename,*args,**kwargs)
        if isinstance(source,str) and str(filename).startswith('<'):
            linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
        return result
    builtins.compile=capture
    try:yield
    finally:builtins.compile=original
''')
source=(P/'diagnostic_policy.py').read_text()
source+='''

class DiagnosticPolicy(DiagnosticPolicy):
    # Same learned model/MPPI, with explicit known-static feasibility.
    def __init__(self,plan,*,device='cuda:0'):
        from dynamic_source_recording_v66 import record
        with record():super().__init__(plan,device=device)
        spec=json.loads(verify_file(plan['declared_tool_static_constraint']).read_text())
        native=json.loads((Path(plan['runtime']['path'])/'full-condition.json').read_text())
        if native['settings']['declared_config']['contact_offset_m']!=spec['contact_offset_m']:
            raise RuntimeError('Static collision envelope differs from declared native contact offsets')
        if plan.get('deferred_residual_finite_checks') is not True:
            raise RuntimeError('This package binds the declared mathematical executor')
        if str(device).startswith('cuda'):
            proof=json.loads(verify_file(plan['inference_execution_proof_binding']).read_text())
            for name,binding in proof['proofs'].items():
                value=json.loads(verify_file(binding).read_text())
                if value.get('all_forward_tensors_bitwise_equal') is not True:
                    raise RuntimeError('Missing actual full-output numerical equivalence:'+name)
                if value['stats']['source_sha256']!=spec['numerical_executor_source_sha256']:
                    raise RuntimeError('Numerical executor proof belongs to different code')
        from deferred_residual_finite_candidate_v57 import install as defer_checks
        self._deferred_residual_finite=defer_checks(self.model.physics)
        from declared_tool_static_clearance_v65 import install as static_constraint
        self._static_tool_constraint=static_constraint(self,
            finger_bounds_m=spec['finger_joint_bounds_m'],contact_offset_m=spec['contact_offset_m'],
            tracking_guard_m=spec['tracking_guard_m'],roundoff_m=spec['roundoff_m'])
'''
(P/'diagnostic_policy.py').write_text(source)
old_manifest=read(old/'source-manifest.json');files=list(old_manifest['files'])
files+=['declared_tool_static_clearance_v65.py','deferred_residual_finite_candidate_v57.py','dynamic_source_recording_v66.py']
for name in files:
 if name.endswith('.py'):py_compile.compile(str(P/name),doraise=True)
manifest=dict(schema='qawm-common-static-collision-and-exact-inference-v66',
 parent=parent,files={name:sha(P/name) for name in files},
 NN_modules_weights_physical_equations_and_search_budgets_unchanged=True,
 geometry_constraint='Declared needle CAD vs public calibrated support box/table; no simulator object state')
(P/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
package=bind(P/'source-manifest.json');package['path']=str(P)
bounds=read(F/'DECLARED_FINGER_JOINT_BOUNDS.json')
contract=dict(schema='qawm-known-tool-static-collision-contract-v65',
 robot_asset_sha256=bounds['asset_sha256'],finger_joint_bounds_m=[[r['lower_m'],r['upper_m']] for r in bounds['declared_finger_bounds']],
 contact_offset_m=2e-6,tracking_guard_m=.5e-6,roundoff_m=20e-9,
 numerical_executor_source_sha256=sha(P/'deferred_residual_finite_candidate_v57.py'),
 geometry_constraint_source_sha256=sha(P/'declared_tool_static_clearance_v65.py'),
 hardware_command_height_minimum_unchanged_m=0.,full_prismatic_interval_swept_bounds=True,
 inputs='Declared robot CAD, public robot state, known static support calibration',
 object_truth_used=False,task_action_templates=False,success_detector_used=False,
 QAT_training_objective_unchanged=True,
 QAT_scope='Quantization preserves learned/physical prediction and return ranking; the same external known-obstacle feasibility mask is applied to every deployed method')
(F/'CONSTRAINT_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n')
plan=read(S/'release-pruning-v42/BASE_PLAN.json');trained=S/'jobs/M0-synchronous-H10'
plan.update(package=package,development_source=package,
 policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'),
 checkpoint=bind(trained/'checkpoint.pt'),frozen_training_receipt=bind(trained/'training-receipt.json'),
 diagnostic_execution_receipt=bind(trained/'training-receipt.json'),
 declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),deferred_residual_finite_checks=True)
plan['visual_task_potential']['source']=bind(P/'visual_task_potential_v1.py')
(F/'CPU_TEST_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
test=F/'full_model_cpu_integration.py'
test.write_text(r'''from pathlib import Path
import hashlib,json,sys,time,dataclasses
import torch
torch.set_num_threads(1)
F=Path(__file__).resolve().parent;plan=json.loads((F/'CPU_TEST_PLAN.json').read_text());S=F.parent
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
assert sum(p.numel() for p in model.parameters())==1098888
def digest():
 h=hashlib.sha256()
 for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
before=digest()
raw=torch.load(S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101/public-observation-000.pt',map_location='cpu',weights_only=True)
observation=policy.PublicObservation.from_dict(raw,model.cfg.image_size);policy._observability.update(observation)
with torch.no_grad():
 belief=model.observe(observation,None,initial_velocity_is_known_zero=True)
 pred=model.imagine(belief,torch.zeros(1,1,5))
assert pred.declared_tool_static_validity.shape==(1,1) and bool(pred.declared_tool_static_validity.all())
module=next(sys.modules[cls.__module__] for cls in type(policy.planner).__mro__ if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
budget=dataclasses.replace(policy.planner.budget,horizon=1,candidates=1)
value,valid=module.trajectory_scores(pred,budget)
assert torch.isfinite(value).all() and bool(valid.all())
original_value=value.clone();pred.declared_tool_static_validity.fill_(False)
value,valid=module.trajectory_scores(pred,budget)
assert torch.equal(value,original_value) and not bool(valid.any())
assert digest()==before and int(model.world_optimizer_steps)==620 and not torch.cuda.is_initialized()
out=dict(schema='qawm-full-model-static-constraint-integration-CPU-v66',epoch=time.time(),
 package=plan['package'],logical_parameters=1098888,NN_weights_sha256=before,NN_weights_unchanged=True,
 actual_physical_transition_computed=True,static_flags_enter_actual_MPPI_scores=True,
 reward_values_unchanged=True,known_clearance_m=policy._static_tool_constraint['clearance_m'],
 numerical_executor=policy._deferred_residual_finite,actual_optimizer_updates=0,CUDA_started=False,
 formal_SR=None,CPU_only_engineering_integration=True)
(F/'FULL_MODEL_CPU_INTEGRATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
''')
with (F/'cpu-integration.log').open('w') as log:
 job=subprocess.run(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python',str(test)],
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1'),
  stdout=log,stderr=subprocess.STDOUT,cwd='/opt/data/private/qawm_assembly',timeout=300)
if job.returncode:
 print(json.dumps(dict(package=package,CPU_integration_failed=True,log=(F/'cpu-integration.log').read_text()[-5000:])));raise SystemExit(0)
result=dict(package=package,contract=bind(F/'CONSTRAINT_CONTRACT.json'),CPU_integration=read(F/'FULL_MODEL_CPU_INTEGRATION.json'),
 source_parent=parent,GPU_development_not_started=True,required_profile_not_changed_yet=True)
(F/'PREPARED.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
"""


if __name__=='__main__':
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        root=S+'/static-clearance-v66';mkdir(s,root)
        for name in ['declared_tool_static_clearance_v65.py','deferred_residual_finite_candidate_v57.py']:
            s.put(str(HERE/name),root+'/'+name)
        s.put(str(HERE/'DECLARED_FINGER_JOINT_BOUNDS_V65.json'),root+'/DECLARED_FINGER_JOINT_BOUNDS.json')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(REMOTE.replace('SROOT',repr(S))),360))
    finally:s.close();c.close()
    (HERE/'STATIC_INFERENCE_PACKAGE_PREPARED_V66.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
