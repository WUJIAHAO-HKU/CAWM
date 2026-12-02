from pathlib import Path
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
assert policy.model._visual_task_potential_receipt['source_sha256']==plan['visual_task_potential']['source']['sha256']
assert digest()==before and int(model.world_optimizer_steps)==620 and not torch.cuda.is_initialized()
out=dict(schema='qawm-complete-public-stop-CPU-v126',epoch=time.time(),
 package=plan['package'],logical_parameters=1098888,NN_weights_sha256=before,NN_weights_unchanged=True,
 actual_physical_transition_computed=True,static_flags_enter_actual_MPPI_scores=True,
 reward_values_unchanged=True,known_clearance_m=policy._static_tool_constraint['clearance_m'],
 numerical_executor='Original complete physical executor',actual_optimizer_updates=0,CUDA_started=False,
 formal_SR=None,CPU_only_engineering_integration=True)
(F/'FULL_MODEL_CPU_INTEGRATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
