"""Exercise actual QAT restore/prepare on CPU; discard all synthetic observers."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch

torch.set_num_threads(1)
Q=Path(__file__).resolve().parents[1]
prepared=json.loads((Q/'PREPARED.json').read_text())
sys.path[:0]=[str(Q/'source'),prepared['model_source'],prepared['runtime'],prepared['framework_source']]
from full_model import restore_full_model
from profiles import prepare_switchable,set_precision_profile,calibration_mode,ProfileLinear,ProfileGRUCell

assert not torch.cuda.is_initialized()
payload=torch.load(prepared['teacher']['path'],map_location='cpu',weights_only=True)
rows=[]
for index in range(3):
 model=restore_full_model(payload,runtime_path=prepared['runtime'],runtime_sha256=prepared['runtime_sha256'],device='cpu',backend='tensor')
 before=sorted((id(p),tuple(p.shape)) for p in model.parameters())
 if index:
  prepare_switchable(model)
  after=sorted((id(p),tuple(p.shape)) for p in model.parameters())
  assert before==after
  old_weights={n:p.detach().clone() for n,p in model.named_parameters()}
  set_precision_profile(model,'W8A8');calibration_mode(model,True)
  model._precision_state.phase='imagination';operators=0;profile_checks=[]
  for name,module in model.named_modules():
   if not isinstance(module,ProfileLinear):continue
   x=torch.linspace(-.5,.5,module.in_features).reshape(1,-1).requires_grad_(True)
   output=module(x);assert torch.isfinite(output).all();operators+=1
  calibration_mode(model,False)
  for profile in ['FP16','W8A8']:
   set_precision_profile(model,profile);count=0
   for name,module in model.named_modules():
    if not isinstance(module,ProfileLinear):continue
    x=torch.linspace(-.25,.25,module.in_features).reshape(1,-1).requires_grad_(True)
    out=module(x);out.float().square().mean().backward()
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all();count+=1
   profile_checks.append(dict(profile=profile,operators_with_finite_forward_and_input_gradient=count))
  for name,param in model.named_parameters():assert torch.equal(param,old_weights[name])
  recurrent=[]
  for name,module in model.named_modules():
   if not isinstance(module,ProfileGRUCell):continue
   set_precision_profile(model,'FP32')
   x=torch.zeros(1,module.input_size);h=torch.zeros(1,module.hidden_size)
   reference=torch._VF.gru_cell(x,h,module.input_linear.weight,module.hidden_linear.weight,module.input_linear.bias,module.hidden_linear.bias)
   assert torch.equal(module(x,h),reference);recurrent.append(name)
  rows.append(dict(index=index,logical_parameters=sum(p.numel() for p in model.parameters()),
   original_parameters_retained=True,synthetic_calibration_operators=operators,
   profile_checks=profile_checks,FP32_recurrent_bitwise_equal=recurrent))
 else:rows.append(dict(index=index,logical_parameters=sum(p.numel() for p in model.parameters()),frozen_teacher_loaded=True))
assert not torch.cuda.is_initialized()
assert all(v['logical_parameters']==1098888 for v in rows)
record=dict(schema='qawm-full-QAT-multimodel-CPU-v46',epoch=time.time(),actual_canonical_backend_used=True,
 teacher_and_two_students_loaded=True,models=rows,CUDA_used=False,
 actual_optimizer_updates=0,formal_calibration_performed=False,synthetic_observer_buffers_discarded=True,
 NN_weights_changed=False,physical_rollout_or_task_success_not_tested=True)
(Q/'diagnostics/MULTIMODEL_CPU_V46.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
