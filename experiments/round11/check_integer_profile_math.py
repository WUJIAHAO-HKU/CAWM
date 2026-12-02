"""Synthetic frozen-operator math check; not calibration or a task result."""
from pathlib import Path
import os,sys,json,time,argparse
p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
p.add_argument('--source',default='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/QAT/source')
p.add_argument('--output',default='/opt/qawm-contact/round11/integer-profile-CPU-math-check.json')
a=p.parse_args()
if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from torch import nn
torch.set_num_threads(2)
source=Path(a.source)
sys.path.insert(0,str(source))
from profiles import ProfileLinear,ProfileState
from integer_profile_deployment import install_integer_profiles,integer_execution_receipt
torch.manual_seed(81);rows=[];total_calls=0;total_GPU_calls=0
for in_features,out_features in [(5,1),(197,64),(96,3),(128,384),(33,17)]:
 state=ProfileState(profile='W8A8',phase='imagination')
 module=ProfileLinear(nn.Linear(in_features,out_features).to(a.device),state).eval()
 # Synthetic calibration provides a numerical fixture only. Actual task scales
 # must later come from the frozen TRAIN-only formal teacher calibration.
 for _ in range(4):module(torch.randn(16,in_features,device=a.device))
 for q in [module.weight_fake_quant,module.activation_fake_quant]:q.disable_observer()
 fixture=nn.Module();fixture.layer=module;fixture._precision_state=state;fixture.eval()
 tests=[torch.randn(m,in_features,device=a.device)*scale for m in [1,4,16] for scale in [.01,1.,100.]]
 with torch.inference_mode():references=[module(x).clone() for x in tests]
 install_integer_profiles(fixture)
 with torch.inference_mode():
  for x,expected in zip(tests,references):
   actual=fixture.layer(x);error=float((actual-expected).abs().max())
   if not torch.allclose(actual,expected,rtol=3e-5,atol=3e-5):raise AssertionError((in_features,out_features,x.shape,error))
   rows.append(dict(in_features=in_features,out_features=out_features,batch=len(x),max_absolute_error=error))
  state.phase='observation';x=tests[3]
  actual=fixture.layer(x);expected=torch.nn.functional.linear(x,module.weight,module.bias)
  assert torch.equal(actual,expected),'Observation FP32 semantics changed'
 execution=integer_execution_receipt(fixture);total_calls+=execution['total_calls'];total_GPU_calls+=execution['actual_GPU_calls']
receipt=dict(phase='complete',synthetic_operator_cases=len(rows),cases=rows,
    total_integer_operator_calls=total_calls,actual_GPU_integer_operator_calls=total_GPU_calls,
    GPU_used=a.device=='cuda',formal_QAT_updates=0,
    synthetic_scales_not_for_task_calibration=True,task_success_claimed=False,
    scope='Synthetic INT8 accumulation/rounding equivalence only; no GPU speed, closed-loop, or formal QAT result')
output=Path(a.output);output.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='cases'}))
