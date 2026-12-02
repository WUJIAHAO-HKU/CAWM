"""Compare complete B4/H10 neural gradients and one isolated optimizer step."""
from pathlib import Path
import hashlib
import json
import math
import torch

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
left=read(ROOT/'reference/status.json');right=read(ROOT/'candidate/status.json')
assert all(row['phase']=='complete' and row['actual_optimizer_updates']==1 for row in [left,right])
assert all(not row['formal'] and row['effective_batch']==4 and row['horizon']==10 for row in [left,right])
a=torch.load(ROOT/'reference/numerical-evidence.pt',map_location='cpu',weights_only=True)
b=torch.load(ROOT/'candidate/numerical-evidence.pt',map_location='cpu',weights_only=True)
assert a['gradients'].keys()==b['gradients'].keys()
groups={};presence_equal=True
for name,ga in a['gradients'].items():
    gb=b['gradients'][name]
    presence_equal &= (ga is None)==(gb is None)
    if ga is None and gb is None:continue
    if ga is None:ga=torch.zeros_like(gb)
    if gb is None:gb=torch.zeros_like(ga)
    assert torch.isfinite(ga).all() and torch.isfinite(gb).all()
    d=(ga.double()-gb.double())
    entry=groups.setdefault(name.split('.')[0],dict(reference_squared_norm=0.,difference_squared_norm=0.,maximum_absolute_difference=0.,elementwise_close=True))
    entry['reference_squared_norm']+=float(ga.double().square().sum())
    entry['difference_squared_norm']+=float(d.square().sum())
    entry['maximum_absolute_difference']=max(entry['maximum_absolute_difference'],float(d.abs().max()))
    entry['elementwise_close'] &= bool(torch.allclose(ga,gb,rtol=2e-3,atol=2e-5))
for entry in groups.values():
    entry['relative_L2_gradient_error']=math.sqrt(entry['difference_squared_norm'])/max(math.sqrt(entry['reference_squared_norm']),1e-20)
    entry['accepted']=entry['elementwise_close'] and entry['relative_L2_gradient_error']<=2e-3
loss_equal=bool(torch.equal(a['loss'],b['loss']))
all_groups=len(groups)==18 and all(row['accepted'] for row in groups.values())
parameter_close=all(torch.allclose(a['parameters'][name],value,rtol=2e-5,atol=2e-6) for name,value in b['parameters'].items())
candidate_exercised=right.get('selected_normal_adjoint',{}).get('backward_calls',0)>0
passed=presence_equal and loss_equal and all_groups and parameter_close and candidate_exercised
result=dict(phase='qualified_for_adoption_review' if passed else 'not_qualified',
    full_effective_batch=4,full_horizon=10,loss_forward_bitwise_equal=loss_equal,
    gradient_presence_equal=presence_equal,gradient_groups=groups,all18_groups_accepted=all_groups,
    isolated_post_step_parameters_close=parameter_close,selected_adjoint_backward_exercised=candidate_exercised,
    actual_isolated_optimizer_updates=dict(reference=1,candidate=1),
    actual_formal_training_updates_in_this_check=0,live_training_backend_modified=False,
    reference_status_sha256=sha(ROOT/'reference/status.json'),candidate_status_sha256=sha(ROOT/'candidate/status.json'),
    reference_evidence_sha256=sha(ROOT/'reference/numerical-evidence.pt'),candidate_evidence_sha256=sha(ROOT/'candidate/numerical-evidence.pt'),
    source_sha256=sha(ROOT/'selected_normal_adjoint_candidate.py'),
    timing_scope='Untimed scientific execution qualification; recorded costs include first-signature validation and setup',
    reference_training_call_timing=left.get('training_call_timing'),candidate_training_call_timing=right.get('training_call_timing'))
(ROOT/'FULL_B4_ADMISSION.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='gradient_groups'}))
if not passed:raise SystemExit(2)
