"""Replay actual GPU failure inputs and check momentum/gradient preservation."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact')
R=B/'round11/integrated-release-v7-margin2'
sys.path[:0]=[str(R),str(B/'source-v4-kernel5')]
from canonical_contact_loads import canonicalize_unloaded_tangents
from load_aware_residual import load_aware_proposal,ResidualLimits
inputs=B/'round11/matched-contact-campaign-v3/runs/M0/seed0/H1'
records=[]
for p in sorted(inputs.glob('GPU-rejected-cone-*.pt')):
    raw=torch.load(p,map_location='cpu',weights_only=True)
    limits=ResidualLimits(**raw.pop('limits'))
    old=load_aware_proposal(**raw,limits=limits)
    n,t=raw['base_normal_impulse_n_s'],raw['base_tangent_impulse_n_s']
    normal=raw['normal'];lever=normal*limits.cube_side_m/2
    cfg=SimpleNamespace(mass_kg=limits.mass_kg,cube_half_side_m=limits.cube_side_m/2)
    v,w,T,audit=canonicalize_unloaded_tangents(cfg,normal,lever,n,torch.zeros_like(n),t,
        normal*raw['cohesive_impulse_n_s'][...,None],torch.zeros(len(n),3),torch.zeros(len(n),3))
    fixed=load_aware_proposal(**dict(raw,base_tangent_impulse_n_s=T),limits=limits)
    loaded=~audit['unloaded_contacts']
    assert torch.equal(t[loaded],T[loaded]),'Positive-load tangent changed'
    assert bool(fixed['baseline_cone_feasible'].all()),'Actual failure inputs still rejected'
    assert bool((T[audit['unloaded_contacts']]==0).all())
    records.append(dict(fixture=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        old_rejected_contacts=int((~old['baseline_cone_feasible']).sum()),
        new_rejected_contacts=int((~fixed['baseline_cone_feasible']).sum()),
        positive_load_contacts_bitwise_unchanged=True,
        maximum_removed_velocity_m_s=float(audit['removed_tangent_per_mass'].norm(dim=-1).max())))
assert len(records)==6,'Expected all six actual GPU failure fixtures'

# A unitless construction avoids underflow and isolates exact momentum and its
# first-order derivative, including the zero-load and positive-load regimes.
cfg=SimpleNamespace(mass_kg=2.,cube_half_side_m=.5)
torch.manual_seed(401)
normal=torch.tensor([[[1.,0.,0.],[0.,0.,1.]]],dtype=torch.double)
lever=torch.tensor([[[0.,.5,0.],[.2,0.,-.5]]],dtype=torch.double)
n=torch.tensor([[0.,1.]],dtype=torch.double)
t=torch.tensor([[[0.,.2,.3],[.1,.2,0.]]],dtype=torch.double,requires_grad=True)
initial_v=torch.tensor([[.4,.5,.6]],dtype=torch.double)
initial_w=torch.tensor([[.2,.3,.4]],dtype=torch.double)
v=initial_v+(t/cfg.mass_kg).sum(1)
w=initial_w+6*torch.cross(lever,t/cfg.mass_kg,dim=-1).sum(1)
v,w,T,audit=canonicalize_unloaded_tangents(cfg,normal,lever,n,torch.zeros_like(n),t,
    torch.zeros_like(t),v,w)
expected_v=initial_v+(T/cfg.mass_kg).sum(1)
expected_w=initial_w+6*torch.cross(lever,T/cfg.mass_kg,dim=-1).sum(1)
assert torch.allclose(v,expected_v,atol=1e-15,rtol=0)
assert torch.allclose(w,expected_w,atol=1e-15,rtol=0)
grad=torch.autograd.grad(v.sum()+w.sum(),t)[0]
assert bool(torch.isfinite(grad).all()) and torch.equal(grad[:,0],torch.zeros_like(grad[:,0]))
assert bool((grad[:,1]!=0).any()),'Loaded-contact gradient disappeared'
report=dict(phase='complete',actual_GPU_failure_fixtures=records,
    zero_load_linear_and_angular_momentum_correction=True,
    zero_load_tangent_derivative_zero=True,loaded_contact_gradient_retained=True,
    no_tolerance_force_or_iteration_change=True,full_model_GPU_training_gate='pending',
    scope='Numerical repair verification; not task success or a trained new-runtime checkpoint')
(B/'round11/zero-load-canonicalization-check.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
