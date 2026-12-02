"""Check normal-projection optimality, branch and AD before any installation.

Synthetic contact geometries exercise the numerical algorithm only; they are
not robot recordings, training data, demonstrations or task-success evidence.
"""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
RUNTIME=Path('/opt/qawm-contact/round11/integrated-release-v7-margin2')
BACKEND=Path('/opt/qawm-contact/round11/canonical-runtime-v18-stable-RGB-contact-likelihood')
sys.path[:0]=[str(ROOT),str(RUNTIME),str(BACKEND)]
import torch
torch.set_num_threads(2)
import normal_feasibility
from normal_projection_history_candidate import history_projection
from certified_warm_basis_candidate import CertifiedWarmProjection

def fixtures(B,dtype,*,changed_finger=False):
    side=50e-6;dt=.002
    vertices=torch.tensor(list(itertools.product([-.5,.5],repeat=3)),dtype=dtype)*side
    lever=torch.zeros(B,10,3,dtype=dtype);lever[:,:8]=vertices
    lever[:,8,0]=-.5*side;lever[:,9,0]=.5*side
    normal=torch.zeros_like(lever);normal[:,:8,2]=1;normal[:,8,0]=1;normal[:,9,0]=-1
    gap=torch.zeros(B,10,dtype=dtype);gap[:,:8]=(vertices[:,2]+.5*side)[None]
    gap[:,8:]=40e-6
    boundary=torch.zeros_like(lever)
    if changed_finger:
        gap[:,8]=0;boundary[:,8,0]=.003
    velocity=torch.zeros(B,3,dtype=dtype);velocity[:,2]=-.01962
    omega=torch.zeros_like(velocity)
    return velocity,omega,dict(gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt)

def loss(values,side):
    total=values[0].sum()*0
    for i,value in enumerate(values[:3]):
        weight=torch.linspace(.25,1.,value.numel(),dtype=value.dtype).reshape_as(value)
        total=total+(value*weight).sum()*(side if i==1 else 1)
    return total

rows=[]
try:
    for with_history in [False,True]:
        reference=history_projection() if with_history else normal_feasibility.normal_project
        for dtype in [torch.float32,torch.float64]:
            for B in [1,4,16]:
                candidate=CertifiedWarmProjection(reference,with_history=with_history)
                maximum_error=0.;branch_matches=True;forward_equal=True
                for step in range(10):
                    v,w,kw=fixtures(B,dtype,changed_finger=step>=5)
                    v[:,0]=(step-3)*1e-5
                    if with_history:kw['upstream_bound']=torch.full_like(kw['gap'],1e-10)
                    with torch.no_grad():
                        expected=reference(v,w,**kw);actual=candidate(v,w,**kw)
                    assert torch.equal(expected[3],actual[3])
                    branch_matches &=torch.equal(expected[4]['selected_basis_candidate'],actual[4]['selected_basis_candidate'])
                    assert branch_matches,(B,dtype,with_history,step,expected[4]['selected_basis_candidate'],actual[4]['selected_basis_candidate'])
                    for i in [0,1,2]:
                        scale=kw['side'] if i==1 else 1.
                        maximum_error=max(maximum_error,float((expected[i]-actual[i]).abs().max()*scale))
                        forward_equal &=torch.equal(expected[i],actual[i])
                        assert torch.allclose(expected[i]*scale,actual[i]*scale,rtol=2e-5,atol=2e-9)
                assert candidate.stats['certified_accepts']>0,candidate.stats
                # Current active-face change must invoke the original full
                # search rather than accepting an invalid projected state.
                assert candidate.stats['full_fallbacks']>=2,candidate.stats
                v,w,kw=fixtures(B,dtype,changed_finger=True)
                if with_history:kw['upstream_bound']=torch.full_like(kw['gap'],1e-10)
                def cloned():
                    return [v.clone().requires_grad_(),w.clone().requires_grad_()],{
                        k:(x.clone().requires_grad_() if torch.is_tensor(x) else x) for k,x in kw.items()}
                left,ka=cloned();right,kb=cloned()
                expected=reference(*left,**ka);actual=candidate(*right,**kb)
                differentiable=lambda a,k:[*a,*[x for x in k.values() if torch.is_tensor(x)]]
                inputs_a=differentiable(left,ka);inputs_b=differentiable(right,kb)
                ga=torch.autograd.grad(loss(expected,kw['side']),inputs_a,allow_unused=True)
                gb=torch.autograd.grad(loss(actual,kw['side']),inputs_b,allow_unused=True)
                errors=[]
                for x,y,ia,ib in zip(ga,gb,inputs_a,inputs_b):
                    x=torch.zeros_like(ia) if x is None else x;y=torch.zeros_like(ib) if y is None else y
                    assert torch.isfinite(x).all() and torch.isfinite(y).all()
                    assert torch.allclose(x,y,rtol=2e-3,atol=2e-5),(B,dtype,with_history,float((x-y).abs().max()))
                    errors.append(float((x-y).abs().max()))
                rows.append(dict(batch=B,dtype=str(dtype),with_history=with_history,
                    all_selected_global_bases_equal=branch_matches,forward_bitwise_equal=forward_equal,
                    maximum_scaled_forward_error_m_s=maximum_error,maximum_VJP_error_by_input=errors,stats=candidate.stats.copy()))
                print(json.dumps(rows[-1]),flush=True)
    # Exact-boundary zero-cost cases must preserve the original maximal
    # independent span; they cannot become a zero-derivative identity path.
    boundary_rows=[]
    for dtype in [torch.float32,torch.float64]:
        ref=normal_feasibility.normal_project;c=CertifiedWarmProjection(ref)
        v,w,kw=fixtures(1,dtype);v.zero_()
        expected=ref(v,w,**kw);c(v,w,**kw);actual=c(v,w,**kw)
        assert torch.equal(expected[4]['active_basis_rank'],actual[4]['active_basis_rank'])
        assert int(actual[4]['active_basis_rank'][0])==3
        assert torch.equal(expected[4]['selected_basis_candidate'],actual[4]['selected_basis_candidate'])
        boundary_rows.append(dict(dtype=str(dtype),selected_maximal_rank=3,identity_shortcut=False))
    # A local CPU projection benchmark is explicitly separate from native
    # world-model/MPC latency and does not admit this numerical candidate.
    v,w,kw=fixtures(16,torch.float64);ref=normal_feasibility.normal_project;c=CertifiedWarmProjection(ref)
    with torch.no_grad():
        c(v,w,**kw)
        timings={}
        for label,fn in [('original_full_search',ref),('certified_warm_search',c)]:
            started=time.perf_counter()
            for _ in range(20):fn(v,w,**kw)
            timings[label]=(time.perf_counter()-started)/20
    result=dict(phase='passed_CPU_branch_forward_AD_and_boundary_checks',rows=rows,
        exact_boundary_checks=boundary_rows,CPU_projection_seconds_per_call=timings,
        source_sha256=hashlib.sha256((ROOT/'certified_warm_basis_candidate.py').read_bytes()).hexdigest(),
        reference_source_sha256=hashlib.sha256(Path(normal_feasibility.__file__).read_bytes()).hexdigest(),
        testing_scope='Synthetic6-D contact projection algorithm only; no learned-model task or native latency',
        native_or_training_admitted=False,optimizer_updates=0,real_robot_actions_executed=0)
    (ROOT/'CPU_PROOF.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
except BaseException as error:
    (ROOT/'CPU_PROOF.json').write_text(json.dumps(dict(phase='failed',error=repr(error),traceback=traceback.format_exc(),rows=rows,native_or_training_admitted=False),indent=2))
    raise
