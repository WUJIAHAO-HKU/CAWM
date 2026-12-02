"""Compare selected-branch AD with the entire original reference graph.

Includes real model-generated projection inputs, boundary ties, raw/history
forms and FP32/FP64 batches. No learned-model training is performed.
"""
from pathlib import Path
import itertools
import hashlib
import json
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact')
sys.path[:0]=[str(ROOT),str(B/'round11/integrated-release-v7-margin2'),str(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood')]
import torch
torch.set_num_threads(2)
import normal_feasibility
from normal_projection_history_candidate import history_projection
from selected_normal_adjoint_candidate import SelectedNormalAdjoint

def fixtures(B,dtype,boundary_case=False):
    side=50e-6;dt=.002
    vertices=torch.tensor(list(itertools.product([-.5,.5],repeat=3)),dtype=dtype)*side
    lever=torch.zeros(B,10,3,dtype=dtype);lever[:,:8]=vertices
    lever[:,8,0]=-.5*side;lever[:,9,0]=.5*side
    normal=torch.zeros_like(lever);normal[:,:8,2]=1;normal[:,8,0]=1;normal[:,9,0]=-1
    gap=torch.zeros(B,10,dtype=dtype);gap[:,:8]=(vertices[:,2]+.5*side)[None];gap[:,8:]=40e-6
    border=torch.zeros_like(lever)
    v=torch.zeros(B,3,dtype=dtype);v[:,2]=0 if boundary_case else -.01962
    return v,torch.zeros_like(v),dict(gap=gap,normal=normal,lever=lever,boundary=border,side=side,dt=dt)

def differentiable(v,w,kw):
    args=[v.detach().clone().requires_grad_(),w.detach().clone().requires_grad_()]
    copied={k:(value.detach().clone().requires_grad_() if torch.is_tensor(value) else value) for k,value in kw.items()}
    return args,copied,[*args,*[value for value in copied.values() if torch.is_tensor(value)]]

def objective(result,side):
    values=[*result[:3],*[value for value in result[4].values() if torch.is_tensor(value) and value.is_floating_point()]]
    value=values[0].sum()*0
    for i,x in enumerate(values):
        if x.requires_grad:
            weight=torch.linspace(.2,.9,x.numel(),dtype=x.dtype).reshape_as(x)
            value=value+(x*weight).sum()*(side if i==1 else 1)
    return value

def compare(v,w,kw,history,label):
    reference=history_projection() if history else normal_feasibility.normal_project
    candidate=SelectedNormalAdjoint(reference,with_history=history)
    left,ka,ia=differentiable(v,w,kw);right,kb,ib=differentiable(v,w,kw)
    expected=reference(*left,**ka);actual=candidate(*right,**kb)
    assert all(torch.equal(x,y) for x,y in zip(expected[:4],actual[:4])),label
    assert expected[4].keys()==actual[4].keys()
    for key,value in expected[4].items():
        if torch.is_tensor(value):assert torch.equal(value,actual[4][key]),(label,key)
        else:assert value==actual[4][key],(label,key)
    started=time.perf_counter();ga=torch.autograd.grad(objective(expected,kw['side']),ia,allow_unused=True);full_backward_s=time.perf_counter()-started
    started=time.perf_counter();gb=torch.autograd.grad(objective(actual,kw['side']),ib,allow_unused=True);selected_backward_s=time.perf_counter()-started
    errors=[]
    for a,b,x,y in zip(ga,gb,ia,ib):
        a=torch.zeros_like(x) if a is None else a;b=torch.zeros_like(y) if b is None else b
        assert torch.isfinite(a).all() and torch.isfinite(b).all(),label
        assert torch.allclose(a,b,rtol=2e-3,atol=2e-5),(label,float((a-b).abs().max()),float(a.abs().max()))
        errors.append(float((a-b).abs().max()))
    return dict(label=label,batch=len(v),dtype=str(v.dtype),with_history=history,
        all_forward_outputs_bitwise_equal=True,VJP_error_by_input=errors,
        full_reference_backward_s=full_backward_s,selected_branch_backward_s=selected_backward_s,
        active_basis_rank=expected[4]['active_basis_rank'].tolist(),candidate=candidate.stats.copy())

rows=[]
try:
    for history in [False,True]:
        for dtype in [torch.float32,torch.float64]:
            for batch in [1,4,16]:
                for boundary_case in [False,True]:
                    v,w,kw=fixtures(batch,dtype,boundary_case)
                    if history:kw['upstream_bound']=torch.full_like(kw['gap'],1e-10)
                    label='synthetic-'+str((history,str(dtype),batch,boundary_case))
                    rows.append(compare(v,w,kw,history,label));print(json.dumps(rows[-1]),flush=True)
    packets=torch.load(B/'round11/certified-warm-basis-v2-roundoff/MODEL_NUMERICAL_INPUTS.pt',map_location='cpu',weights_only=True)
    selected=[]
    for history in [False,True]:
        indices=[i for i,packet in enumerate(packets) if packet['with_history']==history]
        selected.extend(sorted(set([indices[0],indices[len(indices)//2],indices[-1]])))
    for index in selected:
        p=packets[index];kw=p['kwargs'].copy()
        if not p['with_history']:kw.pop('upstream_bound',None)
        rows.append(compare(p['velocity'],p['omega'],kw,p['with_history'],'actual-model-packet-'+str(index)))
        print(json.dumps(rows[-1]),flush=True)
    result=dict(phase='passed_complete_forward_and_selected_branch_VJP_checks',rows=rows,
        source_sha256=hashlib.sha256((ROOT/'selected_normal_adjoint_candidate.py').read_bytes()).hexdigest(),
        scope='First-order projection AD only; no full B4 neural update or GPU timing yet',
        GPU_jobs_started=0,optimizer_updates=0,live_training_modified=False,training_admitted=False)
    (ROOT/'CPU_AD_PROOF.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
except BaseException as error:
    (ROOT/'CPU_AD_PROOF.json').write_text(json.dumps(dict(phase='failed',error=repr(error),traceback=traceback.format_exc(),rows=rows,training_admitted=False),indent=2))
    raise
