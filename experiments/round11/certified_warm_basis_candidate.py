"""A conservative warm-face search for the complete6-D normal projection.

All ten physical inequalities remain in feasibility tests. The candidate
retains the original arithmetic envelopes, independent-basis solves and
maximal-rank tie rule. A dual/sublevel certificate proves that a numerically
tied basis cannot involve an omitted row; otherwise the original full search
runs. This file is a numerical candidate, not an admitted training backend.
"""
import inspect
import itertools
import math
from pathlib import Path
import hashlib

import torch


def _restricted_reference(reference,face,n,with_history):
    import normal_feasibility
    source=inspect.getsource(normal_feasibility.normal_project)
    if with_history:
        source=source.replace('side,dt):','side,dt,upstream_bound=None):',1)
        source=source.replace('        return residual,bound',
            '        if upstream_bound is not None:bound=bound+upstream_bound[:,None]\n        return residual,bound',1)
    old='index=_indices(N,k,y.device);C=len(index)'
    assert source.count(old)==1
    source=source.replace(old,old+'\n        if C==0:continue',1)
    namespace=dict(reference.__globals__)
    indices={};global_ids=[0]
    offset=1
    for k in range(1,min(6,n)+1):
        all_choices=list(itertools.combinations(range(n),k))
        local=list(itertools.combinations(face,k))
        indices[k]=local
        lookup={item:i for i,item in enumerate(all_choices)}
        global_ids.extend(offset+lookup[item] for item in local)
        offset+=len(all_choices)
    frozen={}
    def selected_indices(N,k,device):
        assert N==n
        key=(k,str(device))
        if key not in frozen:
            frozen[key]=torch.tensor(indices[k],device=device,dtype=torch.long).reshape(-1,k)
        return frozen[key]
    namespace['_indices']=selected_indices
    exec(compile(source,'<same-normal-projection-warm-face>','exec'),namespace)
    function=namespace['normal_project']
    mappings={}
    def run(*args,**kwargs):
        values=function(*args,**kwargs)
        audit=dict(values[4]);selected=audit['selected_basis_candidate']
        key=str(selected.device)
        if key not in mappings:mappings[key]=torch.tensor(global_ids,device=selected.device,dtype=torch.long)
        audit['selected_basis_candidate']=mappings[key][selected]
        audit['reference_candidate_count']=1+sum(math.comb(n,k) for k in range(1,min(6,n)+1))
        audit['all_original_physical_inequalities_checked']=True
        return (*values[:4],audit)
    return run


def sublevel_certificate(velocity,omega,output,*,gap,normal,lever,boundary,side,dt,upstream_bound=None):
    """Bound every candidate within the baseline's numerical cost tie.

Stationarity gives a strong-convexity sublevel bound. The radius includes the
original feasibility envelopes, complementarity residual and finite-precision
stationarity residual. No physical penetration/contact tolerance is invented.
"""
    y0=torch.cat((velocity,omega*side),-1)
    y=torch.cat((output[0],output[1]*side),-1)
    A=torch.cat((normal,torch.cross(lever/side,normal,dim=-1)),-1)
    inv_metric=y.new_tensor([1.,1.,1.,6.,6.,6.])
    boundary_dot=(normal*boundary).sum(-1)
    gap_rate=gap.clamp_min(0)/dt
    bias=gap_rate-boundary_dot
    residual=torch.einsum('bnd,bd->bn',A,y)+bias
    lam=output[2]
    cost=output[4]['cost']
    eps=torch.finfo(y.dtype).eps
    gamma=(32*6*eps)/(1-32*6*eps)
    tie=eps*32*cost.abs()
    # Every full-search candidate that could beat/tie this one lies below
    # cost+tie. Its per-coordinate displacement is bounded by this box.
    delta_box=(2*(cost+tie).clamp_min(0)[:,None]*inv_metric).sqrt()
    possible_operands=y0.abs()+delta_box
    feasible_envelope=gamma*(torch.einsum('bnd,bd->bn',A.abs(),possible_operands)+gap_rate+boundary_dot.abs())
    if upstream_bound is not None:feasible_envelope=feasible_envelope+upstream_bound
    # M(y-y0)-A^T lambda should vanish; retaining the measured residual
    # avoids assuming exact floating-point stationarity.
    stationarity=(y-y0)/inv_metric-torch.einsum('bnd,bn->bd',A,lam)
    stationarity_dual_norm=(stationarity.square()*inv_metric).sum(-1).sqrt()
    # The baseline stores the cost of its computed displacement, while its
    # returned point includes rounded y0+dy. Bound that distinction too; a
    # tiny correction on a large tangential input must not be treated as
    # exact arithmetic merely because the displacement cost is small.
    addition_error=gamma*(y0.abs()+delta_box)
    objective_roundoff=(delta_box*addition_error/inv_metric).sum(-1)+.5*(addition_error.square()/inv_metric).sum(-1)
    actual_point_cost=.5*((y-y0).square()/inv_metric).sum(-1)
    sublevel_allowance=(cost+tie+objective_roundoff-actual_point_cost).clamp_min(0)
    allowance=sublevel_allowance+(lam.clamp_min(0)*(feasible_envelope+residual.abs())).sum(-1)
    radius=stationarity_dual_norm+(stationarity_dual_norm.square()+2*allowance.clamp_min(0)).sqrt()
    row_dual_norm=(A.square()*inv_metric).sum(-1).sqrt()
    # An omitted row farther away than this cannot be an active equality
    # of any full-search candidate within the original numerical tie.
    possible_active=(residual<=row_dual_norm*radius[:,None]+feasible_envelope)
    finite=(torch.isfinite(radius)&torch.isfinite(feasible_envelope).all(-1)
        &torch.isfinite(residual).all(-1)&torch.isfinite(lam).all(-1))
    return possible_active,finite,dict(radius_m_s=radius,arithmetic_envelope_m_s=feasible_envelope)


class CertifiedWarmProjection:
    def __init__(self,reference,*,with_history=False):
        self.reference=reference
        self.with_history=with_history
        self.faces={}
        self.functions={}
        self.stats=dict(calls=0,warm_attempts=0,certified_accepts=0,full_fallbacks=0,
            omitted_binding_row_rejections=0,invalid_candidate_rejections=0,
            actual_restricted_bases_evaluated=0,all_original_inequalities_checked=True,
            physical_limits_changed=False,training_or_native_admitted=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def __call__(self,velocity,omega,*,gap,normal,lever,boundary,side,dt,upstream_bound=None):
        self.stats['calls']+=1
        n=gap.shape[1]
        kwargs=dict(gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt)
        if self.with_history:kwargs['upstream_bound']=upstream_bound
        key=(len(velocity),n,velocity.dtype,str(velocity.device),side,dt)
        face=self.faces.get(key)
        result=None
        if face is not None and len(face)<n:
            self.stats['warm_attempts']+=1
            fkey=(n,face,self.with_history)
            if fkey not in self.functions:
                self.functions[fkey]=_restricted_reference(self.reference,face,n,self.with_history)
            candidate=self.functions[fkey](velocity,omega,**kwargs)
            self.stats['actual_restricted_bases_evaluated']+=candidate[4]['candidate_count']
            active,finite,_=sublevel_certificate(velocity,omega,candidate,**kwargs)
            included=torch.zeros(n,device=velocity.device,dtype=torch.bool)
            if face:included[list(face)]=True
            covered=(~active|included[None]).all(-1)
            accepted=candidate[3]&finite&covered
            if bool(accepted.all()):
                result=candidate;self.stats['certified_accepts']+=1
            else:
                self.stats['omitted_binding_row_rejections']+=int((~covered).any())
                self.stats['invalid_candidate_rejections']+=int((~candidate[3]|~finite).any())
        if result is None:
            self.stats['full_fallbacks']+=1
            result=self.reference(velocity,omega,**kwargs)
        # Cache only detached row identities. No numerical geometry, state or
        # graph workspace from a prior control is substituted into this one.
        with torch.no_grad():
            active,finite,_=sublevel_certificate(velocity,omega,result,**kwargs)
            if bool((result[3]&finite).all()):
                self.faces[key]=tuple(active.any(0).nonzero(as_tuple=False).flatten().cpu().tolist())
            else:self.faces.pop(key,None)
        return result
