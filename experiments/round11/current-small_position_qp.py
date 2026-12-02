"""Unique fixed-metric projection onto <=5 halfspaces, independent candidate.

Coordinates are dimensionless displacement / declared position scale. Physical
constraint rows retain their unscaled form for residual/validity reporting.
No data-dependent active-count averaging, optimizer, simulator read or detach.
"""
from dataclasses import dataclass
import itertools
import torch

@dataclass
class PositionQPResult:
    displacement: torch.Tensor
    valid: torch.Tensor
    active_constraints: torch.Tensor
    maximum_violation: torch.Tensor
    metric_cost: torch.Tensor


def minimum_metric_projection(A,b,inverse_metric,*,feasibility_tolerance=1e-11):
    """min .5*x'Mx subject A*x>=b, positive fixed diagonal M.

    All linearly independent active sets are enumerated in FP64. Invalid sets
    are screened before the differentiable solve, never rescued by regularizing
    the actual metric or relaxing a physical constraint. The zero displacement
    is an explicit candidate, preserving no-contact identity.
    """
    if A.ndim!=3 or b.shape!=A.shape[:2]:raise ValueError('Expected A[B,C,D], b[B,C]')
    batch,constraints,dimension=A.shape
    if constraints>5 or dimension>4:raise ValueError('This candidate supports the shared two-finger coordinate only')
    original_dtype=A.dtype;aa=A.double();bb=b.double();w=torch.as_tensor(inverse_metric,device=A.device,dtype=torch.float64)
    if w.ndim!=1 or w.numel()!=dimension or not bool(torch.isfinite(w).all() and (w>0).all()):raise ValueError('Fixed strictly positive metric is required')
    # Row normalization improves conditioning of the heavy shared-finger DOF.
    row_scale=(aa.square()*w).sum(-1).sqrt()
    if not bool((row_scale>0).all()):raise ValueError('Zero constraint row')
    an=aa/row_scale[...,None];bn=bb/row_scale
    candidates=[aa.new_zeros(batch,1,dimension)]
    costs=[torch.where((-bb).amin(-1)>=-feasibility_tolerance,aa.new_zeros(batch),aa.new_full((batch,),float('inf')))[:,None]]
    masks=[torch.zeros(batch,1,constraints,device=A.device,dtype=torch.bool)]
    for size in range(1,min(constraints,dimension)+1):
        indices=torch.tensor(tuple(itertools.combinations(range(constraints),size)),device=A.device,dtype=torch.long)
        active=an[:,indices];rhs=bn[:,indices]
        gram=(active*w)@active.transpose(-1,-2)
        eigen=torch.linalg.eigvalsh((gram+gram.transpose(-1,-2))/2)
        rank_ok=eigen[...,0]>1e-12
        safe=torch.where(rank_ok[...,None,None],gram,torch.eye(size,device=A.device,dtype=gram.dtype))
        lam=torch.linalg.solve(safe,rhs[...,None]).squeeze(-1)
        trial=(active*lam[...,None]).sum(-2)*w
        residual=torch.einsum('bkd,bcd->bkc',trial,aa)-bb[:,None]
        feasible=rank_ok&(lam.amin(-1)>=-1e-11)&(residual.amin(-1)>=-feasibility_tolerance)
        cost=.5*(trial.square()/w).sum(-1)
        costs.append(torch.where(feasible,cost,torch.full_like(cost,float('inf'))));candidates.append(trial)
        mask=torch.zeros(len(indices),constraints,device=A.device,dtype=torch.bool);mask.scatter_(1,indices,True);masks.append(mask[None].expand(batch,-1,-1))
    all_cost=torch.cat(costs,1);pick=all_cost.argmin(-1)
    cost=all_cost.gather(1,pick[:,None]).squeeze(1);valid=torch.isfinite(cost)
    selected=torch.cat(candidates,1).gather(1,pick[:,None,None].expand(-1,1,dimension)).squeeze(1)
    selected=torch.where(valid[:,None],selected,torch.zeros_like(selected))
    active=torch.cat(masks,1).gather(1,pick[:,None,None].expand(-1,1,constraints)).squeeze(1)
    violation=(bb-torch.einsum('bcd,bd->bc',aa,selected)).clamp_min(0).amax(-1)
    return PositionQPResult(selected.to(original_dtype),valid,active,violation.to(original_dtype),cost.to(original_dtype))
