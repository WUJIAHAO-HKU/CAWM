"""Reference normal-only metric projection with boundary KKT selection.

Solve min ||y-y0||_M虏/2 subject to A y + bias >= 0. There are10
normal inequalities and6 body coordinates(v,omega*side). Independent active
bases up to rank6 are enumerated; no feasible-boundary identity shortcut.
At exact zero-cost ties choose maximal independent span. Single-sided
boundaries remain nonsmooth; this selects a KKT branch, not a C1 surrogate.
No gravity, adhesion, actuator preload or friction pass is evaluated here.
"""
import itertools
import torch

_COMBINATIONS={}
def _indices(n,k,device):
    key=n,k,str(device)
    if key not in _COMBINATIONS:_COMBINATIONS[key]=torch.tensor(list(itertools.combinations(range(n),k)),device=device,dtype=torch.long)
    return _COMBINATIONS[key]

def normal_project(velocity,omega,*,gap,normal,lever,boundary,side,dt):
    B,N=gap.shape;D=6
    if N>10:raise ValueError('Reference projector currently bounded to10 contacts')
    y=torch.cat((velocity,omega*side),-1)
    A=torch.cat((normal,torch.cross(lever/side,normal,dim=-1)),-1)
    inv_metric=y.new_tensor([1.,1.,1.,6.,6.,6.])
    boundary_dot=(normal*boundary).sum(-1);bias=gap.clamp_min(0)/dt-boundary_dot
    g=torch.einsum('bnd,bd->bn',A,y)+bias
    eps=torch.finfo(y.dtype).eps
    # Explicit floating-operation error envelope. This is not a scene contact
    # skin or a fitted physical tolerance, and vanishes for exact zero terms.
    gamma=(32*D*eps)/(1-32*D*eps)
    def residual_and_bound(values,operands=None):
        prod=torch.einsum('bnd,bcd->bcn',A,values)
        residual=prod+bias[:,None]
        magnitude=values.abs() if operands is None else operands
        bound=gamma*(torch.einsum('bnd,bcd->bcn',A.abs(),magnitude)+
                     gap.clamp_min(0)[:,None]/dt+boundary_dot.abs()[:,None])
        return residual,bound
    candidates=[y[:,None]];multipliers=[torch.zeros(B,1,N,device=y.device,dtype=y.dtype)]
    initial_res,initial_bound=residual_and_bound(y[:,None])
    bounds=[initial_bound];valids=[(initial_res>=-initial_bound).all(-1)];costs=[torch.zeros(B,1,device=y.device,dtype=y.dtype)];ranks=[torch.zeros(1,device=y.device,dtype=torch.long)]
    for k in range(1,min(D,N)+1):
        index=_indices(N,k,y.device);C=len(index)
        rows=A[:,index]
        W=torch.einsum('bcid,d,bcjd->bcij',rows,inv_metric,rows)
        eigen=torch.linalg.eigvalsh(W.detach())
        rank_ok=eigen[...,0]>eps*max(k,D)*eigen[...,-1]
        eye=torch.eye(k,device=y.device,dtype=y.dtype)
        safe_W=torch.where(rank_ok[...,None,None],W,eye)
        lam=torch.linalg.solve(safe_W,-g[:,index].unsqueeze(-1)).squeeze(-1)
        dy=inv_metric*torch.einsum('bcid,bci->bcd',rows,lam)
        projected=y[:,None]+dy
        residual,bound=residual_and_bound(projected,y[:,None].abs()+dy.abs())
        valid=rank_ok&(lam>=0).all(-1)&(residual>=-bound).all(-1)&torch.isfinite(projected).all(-1)
        full=torch.zeros(B,C,N,device=y.device,dtype=y.dtype).scatter(-1,index[None].expand(B,-1,-1),lam)
        candidates.append(projected);multipliers.append(full);valids.append(valid);bounds.append(bound)
        costs.append(.5*(dy.square()/inv_metric).sum(-1));ranks.append(torch.full((C,),k,device=y.device,dtype=torch.long))
    candidates=torch.cat(candidates,1);multipliers=torch.cat(multipliers,1)
    valid=torch.cat(valids,1);cost=torch.cat(costs,1);rank=torch.cat(ranks);arithmetic_bounds=torch.cat(bounds,1)
    finite_cost=torch.where(valid,cost,torch.full_like(cost,float('inf')))
    best_cost=finite_cost.amin(-1,keepdim=True)
    # Cost0 ties use exact equality. At nonzero cost the tie allowance is
    # solely floating arithmetic scale, never a hand-chosen physical epsilon.
    tied=valid&(cost<=best_cost+eps*32*best_cost.abs())
    priority=torch.where(tied,rank[None].expand(B,-1),torch.full_like(rank[None].expand(B,-1),-1))
    selected=priority.argmax(-1);ok=valid.any(-1);batch=torch.arange(B,device=y.device)
    result=candidates[batch,selected];added=multipliers[batch,selected]
    result=torch.where(ok[:,None],result,y);added=torch.where(ok[:,None],added,torch.zeros_like(added))
    final_gap_velocity=torch.einsum('bnd,bd->bn',A,result)+bias
    audit=dict(valid=ok,active_basis_rank=rank[selected],candidate_count=len(rank),
        selected_basis_candidate=selected,normal_velocity_margin=final_gap_velocity,
        added_normal_per_mass=added,cost=cost[batch,selected],
        original_normal_velocity_margin=g,
        arithmetic_bound_m_s=arithmetic_bounds[batch,selected],
        arithmetic_bound_semantics="gamma envelope includes |y_input|+|dy| before cancellation, plus boundary/gap terms; zero inputs remain zero",
        zero_cost_selected_max_independent_span=(best_cost[:,0]==0),
        boundary_semantics='KKT branch selected by maximal independent rank among numerical-cost ties; one-sided FD required at unilateral boundaries')
    return result[:,:3],result[:,3:]/side,added,ok,audit

def make_normal_projector(*,gap,normal,lever,boundary,side,dt):
    def project(v,w,total_normal_per_mass):
        result=normal_project(v,w,gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt)
        project.last_audit=result[-1]
        return result[:4]
    project.last_audit=None
    return project
