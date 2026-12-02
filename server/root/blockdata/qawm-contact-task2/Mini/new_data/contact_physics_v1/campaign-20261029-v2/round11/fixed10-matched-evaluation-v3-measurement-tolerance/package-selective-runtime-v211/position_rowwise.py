"""Stop QP enumeration per certified row; keep unresolved rows complete."""
import inspect,itertools,types
import torch
from small_position_qp import PositionQPResult
from position_cache import install as cached_position

def install(physics):
    receipt=cached_position(physics);cache={};stats=dict(calls=0,rows=0,active_set_rows=0,complete_batch_active_set_rows=0)
    old=physics._project_positions
    bindings=inspect.getclosurevars(old).nonlocals
    first,fallback=bindings['first'],bindings['fallback']
    def constants(c,k,device):
        key=(c,k,str(device))
        if key not in cache:
            ix=torch.tensor(tuple(itertools.combinations(range(c),k)),device=device,dtype=torch.long)
            mask=torch.zeros(len(ix),c,device=device,dtype=torch.bool);mask.scatter_(1,ix,True)
            cache[key]=(ix,mask,torch.eye(k,device=device,dtype=torch.float64))
        return cache[key]
    def solve(A,b,inverse_metric,*,feasibility_tolerance=1e-11):
        if A.ndim!=3 or b.shape!=A.shape[:2]:raise ValueError('Expected A[B,C,D], b[B,C]')
        batch,c,d=A.shape
        if c>13 or d>7:raise ValueError('Unknown position QP dimensions')
        aa,bb=A.double(),b.double();w=torch.as_tensor(inverse_metric,device=A.device,dtype=torch.float64)
        if w.ndim!=1 or w.numel()!=d or not bool(torch.isfinite(w).all() & (w>0).all()):raise ValueError('Fixed strictly positive metric required')
        scale=(aa.square()*w).sum(-1).sqrt()
        if not bool((scale>0).all()):raise ValueError('Zero constraint row')
        an,bn=aa/scale[...,None],bb/scale
        solved=(-bb).amin(-1)>=-feasibility_tolerance
        selected=aa.new_zeros(batch,d);cost=aa.new_zeros(batch);active=torch.zeros(batch,c,device=A.device,dtype=torch.bool)
        stats['calls']+=1;stats['rows']+=batch
        for size in range(1,min(c,d)+1):
            remaining=torch.where(~solved)[0]
            if len(remaining)==0:break
            ix,mask,eye=constants(c,size,A.device)
            a=an.index_select(0,remaining);r=bn.index_select(0,remaining)
            raw_a,raw_b=aa.index_select(0,remaining),bb.index_select(0,remaining)
            ac=a[:,ix];rhs=r[:,ix];gram=(ac*w)@ac.transpose(-1,-2)
            eigen=torch.linalg.eigvalsh((gram+gram.transpose(-1,-2))/2);rank=eigen[...,0]>1e-12
            safe=torch.where(rank[...,None,None],gram,eye)
            lam=torch.linalg.solve(safe,rhs[...,None]).squeeze(-1)
            trial=(ac*lam[...,None]).sum(-2)*w
            residual=torch.einsum('bkd,bcd->bkc',trial,raw_a)-raw_b[:,None]
            feasible=rank&(lam.amin(-1)>=-1e-11)&(residual.amin(-1)>=-feasibility_tolerance)
            costs=torch.where(feasible,.5*(trial.square()/w).sum(-1),torch.full_like(feasible,float('inf'),dtype=aa.dtype))
            pick=costs.argmin(-1);best_cost=costs.gather(1,pick[:,None]).squeeze(1);found=torch.isfinite(best_cost)
            best=trial.gather(1,pick[:,None,None].expand(-1,1,d)).squeeze(1)
            new_rows=remaining[found]
            selected=selected.index_copy(0,new_rows,best[found]);cost=cost.index_copy(0,new_rows,best_cost[found]);active=active.index_copy(0,new_rows,mask[pick[found]])
            solved=solved.index_fill(0,new_rows,True)
            stats['active_set_rows']+=len(remaining)*len(ix);stats['complete_batch_active_set_rows']+=batch*len(ix)
        cost=torch.where(solved,cost,torch.full_like(cost,float('inf')))
        violation=(bb-torch.einsum('bcd,bd->bc',aa,selected)).clamp_min(0).amax(-1)
        return PositionQPResult(selected.to(A.dtype),solved,active,violation.to(A.dtype),cost.to(A.dtype))
    def clone(method):
        fn=method.__func__;g=dict(fn.__globals__,project7=solve)
        copy=types.FunctionType(fn.__code__,g,fn.__name__,fn.__defaults__,fn.__closure__)
        copy.__kwdefaults__=fn.__kwdefaults__;return types.MethodType(copy,physics)
    first_new,fallback_new=clone(first),clone(fallback)
    def project(state):
        if torch.is_grad_enabled():return old(state)
        audit=physics.last_position_audit;result=first_new(state)
        if bool((physics._gaps_complete(result)[0]>=-physics.position_specification.geometry_tolerance_m).all()):return result
        physics.last_position_audit=audit;result=fallback_new(state);physics.last_position_audit['all_support_vertices_fallback']=True
        return result
    physics._project_positions=project;physics._position_rowwise_v201=stats
    return dict(cache=receipt,rowwise_KKT=stats)
