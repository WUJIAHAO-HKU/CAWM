"""Two-contact box-constrained normal dual QP, with fixed declared force caps."""
import itertools
import torch

def solve_finger_normal(matrix,residual,upper):
    """Minimize .5 λKλ+rλ for 0≤λ≤upper; batch2×2, float64 local solves."""
    dtype=matrix.dtype;k=matrix.double();r=residual.double();u=upper.double()
    if k.shape!=(len(r),2,2) or r.shape!=u.shape or r.shape[-1]!=2:
        raise ValueError('Expected two coupled normal contacts')
    if bool((u==0).all()):
        # Forward is zero. Preserve the selected collapsed-box upper-bound
        # derivative when residual<0; absent contacts have upper gradient0.
        return torch.where(r<0,u,torch.zeros_like(u)).to(dtype)
    candidates=[];costs=[]
    for status in itertools.product((-1,0,1),repeat=2):
        free=[i for i,v in enumerate(status) if v==0]
        fixed=[i for i,v in enumerate(status) if v!=0]
        lam=torch.stack([u[:,i] if status[i]==1 else torch.zeros_like(r[:,i]) for i in range(2)],-1)
        valid=torch.ones(len(r),device=r.device,dtype=torch.bool)
        if free:
            a=k[:,free][:,:,free]
            rhs=-r[:,free]-(k[:,free]*lam[:,None]).sum(-1)
            safe=(torch.linalg.eigvalsh(a)[...,0]>1e-10)
            a=torch.where(safe[:,None,None],a,torch.eye(len(free),device=r.device,dtype=r.dtype))
            solution=torch.linalg.solve(a,rhs[...,None])[...,0]
            lam=lam.scatter(1,torch.tensor(free,device=r.device)[None].expand(len(r),-1),solution)
            valid=valid&safe
        gradient=torch.einsum('bij,bj->bi',k,lam)+r
        tol=1e-10
        valid=valid&(lam>=-tol).all(-1)&(lam<=u+tol).all(-1)
        for i,state in enumerate(status):
            if state==-1:valid=valid&(gradient[:,i]>=-tol)
            if state==1:valid=valid&(gradient[:,i]<=tol)
        cost=.5*torch.einsum('bi,bij,bj->b',lam,k,lam)+(lam*r).sum(-1)
        candidates.append(lam);costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))))
    costs=torch.stack(costs,1);index=costs.argmin(1)
    if not torch.isfinite(costs.gather(1,index[:,None])).all():raise RuntimeError('No bounded finger normal active set')
    return torch.stack(candidates,1).gather(1,index[:,None,None].expand(-1,1,2)).squeeze(1).to(dtype)
