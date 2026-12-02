"""Independent differentiable floor normal-QP diagnostic helper.
Supports vertical planes and isotropic cube inertia. Does not implement full
friction/finger contact dynamics. Interior equality solves use float64 for
small rank-deficient contact systems, returning the input state dtype.
"""
import itertools
import torch

SETS={n:tuple(itertools.combinations(range(8),n)) for n in (1,2,3)}

def project_floor_normal(y,normalized_lever,gap,dt):
    if y.ndim!=2 or y.shape[-1]!=3 or normalized_lever.shape!=(len(y),8,3) or gap.shape!=(len(y),8):
        raise ValueError('Expected [B,3], [B,8,3], [B,8]')
    dtype=y.dtype;y=y.double();r=normalized_lever.double();g=gap.double()
    a=torch.stack((torch.ones_like(r[...,0]),r[...,1],-r[...,0]),-1)
    inv=y.new_tensor([1.,6.,6.]);bias=g.clamp_min(0)/dt
    residual=torch.einsum('bni,bi->bn',a,y)+bias
    # Bounds here are floating-point tolerances, not an enlarged skin/contact gate.
    tol=1e-10
    valid0=residual.amin(-1)>=-tol
    if bool(valid0.all()):
        return y.to(dtype),torch.zeros_like(g).to(dtype)
    costs=[torch.where(valid0,torch.zeros_like(y[:,0]),torch.full_like(y[:,0],float('inf')))[:,None]]
    values=[y[:,None]];impulses=[torch.zeros_like(g)[:,None]]
    for n,sets in SETS.items():
        index=torch.tensor(sets,device=y.device,dtype=torch.long)
        active=a[:,index]
        matrix=(active*inv)@active.transpose(-1,-2)
        nonsingular=torch.linalg.eigvalsh(matrix)[...,0]>1e-9
        safe=torch.where(nonsingular[...,None,None],matrix,torch.eye(n,device=y.device,dtype=y.dtype))
        lam=torch.linalg.solve(safe,-residual[:,index][...,None])[...,0]
        trial=y[:,None]+(lam[...,None]*active).sum(-2)*inv
        feasibility=torch.einsum('bki,bni->bkn',trial,a)+bias[:,None]
        valid=nonsingular&(lam.amin(-1)>=-tol)&(feasibility.amin(-1)>=-tol)
        cost=((trial-y[:,None]).square()/inv).sum(-1)
        costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))))
        values.append(trial)
        impulse=torch.zeros((*lam.shape[:-1],8),device=y.device,dtype=y.dtype)
        impulse=impulse.scatter(-1,index[None].expand(len(y),-1,-1),lam)
        impulses.append(impulse)
    cost=torch.cat(costs,1);pick=cost.argmin(-1)
    if not torch.isfinite(cost.gather(1,pick[:,None])).all():
        raise RuntimeError('No feasible unilateral floor normal active set')
    value=torch.cat(values,1).gather(1,pick[:,None,None].expand(-1,1,3)).squeeze(1)
    impulse=torch.cat(impulses,1).gather(1,pick[:,None,None].expand(-1,1,8)).squeeze(1)
    return value.to(dtype),impulse.to(dtype)
