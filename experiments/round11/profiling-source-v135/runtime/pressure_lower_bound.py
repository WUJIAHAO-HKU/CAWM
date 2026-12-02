"""Same-resultant minimum-L2 pressure with existing-tangent lower bounds."""
import torch


def secondary_pressure_lower_bound(resultant,projected_velocity,bias,pack,lower):
    dtype=resultant.dtype;b=resultant.double();y=projected_velocity.double();lb=lower.double()
    a,support,mapping=pack
    active=(torch.einsum('bni,bi->bn',a,y)+bias.double()).abs()<=1e-10
    fixed=lb[:,None]*(~support[None]).to(lb.dtype)
    remaining=b[:,None]-torch.einsum('bni,bsn->bsi',a,fixed)
    algebraic=torch.einsum('bsni,bsi->bsn',mapping,remaining)+fixed
    pressure=torch.maximum(algebraic,lb[:,None])
    pressure=torch.where(active[:,None],pressure,torch.zeros_like(pressure))
    reconstructed=torch.einsum('bni,bsn->bsi',a,pressure)
    good=((~support[None])|active[:,None]).all(-1)
    good=good&(algebraic>=lb[:,None]-1e-10).all(-1)
    good=good&(pressure>=lb[:,None]-1e-10).all(-1)
    good=good&((reconstructed-b[:,None]).abs().amax(-1)<=1e-10)
    cost=torch.where(good,pressure.square().sum(-1),torch.full_like(good,float('inf'),dtype=pressure.dtype))
    chosen=cost.argmin(-1)
    out=pressure.gather(1,chosen[:,None,None].expand(-1,1,8)).squeeze(1)
    valid=torch.isfinite(cost.gather(1,chosen[:,None])).squeeze(1)
    return out.to(dtype),valid
