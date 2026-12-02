"""Pure-tensor small symmetric QP primitives; no CPU synchronization.
Same 8-vertex floor active sets and two-finger boxes as frozen candidate-v2.
The caller must check returned validity outside the compiled mathematical core.
No skin/rank/force thresholds are relaxed. SI outputs preserve input dtype.
"""
import itertools,math
import torch
from pressure_selection import prepare_pressure_geometry,secondary_pressure

SETS={n:tuple(itertools.combinations(range(8),n)) for n in (1,2,3)}
BOX_STATUSES=tuple(itertools.product((-1,0,1),repeat=2))
_CONSTANTS={}
def constant(values,like,dtype=None):
    # Immutable host literals are transferred only during uncaptured warmup.
    # A graph then reads the exact same device constants on every replay.
    dtype=like.dtype if dtype is None else dtype
    values=tuple(tuple(v) if isinstance(v,(list,tuple)) else v for v in values)
    key=(values,str(like.device),dtype)
    if key not in _CONSTANTS:_CONSTANTS[key]=torch.tensor(values,device=like.device,dtype=dtype)
    return _CONSTANTS[key]


def det3(a):
    return (a[...,0,0]*(a[...,1,1]*a[...,2,2]-a[...,1,2]*a[...,2,1])
          -a[...,0,1]*(a[...,1,0]*a[...,2,2]-a[...,1,2]*a[...,2,0])
          +a[...,0,2]*(a[...,1,0]*a[...,2,1]-a[...,1,1]*a[...,2,0]))

def min_eigen_symmetric(a):
    n=a.shape[-1]
    if n==1:return a[...,0,0]
    if n==2:
        aa,bb,dd=a[...,0,0],a[...,0,1],a[...,1,1]
        largest=.5*(aa+dd+torch.sqrt((aa-dd).square()+4*bb.square()))
        return (aa*dd-bb.square())/largest.clamp_min(1e-30)
    if n!=3:raise ValueError('Only1/2/3symmetric systems supported')
    q=(a[...,0,0]+a[...,1,1]+a[...,2,2])/3
    identity=torch.eye(3,device=a.device,dtype=a.dtype)
    centered=a-q[...,None,None]*identity
    p=torch.sqrt(centered.square().sum((-2,-1))/6)
    safe_p=torch.where(p>1e-14,p,torch.ones_like(p))
    cosine=(det3(centered/safe_p[...,None,None])/2).clamp(-1,1)
    phi=torch.acos(cosine)/3
    minimum=q+2*p*torch.cos(phi+2*math.pi/3)
    return torch.where(p>1e-14,minimum,q)

def solve_symmetric(a,b,rank_threshold):
    n=a.shape[-1]
    good=min_eigen_symmetric(a)>rank_threshold
    a=torch.where(good[...,None,None],a,torch.eye(n,device=a.device,dtype=a.dtype))
    if n==1:return b/a[...,0,0,None],good
    if n==2:
        aa,bb,dd=a[...,0,0],a[...,0,1],a[...,1,1]
        determinant=aa*dd-bb.square()
        out=torch.stack((dd*b[...,0]-bb*b[...,1],aa*b[...,1]-bb*b[...,0]),-1)/determinant[...,None]
        return out,good
    aa,bb,cc,dd,ee,ff=a[...,0,0],a[...,0,1],a[...,0,2],a[...,1,1],a[...,1,2],a[...,2,2]
    c00=dd*ff-ee.square();c01=cc*ee-bb*ff;c02=bb*ee-cc*dd
    c11=aa*ff-cc.square();c12=bb*cc-aa*ee;c22=aa*dd-bb.square()
    determinant=aa*c00+bb*c01+cc*c02
    out=torch.stack((c00*b[...,0]+c01*b[...,1]+c02*b[...,2],c01*b[...,0]+c11*b[...,1]+c12*b[...,2],c02*b[...,0]+c12*b[...,1]+c22*b[...,2]),-1)/determinant[...,None]
    return out,good

def floor_normal_tensors(y,normalized_lever,gap,dt):
    return floor_normal_prepared(y,prepare_floor_geometry(normalized_lever,gap,dt))


def finger_normal_tensors(matrix,residual,upper):
    dtype=matrix.dtype;k=matrix.double();r=residual.double();u=upper.double()
    candidates=[];costs=[]
    for status in BOX_STATUSES:
        free=[i for i,v in enumerate(status) if v==0]
        lam=torch.stack([u[:,i] if status[i]==1 else torch.zeros_like(r[:,i]) for i in range(2)],-1)
        valid=torch.ones(len(r),device=r.device,dtype=torch.bool)
        if free:
            free_index=constant(free,r,torch.long)
            a=k[:,free_index][:,:,free_index];rhs=-r[:,free_index]-(k[:,free_index]*lam[:,None]).sum(-1)
            solution,good=solve_symmetric(a,rhs,1e-10)
            lam=lam.scatter(1,constant(free,r,torch.long)[None].expand(len(r),-1),solution);valid=valid&good
        gradient=torch.einsum('bij,bj->bi',k,lam)+r
        valid=valid&(lam>=-1e-10).all(-1)&(lam<=u+1e-10).all(-1)
        for i,state in enumerate(status):
            if state==-1:valid=valid&(gradient[:,i]>=-1e-10)
            if state==1:valid=valid&(gradient[:,i]<=1e-10)
        cost=.5*torch.einsum('bi,bij,bj->b',lam,k,lam)+(lam*r).sum(-1)
        candidates.append(lam);costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))))
    costs=torch.stack(costs,1);index=costs.argmin(1)
    out=torch.stack(candidates,1).gather(1,index[:,None,None].expand(-1,1,2)).squeeze(1)
    # Preserve the original collapsed-box branch and its selected derivative.
    collapsed_all=(u==0).all()
    out=torch.where(collapsed_all,torch.where(r<0,u,torch.zeros_like(u)),out)
    good=torch.isfinite(costs.gather(1,index[:,None])).squeeze(-1)|collapsed_all
    return out.to(dtype),good


def factor_symmetric(a,rank_threshold):
    """Explicit inverse and rank mask, prepared once per contact geometry."""
    n=a.shape[-1];good=min_eigen_symmetric(a)>rank_threshold
    a=torch.where(good[...,None,None],a,torch.eye(n,device=a.device,dtype=a.dtype))
    if n==1:return 1/a,good
    aa,bb,dd=a[...,0,0],a[...,0,1],a[...,1,1]
    if n==2:
        determinant=aa*dd-bb.square()
        inverse=torch.stack((dd,-bb,-bb,aa),-1).reshape(*a.shape[:-2],2,2)/determinant[...,None,None]
        return inverse,good
    cc,ee,ff=a[...,0,2],a[...,1,2],a[...,2,2]
    c00=dd*ff-ee.square();c01=cc*ee-bb*ff;c02=bb*ee-cc*dd
    c11=aa*ff-cc.square();c12=bb*cc-aa*ee;c22=aa*dd-bb.square()
    determinant=aa*c00+bb*c01+cc*c02
    inverse=torch.stack((c00,c01,c02,c01,c11,c12,c02,c12,c22),-1).reshape(*a.shape[:-2],3,3)/determinant[...,None,None]
    return inverse,good


def prepare_floor_geometry(normalized_lever,gap,dt):
    r=normalized_lever.double();g=gap.double()
    a=torch.stack((torch.ones_like(r[...,0]),r[...,1],-r[...,0]),-1)
    inv=constant((1.,6.,6.),r);bias=g.clamp_min(0)/dt
    pack=[a,bias,inv]
    for n,sets in SETS.items():
        index=constant(sets,r,torch.long)
        active=a[:,index];matrix=(active*inv)@active.transpose(-1,-2)
        inverse,good=factor_symmetric(matrix,1e-9)
        pack.extend((index,active,inverse,good))
    return tuple(pack)+(prepare_pressure_geometry(normalized_lever),)


def floor_normal_prepared(y,pack):
    dtype=y.dtype;y=y.double();a,bias,inv=pack[:3]
    residual=torch.einsum('bni,bi->bn',a,y)+bias;valid0=residual.amin(-1)>=-1e-10
    costs=[torch.where(valid0,torch.zeros_like(y[:,0]),torch.full_like(y[:,0],float('inf')))[:,None]]
    values=[y[:,None]];impulses=[torch.zeros_like(bias)[:,None]]
    for offset in (3,7,11):
        index,active,inverse,rank_good=pack[offset:offset+4]
        lam=-torch.einsum('bkij,bkj->bki',inverse,residual[:,index])
        trial=y[:,None]+(lam[...,None]*active).sum(-2)*inv
        feasibility=torch.einsum('bki,bni->bkn',trial,a)+bias[:,None]
        valid=rank_good&(lam.amin(-1)>=-1e-10)&(feasibility.amin(-1)>=-1e-10)
        cost=((trial-y[:,None]).square()/inv).sum(-1)
        costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))));values.append(trial)
        impulse=torch.zeros((*lam.shape[:-1],8),device=y.device,dtype=y.dtype)
        impulses.append(impulse.scatter(-1,index[None].expand(len(y),-1,-1),lam))
    costs=torch.cat(costs,1);pick=costs.argmin(-1)
    good=torch.isfinite(costs.gather(1,pick[:,None])).squeeze(-1)
    value=torch.cat(values,1).gather(1,pick[:,None,None].expand(-1,1,3)).squeeze(1)
    impulse=torch.cat(impulses,1).gather(1,pick[:,None,None].expand(-1,1,8)).squeeze(1)
    resultant=(value-y)/inv
    impulse,pressure_valid=secondary_pressure(resultant,value,bias,pack[-1])
    return value.to(dtype),impulse.to(dtype),good&pressure_valid


def prepare_finger_geometry(matrix):
    k=matrix.double()
    inv0,g0=factor_symmetric(k[:,:1,:1],1e-10)
    inv1,g1=factor_symmetric(k[:,1:,1:],1e-10)
    inverse,gall=factor_symmetric(k,1e-10)
    return k,inv0,inv1,inverse,g0,g1,gall


def finger_normal_prepared(pack,residual,upper):
    dtype=residual.dtype;r=residual.double();u=upper.double()
    k,inv0,inv1,inverse,g0,g1,gall=pack;candidates=[];costs=[]
    for status in BOX_STATUSES:
        free=[i for i,v in enumerate(status) if v==0]
        lam=torch.stack([u[:,i] if status[i]==1 else torch.zeros_like(r[:,i]) for i in range(2)],-1)
        valid=torch.ones(len(r),device=r.device,dtype=torch.bool)
        if free:
            free_index=constant(free,r,torch.long)
            rhs=-r[:,free_index]-(k[:,free_index]*lam[:,None]).sum(-1)
            if len(free)==2:factor,good=inverse,gall
            elif free[0]==0:factor,good=inv0,g0
            else:factor,good=inv1,g1
            solution=torch.einsum('bij,bj->bi',factor,rhs)
            lam=lam.scatter(1,constant(free,r,torch.long)[None].expand(len(r),-1),solution);valid=valid&good
        gradient=torch.einsum('bij,bj->bi',k,lam)+r
        valid=valid&(lam>=-1e-10).all(-1)&(lam<=u+1e-10).all(-1)
        for i,state in enumerate(status):
            if state==-1:valid=valid&(gradient[:,i]>=-1e-10)
            if state==1:valid=valid&(gradient[:,i]<=1e-10)
        cost=.5*torch.einsum('bi,bij,bj->b',lam,k,lam)+(lam*r).sum(-1)
        candidates.append(lam);costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))))
    costs=torch.stack(costs,1);index=costs.argmin(1)
    out=torch.stack(candidates,1).gather(1,index[:,None,None].expand(-1,1,2)).squeeze(1)
    collapsed_all=(u==0).all();out=torch.where(collapsed_all,torch.where(r<0,u,torch.zeros_like(u)),out)
    good=torch.isfinite(costs.gather(1,index[:,None])).squeeze(-1)|collapsed_all
    return out.to(dtype),good
