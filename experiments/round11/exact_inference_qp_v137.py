"""Exact inference QP optimizations; all physical inequalities are retained.

1. A feasible zero-displacement candidate has the unique minimum metric cost0.
   Inference can return that optimum without enumerating alternative KKT bases.
   Boundary basis rank is explicitly unmeasured; AD keeps the original solver.
2. >=4 horizontal support rows are linearly dependent (span <=3). Discard only
   these impossible independent bases; retain every original inequality.
"""
from pathlib import Path
import hashlib,itertools,torch


def install(model,projection_group):
    import normal_feasibility
    import normal_projection_history_candidate as history
    physics=model.physics
    if getattr(physics,'_exact_inference_qp_installed',False):raise RuntimeError('Use fresh model')
    physics._exact_inference_enabled=True
    stats=dict(schema='qawm-exact-inference-normal-QP-v137',calls=0,identity_optima=0,
        full_projection_calls=0,identity_rows=0,structural_bases_original=847,
        structural_bases_retained=371,inequalities_removed=0,NN_layers_removed=0,
        AD_uses_original_KKT_branch=True,rank_metadata_unmeasured_on_identity=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    physics._exact_inference_stats=stats
    def enabled():
        active=history._ACTIVE_PHYSICS.get()
        return not torch.is_grad_enabled() and active is not None and getattr(active,'_exact_inference_enabled',False)
    original_indices=normal_feasibility._indices;cache={}
    def indices(n,k,device):
        if n!=10 or not enabled():return original_indices(n,k,device)
        key=n,k,str(device)
        if key not in cache:
            values=[row for row in itertools.combinations(range(n),k) if sum(j>=2 for j in row)<=3]
            cache[key]=torch.tensor(values,device=device,dtype=torch.long).reshape(-1,k)
        return cache[key]
    normal_feasibility._indices=indices
    for handle in projection_group.handles:
        original_type=type(handle)
        def call(self,velocity,omega,*,gap,normal,lever,boundary,side,dt,upstream_bound=None,_original=original_type.__call__):
            if not enabled():
                return _original(self,velocity,omega,gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt,upstream_bound=upstream_bound)
            stats['calls']+=1
            B,N=gap.shape;y=torch.cat((velocity,omega*side),-1)
            A=torch.cat((normal,torch.cross(lever/side,normal,dim=-1)),-1)
            boundary_dot=(normal*boundary).sum(-1);bias=gap.clamp_min(0)/dt-boundary_dot
            product=torch.einsum('bnd,bcd->bcn',A,y[:,None]);residual=product+bias[:,None]
            eps=torch.finfo(y.dtype).eps;gamma=(32*6*eps)/(1-32*6*eps)
            bound=gamma*(torch.einsum('bnd,bcd->bcn',A.abs(),y[:,None].abs())+
                gap.clamp_min(0)[:,None]/dt+boundary_dot.abs()[:,None])
            if upstream_bound is not None:bound=bound+upstream_bound[:,None]
            valid=(residual>=-bound).all(-1).reshape(B)&torch.isfinite(y).all(-1)
            if bool(valid.all()):
                stats['identity_optima']+=1;stats['identity_rows']+=B
                added=torch.zeros_like(gap);cost=y.new_zeros(B)
                audit=dict(valid=valid,active_basis_rank=torch.full((B,),-1,device=y.device,dtype=torch.long),
                    candidate_count=1,selected_basis_candidate=torch.zeros(B,device=y.device,dtype=torch.long),
                    normal_velocity_margin=torch.einsum('bnd,bd->bn',A,y)+bias,
                    added_normal_per_mass=added,cost=cost,
                    original_normal_velocity_margin=torch.einsum('bnd,bd->bn',A,y)+bias,
                    arithmetic_bound_m_s=bound[:,0],
                    arithmetic_bound_semantics='Unchanged original zero-displacement arithmetic envelope',
                    zero_cost_selected_max_independent_span=False,
                    active_basis_rank_unmeasured=True,
                    boundary_semantics='Inference-only unique zero-metric-cost optimum; no AD basis is claimed')
                # Retain the original scale/unscale arithmetic for omega.
                return y[:,:3],y[:,3:]/side,added,valid,audit
            stats['full_projection_calls']+=1
            return _original(self,velocity,omega,gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt,upstream_bound=upstream_bound)
        handle.__class__=type('ExactInference'+original_type.__name__,(original_type,),{'__call__':call})
    physics._exact_inference_qp_installed=True
    return stats
