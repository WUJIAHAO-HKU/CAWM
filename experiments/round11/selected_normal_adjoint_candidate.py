"""Replay only the selected normal-projection KKT branch in backward.

Forward remains the complete original active-basis search, including its
boundary tie rule. Selection/rank are already discrete in the reference AD.
The adjoint recomputes that selected branch, retaining derivatives of every
floating audit output. No neural or physical forward operation is removed.
First-order numerical candidate; live trainers stay unchanged until admitted.
"""
import hashlib
import itertools
from pathlib import Path

import torch

_TABLES={}


def selected_outputs(velocity,omega,*,gap,normal,lever,boundary,history,side,dt,
                     selected,valid,with_history):
    B,N=gap.shape
    y=torch.cat((velocity,omega*side),-1)
    A=torch.cat((normal,torch.cross(lever/side,normal,dim=-1)),-1)
    inv=y.new_tensor([1.,1.,1.,6.,6.,6.])
    boundary_dot=(normal*boundary).sum(-1)
    gap_rate=gap.clamp_min(0)/dt
    bias=gap_rate-boundary_dot
    g=torch.einsum('bnd,bd->bn',A,y)+bias
    key=(N,str(y.device))
    if key not in _TABLES:
        choices=[()]
        for rank in range(1,min(6,N)+1):choices.extend(itertools.combinations(range(N),rank))
        table=torch.tensor([(*row,*([-1]*(6-len(row)))) for row in choices],device=y.device,dtype=torch.long)
        ranks=torch.tensor([len(row) for row in choices],device=y.device,dtype=torch.long)
        _TABLES[key]=table,ranks
    table,ranks=_TABLES[key]
    rank=ranks[selected]
    dy=torch.zeros_like(y);added=torch.zeros_like(g)
    for k in range(1,min(6,N)+1):
        batch=(rank==k).nonzero(as_tuple=False).flatten()
        if batch.numel()==0:continue
        indices=table[selected[batch],:k]
        rows=A[batch[:,None],indices]
        # Preserve the original batch/candidate einsum schema; C=1 here.
        rows=rows[:,None]
        W=torch.einsum('bcid,d,bcjd->bcij',rows,inv,rows)
        rhs=-g[batch[:,None],indices][:,None,:,None]
        lam=torch.linalg.solve(W,rhs).squeeze(-1)
        change=inv*torch.einsum('bcid,bci->bcd',rows,lam)
        full=torch.zeros(len(batch),1,N,device=y.device,dtype=y.dtype).scatter(-1,indices[:,None],lam)
        dy=dy.index_copy(0,batch,change[:,0])
        added=added.index_copy(0,batch,full[:,0])
    result=y+dy
    result=torch.where(valid[:,None],result,y)
    added=torch.where(valid[:,None],added,torch.zeros_like(added))
    margin=torch.einsum('bnd,bd->bn',A,result)+bias
    eps=torch.finfo(y.dtype).eps
    gamma=(32*6*eps)/(1-32*6*eps)
    bound=gamma*(torch.einsum('bnd,bd->bn',A.abs(),y.abs()+dy.abs())+gap_rate+boundary_dot.abs())
    if with_history:bound=bound+history
    cost=.5*(dy.square()/inv).sum(-1)
    audits=dict(valid=valid,active_basis_rank=rank,selected_basis_candidate=selected,
        normal_velocity_margin=margin,added_normal_per_mass=added,cost=cost,
        original_normal_velocity_margin=g,arithmetic_bound_m_s=bound,
        zero_cost_selected_max_independent_span=(cost==0))
    return result[:,:3],result[:,3:]/side,added,valid,audits


class _SelectedNormalAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,owner,velocity,omega,gap,normal,lever,boundary,history,side,dt):
        kwargs=dict(gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt)
        if owner.with_history:kwargs['upstream_bound']=history
        result=owner.reference(velocity,omega,**kwargs)
        keys=tuple(k for k,v in result[4].items() if torch.is_tensor(v))
        metadata={k:v for k,v in result[4].items() if not torch.is_tensor(v)}
        owner.last_schema=keys,metadata
        ctx.owner=owner;ctx.keys=keys;ctx.side=side;ctx.dt=dt
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*(t.detach().clone() for t in
            [velocity,omega,gap,normal,lever,boundary,history,result[4]['selected_basis_candidate'],result[3]]))
        values=(*result[:4],*(result[4][k] for k in keys))
        ctx.mark_non_differentiable(*(v for v in values if not v.is_floating_point()))
        owner.stats['forward_calls']+=1
        return values

    @staticmethod
    def backward(ctx,*grad_outputs):
        owner=ctx.owner;owner.stats['backward_calls']+=1
        saved=ctx.saved_tensors
        with torch.enable_grad():
            inputs=[v.detach().requires_grad_(True) for v in saved[:7]]
            v,w,g,n,r,b,h=inputs
            result=selected_outputs(v,w,gap=g,normal=n,lever=r,boundary=b,history=h,
                side=ctx.side,dt=ctx.dt,selected=saved[7],valid=saved[8],with_history=owner.with_history)
            values=(*result[:4],*(result[4][key] for key in ctx.keys))
            differentiable=[(value,grad) for value,grad in zip(values,grad_outputs)
                if value.is_floating_point() and value.requires_grad and grad is not None]
            if differentiable:
                grads=torch.autograd.grad([x for x,_ in differentiable],inputs,
                    grad_outputs=[g for _,g in differentiable],allow_unused=True)
            else:grads=[None]*len(inputs)
        # The dense reference keeps zero-valued branches in its graph. Return
        # explicit zeros for unused input derivatives to retain that behavior.
        grads=tuple(torch.zeros_like(value) if grad is None else grad for value,grad in zip(inputs,grads))
        return (None,*grads,None,None)


class SelectedNormalAdjoint:
    def __init__(self,reference,*,with_history=False):
        self.reference=reference;self.with_history=with_history;self.last_schema=None
        self.stats=dict(forward_calls=0,backward_calls=0,
            full_original_forward_search=True,original_boundary_tie_selection=True,
            selected_branch_adjoint=True,higher_order_derivatives_supported=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            native_or_training_admitted=False)

    def __call__(self,velocity,omega,*,gap,normal,lever,boundary,side,dt,upstream_bound=None):
        history=torch.zeros_like(gap) if upstream_bound is None else upstream_bound
        if torch.is_tensor(side) or torch.is_tensor(dt):
            raise ValueError('This candidate retains the declared fixed scalar side/control time contract')
        values=_SelectedNormalAdjoint.apply(self,velocity,omega,gap,normal,lever,boundary,history,side,dt)
        keys,metadata=self.last_schema
        return (*values[:4],dict(metadata,**dict(zip(keys,values[4:]))))


class SelectedAdjointGroup:
    def __init__(self):self.owners={}
    @property
    def backward_calls(self):return sum(owner.stats['backward_calls'] for owner in self.owners.values())
    def snapshot(self):
        return dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            full_original_forward=True,backward_calls=self.backward_calls,
            instances=[owner.stats.copy() for owner in self.owners.values()],
            NN_parameters_changed=False,physical_equations_changed=False)


def install(model):
    """Route this model's differentiable projections through the exact adjoint.

    The complete existing graph executor remains the forward implementation.
    Other models/physics copies and no-grad inference retain their old route.
    """
    import load_aware_step
    import normal_projection_graph_candidate as graphs
    import normal_projection_history_candidate as history
    if not hasattr(load_aware_step,'_normal_projection_graph_handle'):
        raise RuntimeError('Install the original complete normal graph executor first')
    model.physics._selected_normal_adjoint_enabled=True
    if hasattr(graphs,'_selected_normal_adjoint_group'):
        return graphs._selected_normal_adjoint_group
    group=SelectedAdjointGroup()
    original=graphs.GraphNormalProjection.__call__
    def route(handle,velocity,omega,**kwargs):
        active=history._ACTIVE_PHYSICS.get()
        enabled=(torch.is_grad_enabled() and active is not None
            and getattr(active,'_selected_normal_adjoint_enabled',False))
        if not enabled:return original(handle,velocity,omega,**kwargs)
        key=id(handle)
        if key not in group.owners:
            def reference(v,w,**kw):return original(handle,v,w,**kw)
            group.owners[key]=SelectedNormalAdjoint(reference,with_history=handle.with_history)
        return group.owners[key](velocity,omega,**kwargs)
    graphs.GraphNormalProjection.__call__=route
    graphs._selected_normal_adjoint_group=group
    return group
