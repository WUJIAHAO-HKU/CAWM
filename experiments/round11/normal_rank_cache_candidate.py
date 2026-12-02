"""Reuse detached rank spectra only for byte-equal contact geometry.

All active bases, KKT solves, constraints and boundary-branch choices remain
the original program. This cache does not reuse velocities, impulses, neural
outputs or the differentiable matrix. It is an unadmitted execution candidate.
"""
import hashlib
import inspect
import textwrap
import time

import torch


class RankCache:
    def __init__(self):
        self.last=None
        self.stats=dict(hits=0,misses=0,disabled_calls=0,eigen_batches_computed=0,
            all_geometry_values_compared=True,differentiable_matrices_recomputed=True,
            physical_constraints_removed=False)

    def values(self, normal, lever, side, metric, constraints, enabled=True):
        key=(tuple(normal.shape),normal.dtype,normal.device,side,tuple(metric.shape),metric.dtype,metric.device)
        with torch.no_grad():
            if enabled and self.last is not None:
                old_key,n,r,m,values=self.last
                if key==old_key and torch.equal(normal,n) and torch.equal(lever,r) and torch.equal(metric,m):
                    self.stats['hits']+=1
                    return values
            if enabled:self.stats['misses']+=1
            else:self.stats['disabled_calls']+=1
            from normal_feasibility import _indices
            n,r=normal.detach(),lever.detach()
            A=torch.cat((n,torch.cross(r/side,n,dim=-1)),-1)
            values=[]
            for k in range(1,min(6,constraints)+1):
                rows=A[:,_indices(constraints,k,normal.device)]
                W=torch.einsum('bcid,d,bcjd->bcij',rows,metric,rows)
                values.append(torch.linalg.eigvalsh(W))
                self.stats['eigen_batches_computed']+=1
            if enabled:
                self.last=(key,normal.detach().clone(),lever.detach().clone(),metric.detach().clone(),values)
            return values


def _rank_values(handle, normal, lever, side, metric, constraints):
    import normal_projection_history_candidate as history
    active=history._ACTIVE_PHYSICS.get()
    enabled=active is not None and getattr(active,'_normal_rank_cache_enabled',False)
    return handle._qawm_rank_cache.values(normal,lever,side,metric,constraints,enabled=enabled)


def install(model):
    import load_aware_step
    from normal_projection_graph_candidate import GraphNormalProjection
    group=load_aware_step._normal_projection_graph_handle
    source=textwrap.dedent(inspect.getsource(GraphNormalProjection.__call__))
    original='''    with torch.no_grad():
        n, r = normal.detach(), lever.detach()
        A = torch.cat((n, torch.cross(r/side, n, dim=-1)), -1)
        eigen_values = []
        for k in range(1, min(6, gap.shape[1])+1):
            rows = A[:, _indices(gap.shape[1], k, velocity.device)]
            W = torch.einsum('bcid,d,bcjd->bcij', rows, self.metrics[metric_key], rows)
            eigen_values.append(torch.linalg.eigvalsh(W))'''
    if source.count(original)!=1:
        raise RuntimeError('The installed complete normal rank program differs')
    changed=source.replace(original,
        '    eigen_values = _qawm_rank_values(self,normal,lever,side,self.metrics[metric_key],gap.shape[1])',1)
    namespace=dict(GraphNormalProjection.__call__.__globals__,_qawm_rank_values=_rank_values)
    exec(compile('import torch\n'+changed,'<exact-detached-rank-reuse>','exec'),namespace)
    cls=type('RankCachedNormalProjection',(GraphNormalProjection,),{'__call__':namespace['__call__']})
    for handle in group.handles:
        if hasattr(handle,'_qawm_rank_cache'):
            raise RuntimeError('Rank reuse already installed')
        handle._qawm_rank_cache=RankCache()
        handle.__class__=cls
    model.physics._normal_rank_cache_enabled=True
    return dict(parent_projection_call_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        installed_epoch=time.time(),source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),
        complete_active_basis_enumeration_preserved=True,neural_architecture_unchanged=True)


def statistics():
    import load_aware_step
    group=load_aware_step._normal_projection_graph_handle
    return [dict(handle._qawm_rank_cache.stats) for handle in group.handles]
