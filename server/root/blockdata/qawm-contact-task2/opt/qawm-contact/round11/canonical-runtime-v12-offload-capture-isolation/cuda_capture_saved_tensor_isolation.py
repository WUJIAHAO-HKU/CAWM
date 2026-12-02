"""Keep captured primitive workspaces on GPU inside an outer CPU-offload scope.

The rest of the complete neural/physics graph may still save tensors on CPU.
Identity packing neither changes tensor values nor their derivative program.
"""
import functools
import torch

def install():
    from raw_graph_ad import CanonicalGraphAD
    if getattr(CanonicalGraphAD,'_offload_scope_isolated',False):return
    original=CanonicalGraphAD.__call__
    @functools.wraps(original)
    def call(self,*args,**kwargs):
        with torch.autograd.graph.saved_tensors_hooks(lambda tensor:tensor,lambda tensor:tensor):
            return original(self,*args,**kwargs)
    CanonicalGraphAD.__call__=call
    CanonicalGraphAD._offload_scope_isolated=True
