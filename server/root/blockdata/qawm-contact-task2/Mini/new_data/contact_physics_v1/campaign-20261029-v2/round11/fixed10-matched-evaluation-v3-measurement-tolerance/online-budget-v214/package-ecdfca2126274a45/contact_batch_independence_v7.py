"""Resolve degenerate two-finger boxes independently for each candidate."""
from pathlib import Path
import hashlib,inspect,sys


def install(physics):
    import tiny_qp_tensors as module
    if getattr(module,'_rowwise_collapsed_boxes_v7',False):return dict(already_installed=True)
    changed=[]
    for name in ['finger_normal_tensors','finger_normal_prepared']:
        old=getattr(module,name);source=inspect.getsource(old)
        assert source.count('collapsed_all=(u==0).all()')==1
        source=source.replace('collapsed_all=(u==0).all()','collapsed_all=(u==0).all(-1)')
        source=source.replace('torch.where(collapsed_all,torch.where(r<0,u,torch.zeros_like(u)),out)',
                              'torch.where(collapsed_all[:,None],torch.where(r<0,u,torch.zeros_like(u)),out)')
        namespace=dict(old.__globals__);exec(compile(source,'<qawm-rowwise-box-v7>','exec'),namespace)
        replacement=namespace[name]
        # Imported aliases inside the mathematical/repair kernels must share
        # the same correction. No loaded NN tensor or other solver changes.
        for loaded in list(sys.modules.values()):
            if loaded is not None and getattr(loaded,name,None) is old:setattr(loaded,name,replacement)
        changed.append(name)
    module._rowwise_collapsed_boxes_v7=True
    for key in ['_core','_repair_core']:
        if hasattr(physics,key):setattr(physics,key,None)
    return dict(schema='qawm-per-candidate-collapsed-contact-box-v7',changed=changed,
        thresholds_or_physical_laws_changed=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
