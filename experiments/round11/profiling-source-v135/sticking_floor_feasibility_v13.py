"""Validate grasp sticking against floor inequalities after its impulse solve.

An unsupported ballistic prediction may hit the floor even when a feasible
squeezed grasp would support the part. The existing analytical sticking
candidate must be tested using its own velocities, force and friction budget.
"""
from pathlib import Path
import hashlib,inspect,sys

def install(physics):
    import contact_math_kernel as module
    if getattr(module,'_sticking_floor_candidate_v13',False):return dict(already_installed=True)
    original=module.make_contact_kernel;source=inspect.getsource(original)
    anchor='qualifies=touching&(~floor_physical_active)'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''sticking_relative=target_velocity[:,None]+torch.cross(target_omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
        sticking_margin=(sticking_relative*normal).sum(-1)+bias
        sticking_scale=(sticking_relative.abs()*normal.abs()).sum(-1)+bias.abs()
        sticking_tol=torch.finfo(gap.dtype).eps*128*sticking_scale.clamp_min(1e-12)
        qualifies=touching&(sticking_margin[:,2:]>=-sticking_tol[:,2:]).all(-1)''')
    namespace=dict(original.__globals__);exec(compile(source,'<qawm-sticking-floor-feasibility-v13>','exec'),namespace)
    replacement=namespace['make_contact_kernel']
    for loaded in list(sys.modules.values()):
        if loaded is not None and getattr(loaded,'make_contact_kernel',None) is original:setattr(loaded,'make_contact_kernel',replacement)
    module._sticking_floor_candidate_v13=True
    for name in ['_core','_repair_core','_core_signature','_repair_signature']:
        if hasattr(physics,name):setattr(physics,name,None)
    return dict(schema='qawm-sticking-candidate-floor-feasibility-v13',
        original_traction_force_moment_and_normal_checks_retained=True,free_fall_does_not_preempt_supported_grasp=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
