"""Shared complete-model physics repair for training and development inference."""
from dataclasses import asdict
from types import SimpleNamespace
from pathlib import Path
import hashlib

def install_math(model,condition_path):
    from contact_batch_independence_v7 import install as boxes
    from sticking_floor_feasibility_v13 import install as sticking
    from matched_contact_activation_v19 import install as activation
    return dict(boxes=boxes(model.physics),sticking=sticking(model.physics),activation=activation(model,condition_path))

def install_kinematics(model,*,install_shared_integrator=True):
    from estimated_contact_geometry_v12 import install as geometry
    from actuator_tracking_v9 import install as target
    from synchronous_contact_integration_v21 import install as synchronous
    result=dict(estimated_geometry=geometry(model.physics,maximum_offset_m=20e-6),target_coordinates=target(model.physics))
    if install_shared_integrator:result['synchronous_integration']=synchronous(model.physics)
    return result

def install(model,reference_physics=None,*,native_condition_path):
    inventory=[(n,tuple(p.shape),id(p)) for n,p in model.named_parameters()]
    result=dict(schema='qawm-complete-grasp-dynamics-repair-v22',math=install_math(model,native_condition_path),
        kinematics=install_kinematics(model),estimated_geometry_approximation=True,native_scene_or_endpoint_changed=False)
    if reference_physics is not None:
        proxy=SimpleNamespace(physics=reference_physics,cfg=model.cfg)
        result['reference']=dict(math=install_math(proxy,native_condition_path),kinematics=install_kinematics(proxy,install_shared_integrator=False))
    if inventory!=[(n,tuple(p.shape),id(p)) for n,p in model.named_parameters()]:raise RuntimeError('A neural module was changed')
    result['neural_architecture_or_weights_changed']=False
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model.integrated_physics_provenance['grasp_dynamics_repair']=result
    model.force_profile['effective_physics_config']=asdict(model.physics.cfg)
    return result
