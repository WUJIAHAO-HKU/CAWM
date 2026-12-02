"""Keep predicted object corners observable with the declared wrist mount.

All predictions come from the complete learned/physical world model. Camera
motion uses public robot kinematics and the current calibrated optical pose;
no object truth or task-action template enters the optimizer. This additional
planning constraint is recorded separately from physical feasibility.
"""
import itertools
import sys
import torch

def future_cameras(initial,state,camera_to_world):
    batch=len(state.hand_position_m)
    current=camera_to_world.expand(batch,-1,-1,-1)
    result=current.clone()
    delta=state.finger_rotation_m[:,0]@initial.finger_rotation_m[:,0].transpose(-1,-2)
    result[:,1,:3,:3]=delta@current[:,1,:3,:3]
    offset=current[:,1,:3,3]-initial.hand_position_m
    result[:,1,:3,3]=state.hand_position_m+torch.einsum('bij,bj->bi',delta,offset)
    return result

def rotation(q):
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(-1,3,3)

def project_corners(state,intrinsic,camera_to_world,half_side_m):
    signs=state.object_position_m.new_tensor(list(itertools.product([-1.,1.],repeat=3)))
    corners=state.object_position_m[:,None]+torch.einsum('bij,nj->bni',rotation(state.object_quaternion_wxyz),signs*half_side_m)
    local=torch.einsum('bvji,bvnj->bvni',camera_to_world[:,:,:3,:3],corners[:,None]-camera_to_world[:,:,:3,3][:,:,None])
    image=torch.einsum('bvij,bvnj->bvni',intrinsic.expand(len(corners),-1,-1,-1),local)
    return image[...,:2]/image[...,2:3].clamp_min(1e-12),local[...,2]

def install(policy,margin_px=8.,robot_domain=None):
    model=policy.model;planner=policy.planner
    module=next(sys.modules[base.__module__] for base in planner.__class__.__mro__
        if base.__module__ in sys.modules and hasattr(sys.modules[base.__module__],'trajectory_scores'))
    original_scores=module.trajectory_scores;original_imagine=model.imagine
    class Constraint:
        def __init__(self):self.observation=None;self.records=[]
        def update(self,observation):self.observation=observation;self.records=[]
    handle=Constraint()
    def imagine(belief,actions,**kw):
        if handle.observation is None:raise RuntimeError('Current public camera calibration required')
        pred=original_imagine(belief,actions,**kw);flags=[];ranges=[];domain_flags=[]
        for state in pred.states:
            cameras=future_cameras(belief.physical,state,handle.observation.camera_to_world)
            pixel,depth=project_corners(state,handle.observation.intrinsic,cameras,model.cfg.cube_half_side_m)
            visible=(depth>0)&torch.isfinite(pixel).all(-1)&(pixel>=margin_px).all(-1)&(pixel<model.cfg.image_size-margin_px).all(-1)
            flags.append(visible.all(-1).all(-1))
            if robot_domain is None:raise RuntimeError('Declared robot command domain required')
            aperture=state.commanded_aperture_m[:,0]
            guard=robot_domain['float32_command_guard_m']
            floor=handle.observation.support_plane_z_m[:,0]+robot_domain['command_height_above_support_min_m']+guard
            command_valid=(aperture>=robot_domain['aperture_min_m']+guard)&(aperture<=robot_domain['aperture_max_m']-guard)
            command_valid &= state.commanded_position_m[:,2]>=floor
            domain_flags.append(command_valid)
            ranges.append(torch.stack((pixel.amin(-2),pixel.amax(-2)),-2))
        pred.observability_validity=torch.stack(flags,1)
        pred.robot_domain_validity=torch.stack(domain_flags,1)
        handle.records.append(dict(observability_validity=pred.observability_validity.detach().cpu().tolist(),
            projected_corner_bounds_px=torch.stack(ranges,1).detach().cpu().tolist(),
            physical_step_validity_unchanged=pred.step_validity.detach().cpu().tolist(),
            robot_command_domain_validity=pred.robot_domain_validity.detach().cpu().tolist(),
            declared_robot_command_domain=robot_domain,
            margin_px=margin_px,occlusion_prediction_claimed=False))
        return pred
    def scores(pred,budget):
        value,valid=original_scores(pred,budget)
        flags=getattr(pred,'observability_validity',None)
        if flags is None:raise RuntimeError('Missing camera-observability evaluation')
        return value,valid&flags.all(1)&pred.robot_domain_validity.all(1)
    model.imagine=imagine;module.trajectory_scores=scores
    return handle
