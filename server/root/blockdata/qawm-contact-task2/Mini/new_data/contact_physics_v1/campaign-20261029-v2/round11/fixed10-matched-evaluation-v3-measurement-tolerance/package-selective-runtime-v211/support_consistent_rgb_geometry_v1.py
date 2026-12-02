"""Constrain current RGB triangulation by the declared support geometry.

For a known cube entirely above the support footprint, its centre cannot lie
below support_top+half_side for any orientation. A correction is accepted only
inside the original stereo-valid set and the same3px reprojection budget.
Contact labels/probabilities and all visibility/validity thresholds are retained.
"""
from pathlib import Path
import hashlib,math,sys,types
import torch


def support_consistent_point(point,pixel,intrinsic,camera_to_world,diag,observation,half_side_m,max_reprojection_px=3.):
    raw=point[:,0];lower=observation.support_plane_z_m[:,0]+half_side_m
    inside=((raw[:,:2]-observation.support_center_xy_m).abs()+math.sqrt(3)*half_side_m
        <=observation.support_half_width_m).all(-1)
    corrected=torch.cat((raw[:,:2],torch.maximum(raw[:,2],lower)[:,None]),-1)
    optical=torch.einsum('bvji,bvj->bvi',camera_to_world[:,:,:3,:3],corrected[:,None]-camera_to_world[:,:,:3,3])
    homogeneous=torch.einsum('bvij,bvj->bvi',intrinsic,optical)
    projected=homogeneous[...,:2]/homogeneous[...,2:3].clamp_min(1e-12)
    residual=(projected-pixel[:,:,0]).norm(dim=-1)
    usable=diag['valid'][:,0]&inside&(raw[:,2]<lower)
    usable &= torch.isfinite(corrected).all(-1)&torch.isfinite(projected).all(-1).all(-1)
    usable &= (optical[...,2]>0).all(-1)&(residual<=max_reprojection_px).all(-1)
    usable &= (projected>=0).all(-1).all(-1)&(projected<512).all(-1).all(-1)
    selected=torch.where(usable[:,None],corrected,raw)
    result=point.clone();result[:,0]=selected
    audit=dict(orientation_independent_cube_lower_bound=True,known_support_footprint=inside,
        raw_center_height_above_support_m=raw[:,2]-observation.support_plane_z_m[:,0],
        raw_lower_bound_violation_m=(lower-raw[:,2]).clamp_min(0),
        current_RGB_correction_applied=usable,accepted_vertical_correction_m=selected[:,2]-raw[:,2],
        constrained_reprojection_error_px=residual,maximum_reprojection_error_px=max_reprojection_px,
        contact_or_visibility_truth_used=False,geometry_valid_flags_promoted=False)
    updated=dict(diag)
    if 'per_view_reprojection_px' in updated:
        values=updated['per_view_reprojection_px'].clone()
        values[:,:,0]=torch.where(usable[:,None],residual,values[:,:,0]);updated['per_view_reprojection_px']=values
    updated['support_constraint_audit']=audit
    return result,updated,audit


def install(model):
    if getattr(model,'_support_consistent_RGB_installed',False):raise RuntimeError('Support geometry constraint already installed')
    original=model._observe_rgb;module=sys.modules['full_model'];reference=module._triangulate
    receipt=dict(schema='qawm-current-RGB-known-support-consistency-v1',records=[],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        current_RGB_plus_declared_cube_and_support_only=True,neural_architecture_or_weights_changed=False,
        original_visibility_parallax_conditioning_and3px_limits_retained=True,
        contact_probabilities_or_labels_overridden=False,formal_task_result=None)

    def observe(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        before=module._triangulate
        def constrained(pixel,intrinsic,camera_to_world,**kwargs):
            point,ray,diag=reference(pixel,intrinsic,camera_to_world,**kwargs)
            corrected,diag,audit=support_consistent_point(point,pixel,intrinsic,camera_to_world,diag,
                observation,self.cfg.cube_half_side_m)
            receipt['records'].append({k:(v.detach().cpu().tolist() if torch.is_tensor(v) else v) for k,v in audit.items()})
            return corrected,ray,diag
        module._triangulate=constrained
        try:return original(observation,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        finally:module._triangulate=before

    model._observe_rgb=types.MethodType(observe,model)
    model._support_consistent_RGB_installed=True
    return receipt
