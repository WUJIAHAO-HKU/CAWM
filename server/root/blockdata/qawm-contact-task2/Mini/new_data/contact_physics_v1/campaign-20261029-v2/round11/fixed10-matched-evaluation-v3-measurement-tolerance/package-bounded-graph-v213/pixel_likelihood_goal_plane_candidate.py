"""Static known-plane marker fit in the actual image measurement metric.

Both visible cameras contribute. The original visibility, positive-depth,
incidence, conditioning and3px limits stay in force. Only the fitting objective
changes from equal world-ray distances to equal declared pixel measurement noise.
"""
import hashlib
import inspect
import math

import torch


def make_measurement(reference):
    def measurement(pixel,visibility,intrinsic,camera_to_world,support_z,*,
                    visibility_gate=.5,max_reprojection_px=3.,min_incidence_deg=1.,image_size=512):
        original,_,_,prior=reference(pixel,visibility,intrinsic,camera_to_world,support_z,
            visibility_gate=visibility_gate,max_reprojection_px=max_reprojection_px,
            min_incidence_deg=min_incidence_deg,image_size=image_size)
        dtype=pixel.dtype;p=pixel.double();K=intrinsic.double();c2w=camera_to_world.double()
        probability=visibility.double();marker=original.double()
        finite=torch.isfinite(p).all(-1)&torch.isfinite(probability)
        visible=(probability>=visibility_gate)&finite&(p>=0).all(-1)&(p<image_size).all(-1)
        usable=prior['usable_views'];weight=usable.to(p.dtype)
        world_to_camera=c2w[:,:,:3,:3].transpose(-1,-2)
        projection=K@world_to_camera
        origin=c2w[:,:,:3,3]
        eye=torch.eye(2,dtype=p.dtype,device=p.device)[None]
        solved=torch.ones(len(p),dtype=torch.bool,device=p.device)
        def project(value):
            camera=torch.einsum('bvij,bvj->bvi',world_to_camera,value[:,None]-origin)
            image=torch.einsum('bvij,bvj->bvi',K,camera)
            denominator=image[...,2:3]
            safe=torch.where(denominator.abs()>1e-15,denominator,torch.ones_like(denominator))
            xy=image[...,:2]/safe
            jacobian=(projection[...,:2,:2]*safe[...,None]-image[...,:2,None]*projection[...,2:3,:2])/safe[...,None].square()
            return camera,xy,jacobian
        for _ in range(5):
            _,xy,J=project(marker)
            error=torch.nan_to_num(xy-p)
            J=torch.nan_to_num(J)
            H=torch.einsum('bvoi,bvoj,bv->bij',J,J,weight)
            rhs=torch.einsum('bvoi,bvo,bv->bi',J,error,weight)
            eigen=torch.linalg.eigvalsh(H.detach())
            nonsingular=(eigen[:,0]>0)&torch.isfinite(H).all(-1).all(-1)
            safe_H=torch.where(nonsingular[:,None,None],H,eye)
            delta,info=torch.linalg.solve_ex(safe_H,rhs[...,None],check_errors=False)
            solved=solved&nonsingular&(info==0)&torch.isfinite(delta).all(-1).all(-1)
            update=delta[...,0]
            marker=torch.cat((marker[:,:2]-torch.where(solved[:,None],update,torch.zeros_like(update)),marker[:,2:]),-1)
        camera,projected,J=project(marker)
        error=(projected-p).norm(dim=-1)
        ray_valid=prior['ray_positive_depth']&(prior['ray_incidence_deg']>=min_incidence_deg)
        valid=(visible.any(1)&((~visible)|ray_valid).all(1)&(prior['condition_ratio']>1e-5)
            &((~visible)|(camera[...,2]>1e-9)).all(1)
            &((~visible)|(error<=max_reprojection_px)).all(1)&torch.isfinite(marker).all(-1)&solved)
        confidence=torch.where(visible,probability,torch.ones_like(probability)).amin(1,keepdim=True)
        confidence=torch.where(valid[:,None],confidence,torch.zeros_like(confidence))
        audit=dict(prior,original_world_ray_reprojection_px=prior['reprojection_px'],
            reprojection_px=error.to(dtype),fresh_valid=valid[:,None],
            pixel_likelihood_iterations=5,all_visible_cameras_retained=True,
            fitting_metric='sum squared RGB-predicted pixel reprojection residuals at declared equal1px noise floor',
            visibility_gate=visibility_gate,max_reprojection_px=max_reprojection_px,min_incidence_deg=min_incidence_deg,
            numerical_solve_valid=solved,simulator_pose_or_goal_used=False)
        return marker.to(dtype),valid[:,None],confidence.to(dtype),audit
    return measurement


def install(model):
    import goal_plane
    if hasattr(goal_plane,'_pixel_likelihood_reference'):
        reference=goal_plane._pixel_likelihood_reference
    else:
        reference=goal_plane.goal_plane_measurement
        goal_plane._pixel_likelihood_reference=reference
        goal_plane.goal_plane_measurement=make_measurement(reference)
    return dict(source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),
        original_estimator_source_sha256=hashlib.sha256(inspect.getsource(reference).encode()).hexdigest(),
        all_original_visibility_and_geometry_limits_retained=True,all_visible_cameras_retained=True,
        neural_modules_or_weights_changed=False,known_plane_only_no_goal_XY_prior=True,
        scope='Versioned image measurement metric candidate; independent qualification required')
