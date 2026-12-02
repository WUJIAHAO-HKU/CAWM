"""Image-space weak labels, nine visible events and proper-scoring losses."""
import itertools,math
import torch
import torch.nn.functional as F

MEASUREMENT_SIGMA_PX=1.0  # Same fixed image noise floor as Gaussian reprojection NLL.
from full_model import project_points,project_cube_corners,_rotation6d_to_quaternion,_triangulate


def masked_mean(value,mask):
    mask=mask.to(value.dtype)
    while mask.ndim<value.ndim:mask=mask.unsqueeze(-1)
    count=mask.expand_as(value).sum()
    return (value*mask).sum()/count.clamp_min(1),count.detach()


def cube_permutations(device):
    signs=torch.tensor(list(itertools.product((-1.,1.),repeat=3)),device=device)
    rows=[]
    for order in itertools.permutations(range(3)):
        for flips in itertools.product((-1.,1.),repeat=3):
            m=torch.eye(3,device=device)[:,order]*signs.new_tensor(flips)[None]
            if torch.linalg.det(m)>0:
                moved=signs@m.T
                rows.append(((moved[:,None]-signs[None]).square().sum(-1)).argmin(-1))
    return torch.stack(rows)


def symmetric_corner_loss(pred,target,visible,image_size):
    """ONE cube permutation shared by both views; unknown corners stay masked."""
    permutations=cube_permutations(pred.device)
    options=pred[:,:,permutations,:].permute(0,2,1,3,4)
    target_options=target[:,None].expand_as(options)
    residual=F.smooth_l1_loss(options/image_size,target_options/image_size,reduction='none',beta=.01).sum(-1)
    weights=visible[:,None].to(pred.dtype)
    score=(residual*weights).sum((-1,-2))/weights.sum((-1,-2)).clamp_min(1)
    chosen=score.argmin(-1)
    per=score[torch.arange(len(pred),device=pred.device),chosen]
    return masked_mean(per,visible.sum((-1,-2))>0)[0],chosen


def heatmap_loss(logits,pixels,visible,image_size):
    B,V,K,H,W=logits.shape
    xs=(torch.arange(W,device=logits.device,dtype=logits.dtype)+.5)*image_size/W
    ys=(torch.arange(H,device=logits.device,dtype=logits.dtype)+.5)*image_size/H
    delta_x=xs[None,None,None,None,:]-pixels[...,0,None,None]
    delta_y=ys[None,None,None,:,None]-pixels[...,1,None,None]
    # One heatmap cell standard deviation; pixel convention matches softargmax.
    target=torch.exp(-.5*(delta_x.square()+delta_y.square())/(image_size/H)**2)
    target=target/target.sum((-1,-2),keepdim=True).clamp_min(1e-12)
    ce=-(target*F.log_softmax(logits.flatten(-2),-1).reshape_as(logits)).sum((-1,-2))
    return masked_mean(ce,visible)[0]


def gaussian_reprojection_nll(position,sigma_xyz,target,mask,K,c2w,measurement_sigma_px=1.):
    """Proper Gaussian score for RGB weak COM, NOT 3D-truth calibration."""
    camera=torch.einsum('bvji,bvj->bvi',c2w[:,:,:3,:3],position[:,None]-c2w[:,:,:3,3])
    homogeneous=torch.einsum('bvij,bvj->bvi',K,camera)
    denominator=homogeneous[...,2].clamp_min(1e-9)
    pixel=homogeneous[...,:2]/denominator[...,None]
    Jcam=(K[:,:,:2,:]-pixel[...,None]*K[:,:,2:3,:])/denominator[...,None,None]
    J=Jcam@c2w[:,:,:3,:3].transpose(-1,-2)
    cov=(J*sigma_xyz[:,None,None,:].square())@J.transpose(-1,-2)
    cov=cov+torch.eye(2,device=cov.device,dtype=cov.dtype)*(measurement_sigma_px**2)
    error=(pixel-target)[...,None]
    solve=torch.linalg.solve(cov,error)
    mahalanobis=(error.transpose(-1,-2)@solve)[...,0,0]
    score=.5*(mahalanobis+torch.linalg.slogdet(cov).logabsdet+2*math.log(2*math.pi))
    valid=mask.bool()&(camera[...,2]>1e-9)&torch.isfinite(score)
    loss,count=masked_mean(torch.nan_to_num(score),valid)
    # Ellipse coverage is conditional on RGB weak-label availability.
    cal=dict(count=int(count),ellipse_68_count=int(((mahalanobis<=2.2789)&valid).sum()),
             ellipse_95_count=int(((mahalanobis<=5.9915)&valid).sum()))
    return loss,cal


def event_loss(logits,target,mask,confidence):
    if logits.shape!=target.shape or logits.shape[-2:]!=(3,3):raise ValueError('Nine per-edge events required')
    weight=mask.to(logits.dtype)*confidence
    loss,count=masked_mean(F.binary_cross_entropy_with_logits(logits,target,reduction='none'),weight)
    return loss,dict(weighted_support=float(count),known_slots=int(mask.bool().sum()),
        positive=((target>=.5)&mask.bool()).sum(0).detach().cpu().tolist(),
        negative=((target<.5)&mask.bool()).sum(0).detach().cpu().tolist())


def current_visual_losses(model,belief,o,raw_labels,fit,frame,*,batched=False):
    take=lambda values:values[frame] if batched else values[frame:frame+1]
    pixels=take(raw_labels['keypoints_xy_px']).to(o.rgb.device).clone()
    visible=take(raw_labels['keypoints_visible']).to(o.rgb.device).clone()
    image_visible=visible.clone()
    # Gold-region centroid is discarded for the physical-object channel.
    pixels[:,:,0]=take(fit['com_projection_px']).to(pixels)
    visible[:,:,0]=take(fit['com_projection_visible']).to(visible)*take(fit['fit_valid'])[:,None].to(visible)
    pixels[:,:,1]=take(fit['marker_projection_px']).to(pixels)
    visible[:,:,1]=take(fit['marker_reference_valid']).to(visible)
    heat=heatmap_loss(belief.heatmap_logits,pixels,visible,model.cfg.image_size)
    coord=masked_mean(((belief.keypoint_pixels-pixels)/MEASUREMENT_SIGMA_PX).square().sum(-1),visible)[0]
    # Visible RGB plus a failed fit is UNKNOWN, not an invisibility negative.
    # Independently absent RGB regions retain their original weak negative. Colour-region centroids remain excluded
    # from the COM coordinate supervision. Goal image labels are independent.
    vis_known=torch.ones_like(visible,dtype=torch.bool)
    vis_known[:,:,0]=(~image_visible[:,:,0].bool())|visible[:,:,0].bool()
    visibility_target=image_visible.to(belief.visibility_logits.dtype).clone()
    # Reliable fitted COM evidence takes precedence over failed colour detection.
    visibility_target[:,:,0]=visible[:,:,0].to(visibility_target.dtype)
    # Marker visibility means a supported geometric reference, not any cyan pixel.
    visibility_target[:,:,1]=visible[:,:,1].to(visibility_target.dtype)
    vis=masked_mean(F.binary_cross_entropy_with_logits(belief.visibility_logits,visibility_target,reduction='none'),vis_known)[0]
    # Geometry-rejected samples still train the raw neural image estimator.
    # Never replace the predicted centre with the fitted target centre.
    point,_,_=_triangulate(belief.keypoint_pixels,o.intrinsic,o.camera_to_world,return_diagnostics=True)
    q=_rotation6d_to_quaternion(belief.orientation_raw)
    corner,depth=project_cube_corners(point[:,0],q,o.intrinsic,o.camera_to_world,model.cfg.cube_half_side_m)
    mask=take(fit['object_corners_visible']).to(corner)*take(fit['fit_valid'])[:,None,None].to(corner)*(depth>1e-9)
    corners,_=symmetric_corner_loss(corner,take(fit['object_corners_px']).to(corner),mask,model.cfg.image_size)
    nll,cal=gaussian_reprojection_nll(point[:,0],belief.geometry_uncertainty_m,
        take(fit['com_projection_px']).to(point),visible[:,:,0],o.intrinsic,o.camera_to_world)
    # Soft consistency on the RAW neural centre/orientation. This is not pose
    # replacement, surface snapping, or a simulator-derived target.
    from dataclasses import replace
    from full_model import _quaternion_yaw
    raw_state=replace(belief.physical,object_position_m=point[:,0],object_quaternion_wxyz=q,object_yaw_rad=_quaternion_yaw(q))
    gaps,_,_=model.physics.gaps_and_normals(raw_state)
    projected,positive_depth=project_points(point[:,0,None],o.intrinsic,o.camera_to_world)
    geometry_mask=take(fit['fit_valid']).to(point).bool()&(positive_depth[:,:,0]>1e-9).all(-1)&torch.isfinite(gaps).all(-1)
    geom=masked_mean(((-gaps).clamp_min(0)/model.cfg.contact_gate_m).square().mean(-1),geometry_mask)[0]
    return dict(heatmap=heat,coordinate=coord,visibility=vis,current_corners=corners,current_uncertainty_nll=nll,
        raw_neural_CAD_nonpenetration=geom),dict(
        COM_reference_visible=int(visible[:,:,0].sum()),corner_reference_visible=int(mask.sum()),uncertainty_calibration=cal,
        visibility_known=vis_known.sum((0,1)).detach().cpu().tolist(),
        object_visibility_unknown=int((~vis_known[:,:,0]).sum()),
        visible_colour_but_COM_reference_unknown=int((image_visible[:,:,0].bool()&~vis_known[:,:,0]).sum()))



def visual_attachment_bag_loss(logits, target, mask):
    # ANY-finger visual attachment evidence; no left/right truth assignment.
    any_finger = 1 - torch.sigmoid(-logits[:, :2, 0]).prod(-1)
    loss = F.binary_cross_entropy(any_finger.clamp(1e-6, 1-1e-6), target[:, 0, 0], reduction='none')
    return masked_mean(loss, mask[:, 0, 0])[0]
