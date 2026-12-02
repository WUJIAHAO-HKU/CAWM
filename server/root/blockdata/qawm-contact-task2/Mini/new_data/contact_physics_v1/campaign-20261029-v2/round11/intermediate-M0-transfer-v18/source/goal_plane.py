"""Neural image measurements of a declared static planar marker.

Only RGB-predicted pixels/visibility, public calibration and the declared
support-plane height enter this estimator. Marker XY is never supplied.
"""
import math
import torch
from torch.nn import functional as F

MARKER_LAYER_OFFSET_M=.15e-6

def goal_plane_measurement(pixel,visibility,intrinsic,camera_to_world,support_z,
        *,visibility_gate=.5,max_reprojection_px=3.,min_incidence_deg=1.,image_size=512):
    out_dtype=pixel.dtype;pixel=pixel.double();K=intrinsic.double();c2w=camera_to_world.double()
    probability=visibility.double();B,V,_=pixel.shape
    homogeneous=torch.cat((pixel,torch.ones_like(pixel[...,:1])),-1)
    ray=F.normalize(torch.einsum('bvij,bvj->bvi',c2w[:,:,:3,:3],
        torch.linalg.solve(K,homogeneous[...,None])[...,0]),dim=-1)
    origin=c2w[:,:,:3,3];z=support_z.reshape(B).double()+MARKER_LAYER_OFFSET_M
    finite=torch.isfinite(pixel).all(-1)&torch.isfinite(ray).all(-1)&torch.isfinite(probability)
    visible=(probability>=visibility_gate)&finite&(pixel>=0).all(-1)&(pixel<image_size).all(-1)
    incidence=ray[...,2].abs()
    distance=(z[:,None]-origin[...,2])/torch.where(ray[...,2].abs()>1e-15,ray[...,2],torch.ones_like(ray[...,2]))
    ray_valid=(incidence>=math.sin(math.radians(min_incidence_deg)))&(distance>1e-9)&finite
    # Every declared-visible view participates. Do not choose a convenient view
    # to conceal another visible camera's incompatible image evidence.
    usable=visible&ray_valid
    projection=torch.eye(3,device=pixel.device,dtype=pixel.dtype)-ray[...,None]*ray[...,None,:]
    projection=torch.nan_to_num(projection)
    A=(projection*usable[...,None,None]).sum(1)
    rhs=torch.einsum('bvij,bvj->bi',projection*usable[...,None,None],origin)
    matrix=A[:,:2,:2];eigen=torch.linalg.eigvalsh(matrix)
    condition=eigen[:,0]/eigen[:,-1].clamp_min(1e-15)
    xy=torch.linalg.solve(matrix+torch.eye(2,device=pixel.device,dtype=pixel.dtype)[None]*1e-12,
        (rhs[:,:2]-A[:,:2,2]*z[:,None])[...,None])[...,0]
    marker=torch.cat((xy,z[:,None]),-1)
    camera=torch.einsum('bvji,bvj->bvi',c2w[:,:,:3,:3],marker[:,None]-origin)
    projected=torch.einsum('bvij,bvj->bvi',K,camera)
    projected=projected[...,:2]/projected[...,2:3].clamp_min(1e-12)
    error=(projected-pixel).norm(dim=-1)
    valid=(visible.any(1)&((~visible)|ray_valid).all(1)&(condition>1e-5)
        &((~visible)|(camera[...,2]>1e-9)).all(1)
        &((~visible)|(error<=max_reprojection_px)).all(1)&torch.isfinite(marker).all(-1))
    confidence=torch.where(visible,probability,torch.ones_like(probability)).amin(1,keepdim=True)
    confidence=torch.where(valid[:,None],confidence,torch.zeros_like(confidence))
    return marker.to(out_dtype),valid[:,None],confidence.to(out_dtype),dict(
        visible_views=visible,usable_views=usable,ray_positive_depth=distance>1e-9,
        ray_incidence_deg=torch.rad2deg(torch.asin(incidence.clamp(0,1))).to(out_dtype),
        condition_ratio=condition.to(out_dtype),reprojection_px=error.to(out_dtype),
        marker_plane_z_m=z.to(out_dtype),fresh_valid=valid[:,None])
