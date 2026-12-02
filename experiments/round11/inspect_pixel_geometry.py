"""Triangulation scored in the same pixel units as visual training/gating.

The frozen native world-ray least-squares estimator is only an initializer.
Original neural pixels are never replaced by their own reprojected values.
The final residual is always measured against those original observations.
"""
import torch
from torch.nn import functional as F
from Mini.contact_physics_v1.native_model.model import _triangulate as native_triangulate

def triangulate_pixels(pixel,intrinsic,camera_to_world,*,min_parallax_deg=1.,max_reprojection_px=3.,return_diagnostics=False):
    out_dtype=torch.float64 if pixel.dtype==torch.float64 else torch.float32
    measured=pixel.double();K=intrinsic.to(device=pixel.device,dtype=torch.float64)
    c2w=camera_to_world.to(device=pixel.device,dtype=torch.float64)
    point,_,initial=native_triangulate(measured,K,c2w,min_parallax_deg=min_parallax_deg,
        max_reprojection_px=max_reprojection_px,return_diagnostics=True)
    rot=c2w[:,:,:3,:3];origin=c2w[:,:,:3,3]
    def project(p):
        camera=torch.einsum('bvji,bvkj->bvki',rot,p[:,None]-origin[:,:,None])
        h=torch.einsum('bvij,bvkj->bvki',K,camera)
        uv=h[...,:2]/h[...,2:3].clamp_min(1e-12)
        return camera,h,uv
    eligible=((initial['depth_m']>1e-9).all(1)&(initial['parallax_deg']>=min_parallax_deg)
        &(initial['condition_ratio']>1e-5)&torch.isfinite(measured).all(-1).all(1))
    # The safe branch only keeps unused arithmetic finite. An ineligible point
    # is returned unchanged with invalid geometry; it never becomes a pose.
    safe=origin.mean(1)[:,None].expand_as(point)
    estimate=torch.where(eligible[...,None],point,safe)
    for _ in range(5):
        camera,h,uv=project(estimate);residual=uv-measured
        J=(K[:,:,:2,:][:,:,None]-uv[...,None]*K[:,:,2:3,:][:,:,None])/h[...,2:3,None].clamp_min(1e-12)
        J=J@rot.transpose(-1,-2)[:,:,None]
        H=torch.einsum('bvkai,bvkaj->bkij',J,J)
        gradient=torch.einsum('bvkai,bvka->bki',J,residual)
        ridge=H.diagonal(dim1=-2,dim2=-1).sum(-1).clamp_min(1.)*1e-12
        delta=torch.linalg.solve(H+torch.eye(3,device=H.device,dtype=H.dtype)[None,None]*ridge[...,None,None],gradient[...,None])[...,0]
        candidate=estimate-delta;_,_,next_pixel=project(candidate)
        accept=eligible&torch.isfinite(candidate).all(-1)&((next_pixel-measured).square().sum((1,3))<=residual.square().sum((1,3)))
        estimate=torch.where(accept[...,None],candidate,estimate)
    point=torch.where(eligible[...,None],estimate,point)
    camera,_,projected=project(point);error=(projected-measured).norm(dim=-1)
    homogeneous=torch.cat((measured,torch.ones_like(measured[...,:1])),-1)
    direction=F.normalize(torch.einsum('bvij,bvkj->bvki',rot,torch.linalg.solve(K[:,:,None],homogeneous[...,None])[...,0]),dim=-1)
    closest=origin[:,:,None]+((point[:,None]-origin[:,:,None])*direction).sum(-1,keepdim=True)*direction
    ray_error=(closest-point[:,None]).norm(dim=-1).mean(1)
    valid=(eligible&(camera[...,2]>1e-9).all(1)&(error.amax(1)<=max_reprojection_px)
        &torch.isfinite(point).all(-1)&torch.isfinite(error).all(1))
    diagnostic=dict(valid=valid,depth_m=camera[...,2].to(out_dtype),
        parallax_deg=initial['parallax_deg'].to(out_dtype),condition_ratio=initial['condition_ratio'].to(out_dtype),
        reprojection_px=error.amax(1).to(out_dtype),ray_error_m=ray_error.to(out_dtype),
        per_view_reprojection_px=error.to(out_dtype),initializer_reprojection_px=initial['reprojection_px'].to(out_dtype))
    rejected=torch.where(valid,ray_error,torch.full_like(ray_error,float('inf'))).to(out_dtype)
    if return_diagnostics:return point.to(out_dtype),rejected,diagnostic
    return point.to(out_dtype),rejected
