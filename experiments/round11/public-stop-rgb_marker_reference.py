"""Infer a planar square marker's centre from RGB edges and camera calibration.

The centre of visible colour pixels shifts under occlusion. A declared square
shape supplies a geometric reference without any simulator goal/pose input.
"""
import numpy as np
from scipy.optimize import least_squares


def fit_view(rgb,K,T,plane_z_m,span_m=66e-6,line_width_m=2e-6):
    image=np.asarray(rgb,dtype=float)/255.
    r,g,b=image[...,0],image[...,1],image[...,2]
    mask=(g>.35)&(b>.3)&(r<.55*g)&(r<.6*b)
    ys,xs=np.nonzero(mask)
    if len(xs)<12:return dict(valid=False,reason='insufficient_marker_pixels',pixels=int(len(xs)))
    uv=np.stack([xs+.5,ys+.5,np.ones(len(xs))],-1)
    rays=uv@np.linalg.inv(K).T@T[:3,:3].T
    scale=(plane_z_m-T[2,3])/rays[:,2]
    points=T[None,:3,3]+scale[:,None]*rays
    valid=np.isfinite(points).all(-1)&(scale>0)&(np.abs(rays[:,2])>1e-6)
    xy=points[valid,:2]
    if len(xy)<12:return dict(valid=False,reason='invalid_plane_intersection',pixels=int(len(xs)))
    if len(xy)>512:xy=xy[np.linspace(0,len(xy)-1,512).astype(int)]
    origin=np.median(xy,axis=0);p=(xy-origin)*1e6;half=span_m*5e5
    lo,hi=np.quantile(p,[.005,.995],axis=0)
    candidates=[[(lo[k]+hi[k])/2,lo[k]+half,hi[k]-half] for k in range(2)]
    def residual(c):return np.abs(p-c).max(-1)-half
    fits=[]
    for x in candidates[0]:
        for y in candidates[1]:
            result=least_squares(residual,[x,y],loss='soft_l1',f_scale=max(line_width_m*5e5,.5),max_nfev=80)
            error=np.sort(np.abs(residual(result.x)))
            score=float(np.mean(error[:max(8,int(.9*len(error))) ]**2))
            fits.append((score,result.x))
    fits.sort(key=lambda row:row[0]);score,centre=fits[0]
    ambiguous=any(np.linalg.norm(other-centre)>5 and other_score<=score*1.25+.1 for other_score,other in fits[1:])
    # Two independent edge directions are required; a single visible edge
    # cannot identify a two-dimensional centre.
    delta=p-centre;axis=np.abs(delta).argmax(-1)
    edge_ids=axis*2+(delta[np.arange(len(delta)),axis]>0)
    counts=np.bincount(edge_ids,minlength=4)
    enough_axes=bool((counts[:2].sum()>=8) and (counts[2:].sum()>=8))
    enough_edges=int((counts>=8).sum())>=3
    accepted=bool(not ambiguous and enough_axes and enough_edges and np.sqrt(score)<=1.5)
    return dict(valid=accepted,reason='shape_supported' if accepted else 'ambiguous_or_insufficient_square_edges',
        centre_xy_m=(origin+centre*1e-6).tolist(),rms_um=float(np.sqrt(score)),
        edge_counts=counts.tolist(),pixels=int(len(xs)),ambiguous=bool(ambiguous),
        source='current RGB marker pixels, calibrated plane and declared square shape only')


def reference(rgb,K,T,support_plane_z_m,span_m=66e-6,line_width_m=2e-6):
    # Marker cuboids are centred .15um above the support, with .15um thickness.
    top=support_plane_z_m+.225e-6
    views=[fit_view(rgb[v],K[v],T[v],top,span_m,line_width_m) for v in range(len(rgb))]
    good=[row for row in views if row['valid']]
    if not good:return np.zeros((len(rgb),2)),np.zeros(len(rgb),bool),dict(views=views,valid=False)
    centres=np.asarray([row['centre_xy_m'] for row in good])
    disagreement=float(np.linalg.norm(centres-centres.mean(0),axis=1).max())
    if disagreement>2e-6:
        return np.zeros((len(rgb),2)),np.zeros(len(rgb),bool),dict(views=views,valid=False,reason='cross_view_disagreement',disagreement_m=disagreement)
    xy=centres.mean(0);world=np.r_[xy,support_plane_z_m+.15e-6]
    pixels=[];available=[]
    for v,row in enumerate(views):
        camera=T[v,:3,:3].T@(world-T[v,:3,3]);projected=K[v]@camera
        uv=projected[:2]/projected[2]
        pixels.append(uv)
        available.append(bool(row['valid'] and camera[2]>0 and (uv>=8).all() and (uv<=504).all()))
    return np.asarray(pixels),np.asarray(available),dict(views=views,valid=True,
        cross_view_disagreement_m=disagreement,centre_xy_m=xy.tolist(),
        exact_goal_or_simulator_state_used=False)
