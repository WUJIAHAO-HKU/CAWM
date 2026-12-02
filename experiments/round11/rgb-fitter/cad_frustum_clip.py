"""Positive-depth/frustum clipping for declared CAD occlusion masks only.

The 1pm positive camera-plane epsilon is a division safeguard. No visual-pose
acceptance threshold, unknown-pixel guard or physical geometry is changed.
"""
import numpy as np
NEAR_NUMERICAL_M=1e-12

def _clip_polygon(polygon,normal,offset=0.):
    if len(polygon)==0:return polygon
    output=[];previous=polygon[-1];previous_value=float(previous@normal-offset)
    for point in polygon:
        value=float(point@normal-offset);inside=value>=0;prior_inside=previous_value>=0
        if inside!=prior_inside:
            alpha=previous_value/(previous_value-value)
            output.append(previous+alpha*(point-previous))
        if inside:output.append(point)
        previous=point;previous_value=value
    return np.asarray(output,dtype=float).reshape(-1,3)

def project_mesh_mask(shape,optical,intrinsic,triangles,rasterize):
    optical=np.asarray(optical,float);K=np.asarray(intrinsic,float);triangles=np.asarray(triangles,int)
    if not np.isfinite(optical).all() or not np.isfinite(K).all():raise ValueError('Nonfinite declared CAD/camera')
    if not np.allclose(K[2],[0.,0.,1.],atol=1e-12,rtol=0):raise ValueError('Canonical optical pinhole K required for CAD clipping')
    depths=optical[:,2];front=(depths[triangles]>NEAR_NUMERICAL_M).all(-1)
    back=(depths[triangles]<NEAR_NUMERICAL_M).all(-1)
    # Preserve old all-positive-depth raster arithmetic exactly.
    homogeneous=(K@optical.T).T;pixels=np.zeros((len(optical),2))
    positive=depths>NEAR_NUMERICAL_M;pixels[positive]=homogeneous[positive,:2]/homogeneous[positive,2:]
    result=rasterize(shape,pixels,triangles[front]);vertices=[];fan=[]
    height,width=shape
    planes=[(np.array([0.,0.,1.]),NEAR_NUMERICAL_M),(K[0],0.),(width*K[2]-K[0],0.),
            (K[1],0.),(height*K[2]-K[1],0.)]
    for triangle in triangles[~front&~back]:
        polygon=optical[triangle]
        for normal,offset in planes:
            polygon=_clip_polygon(polygon,normal,offset)
            if len(polygon)<3:break
        if len(polygon)<3:continue
        h=(K@polygon.T).T
        if (h[:,2]<=0).any():raise ValueError('CAD clipping produced nonpositive depth')
        projected=h[:,:2]/h[:,2:];start=len(vertices);vertices.extend(projected)
        fan.extend((start,start+i,start+i+1) for i in range(1,len(projected)-1))
    if fan:result|=rasterize(shape,np.asarray(vertices),np.asarray(fan,int))
    bounds=None
    if result.any():
        yy,xx=np.where(result);bounds=[[int(xx.min()),int(yy.min())],[int(xx.max()+1),int(yy.max()+1)]]
    return result,dict(front_triangles=int(front.sum()),fully_behind_triangles=int(back.sum()),
        plane_crossing_triangles=int((~front&~back).sum()),clipped_triangles=int(len(fan)),
        projected_bbox_px=bounds,near_numerical_m=NEAR_NUMERICAL_M)
