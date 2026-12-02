"""Image-derived annotations for the declared gold cube and cyan goal marker.

These are visible RGB measurements, not simulator-pose labels. Occluded or
unresolved entities are masked. They are a first appearance-specific annotation
tool, not evidence of general visual localization or contact observability.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull,QhullError

VIEW_ORDER=('fixed_detail','wrist')


def _component(mask,minimum_pixels=8):
    labels,count=ndimage.label(mask)
    if not count:return None
    counts=np.bincount(labels.ravel());counts[0]=0
    selected=counts.argmax()
    if counts[selected]<minimum_pixels:return None
    ys,xs=np.nonzero(labels==selected)
    if xs.min()<=1 or ys.min()<=1 or xs.max()>=mask.shape[1]-2 or ys.max()>=mask.shape[0]-2:
        return None
    return dict(center=np.array([xs.mean()+.5,ys.mean()+.5],dtype=np.float32),
        pixels=int(len(xs)),bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())])


def _object_component(red,green,blue):
    """Separate a compact gold region from thin similarly colored needle tips.

    This is an appearance-specific weak annotation, not an exact cube-center
    measurement. A compactness failure is masked, never replaced with a pose.
    """
    strong=(red>green*1.06)&(green>blue*1.15)&(red-blue>20)&(red>55)
    weak=(red>green*.98)&(green>blue*1.08)&(red-blue>6)&(red>15)
    yy,xx=np.mgrid[-6:7,-6:7]
    opened=ndimage.binary_opening(weak,structure=xx*xx+yy*yy<=36)
    components,count=ndimage.label(opened)
    candidates=[]
    for index in range(1,count+1):
        ys,xs=np.nonzero(components==index)
        if len(xs)<64:continue
        x0=max(0,int(xs.min())-2);x1=min(weak.shape[1],int(xs.max())+3)
        y0=max(0,int(ys.min())-2);y1=min(weak.shape[0],int(ys.max())+3)
        region=np.zeros_like(weak);region[y0:y1,x0:x1]=weak[y0:y1,x0:x1]
        labels,n=ndimage.label(region)
        seed_labels=labels[components==index]
        votes=np.bincount(seed_labels);votes[0]=0
        if not votes.max():continue
        selected=labels==votes.argmax()
        y,x=np.nonzero(selected)
        width=x.max()-x.min()+1;height=y.max()-y.min()+1
        if len(x)<64 or (selected&strong).sum()<32 or max(width/height,height/width)>2.5:
            continue
        try:
            hull=ConvexHull(np.stack((x,y),-1))
            convexity=min(1.,len(x)/(hull.volume+.5*hull.area+1))
        except QhullError:continue
        if convexity<.88:continue
        value=_component(selected,minimum_pixels=64)
        if value is not None:
            value.update(convexity=float(convexity),method='compact_gold_region_after_thin_branch_rejection',
                semantics='visible region centroid; not exact physical center')
            candidates.append(value)
    return max(candidates,key=lambda c:c['pixels']) if candidates else None


def rgb_measurements(images):
    pixels=np.zeros((2,2,2),dtype=np.float32)
    visible=np.zeros((2,2),dtype=bool)
    details=[]
    for v,name in enumerate(VIEW_ORDER):
        im=np.asarray(images[name],dtype=np.float32)
        red,green,blue=im[...,0],im[...,1],im[...,2]
        masks=[(red>green*1.06)&(green>blue*1.15)&(red-blue>20)&(red>55),
            (green>red*1.25)&(blue>red*1.20)&(green+blue-2*red>60)&(green>50)]
        view={}
        for k,mask in enumerate(masks):
            # Join antialiased sides of the marker, never invent missing RGB.
            if k==1:mask=ndimage.binary_closing(mask,iterations=1)
            component=_object_component(red,green,blue) if k==0 else _component(mask)
            if component is not None:
                pixels[v,k]=component['center'];visible[v,k]=True
                view['object' if k==0 else 'target']={key:(value.tolist() if isinstance(value,np.ndarray) else value)
                    for key,value in component.items()}
        details.append(view)
    return pixels,visible,details


def project_point(point_m,intrinsic,camera_to_world):
    point=np.asarray(point_m,dtype=float)
    transform=np.asarray(camera_to_world,dtype=float)
    camera=transform[:3,:3].T@(point-transform[:3,3])
    if camera[2]<=0:return None
    pixel=np.asarray(intrinsic,dtype=float)@camera
    return pixel[:2]/pixel[2]


def camera_marker_audit(env,observation,images):
    """Independent static-marker calibration diagnostic, never policy input."""
    _,visible,details=rgb_measurements(images)
    point=env.target_marker_manifest['center_surface_m']
    rows=[]
    for v,name in enumerate(VIEW_ORDER):
        pixel=project_point(point,observation.intrinsic[0,v].cpu().numpy(),
            observation.camera_to_world[0,v].cpu().numpy())
        detected=details[v].get('target')
        error=(float(np.linalg.norm(pixel-np.asarray(detected['center'])))
            if pixel is not None and detected is not None else None)
        rows.append(dict(view=name,projected_pixel=None if pixel is None else pixel.tolist(),
            detected_target=detected,reprojection_error_px=error,
            visible=bool(visible[v,1]),rotation_determinant=float(np.linalg.det(
                observation.camera_to_world[0,v,:3,:3].cpu().numpy()))))
    return dict(schema='native-camera-marker-audit-v1',views=rows,
        source='Actual rendered camera intrinsics/optical poses and independent RGB threshold annotation',
        passed=all(row['reprojection_error_px'] is not None and row['reprojection_error_px']<3
            and abs(row['rotation_determinant']-1)<1e-4 for row in rows),
        threshold_px=3.,scope='Static target calibration only; does not qualify learned geometry/orientation')
