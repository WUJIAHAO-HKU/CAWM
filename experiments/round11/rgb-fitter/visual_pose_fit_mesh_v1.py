"""Conservative RGB silhouette weak labels for a known-size gold cube.

Inputs are two RGB images, their same-frame optical calibration, declared
cube size, and current public robot tip/hand telemetry for needle occlusion. No simulator object pose, contact diagnostic, depth or adhesion
parameter is accepted. Fit rejection produces all-false corner masks. A fit
is a geometric weak label, not independently measured pose ground truth and
never changes a model's orientation qualification flag.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

VIEW_ORDER = ('fixed_detail', 'wrist')
CORNERS = np.asarray(list(itertools.product((-1., 1.), repeat=3)))


@dataclass(frozen=True)
class PoseFitConfig:
    minimum_pixels: int = 64
    minimum_convexity: float = .88
    maximum_aspect: float = 2.8
    minimum_ray_angle_deg: float = 2.
    maximum_ray_condition: float = 1e5
    boundary_samples: int = 64
    starts: int = 16
    max_nfev: int = 100
    maximum_boundary_rms_px: float = 1.25
    maximum_boundary_p95_px: float = 2.25
    minimum_mask_iou: float = .86
    corner_support_px: float = 1.75
    minimum_visible_corners: int = 4
    equivalent_fit_slack_px: float = .12
    maximum_orientation_ambiguity_deg: float = 8.
    seed: int = 20261029
    minimum_crease_contrast_8bit: float = 3.
    minimum_crease_samples_per_view: int = 12
    minimum_crease_support_fraction: float = .5


def cube_symmetries():
    """The 24 proper signed permutation matrices of an unlabeled cube."""
    result = []
    for order in itertools.permutations(range(3)):
        for sign in itertools.product((-1., 1.), repeat=3):
            m = np.eye(3)[:, order] * np.asarray(sign)[None]
            if np.linalg.det(m) > .5:
                result.append(m)
    return np.stack(result)


SYMMETRIES = cube_symmetries()


def corner_symmetry_permutations():
    rotated = np.einsum('sij,kj->ski', SYMMETRIES, CORNERS)
    return ((rotated[:, :, None]-CORNERS[None, None])**2).sum(-1).argmin(-1)


def quotient_rotation_distance(a, b):
    relative = np.einsum('ij,sjk->sik', np.asarray(a).T @ np.asarray(b), SYMMETRIES)
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2, -1, 1)
    return float(np.arccos(cosine).min())


def canonical_rotation(rotation, previous=None):
    representatives = np.einsum('ij,sjk->sik', rotation, SYMMETRIES)
    reference = np.eye(3) if previous is None else np.asarray(previous)
    relative = np.einsum('ij,sjk->sik', reference.T, representatives)
    return representatives[np.argmax(np.trace(relative, axis1=-2, axis2=-1))]


def _sample_polygon(polygon, count):
    end = np.roll(polygon, -1, axis=0)
    lengths = np.linalg.norm(end-polygon, axis=-1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    target = np.arange(count)*cumulative[-1]/count
    index = np.searchsorted(cumulative[1:], target, side='right').clip(0, len(polygon)-1)
    alpha = (target-cumulative[index])/np.maximum(lengths[index], 1e-12)
    return polygon[index]+alpha[:, None]*(end[index]-polygon[index])


def _edge_distance(points, polygon):
    segment = np.roll(polygon, -1, axis=0)-polygon
    delta = points[:, None]-polygon[None]
    alpha = np.einsum('nki,ki->nk', delta, segment)/np.maximum((segment**2).sum(-1), 1e-12)[None]
    closest = polygon[None]+alpha.clip(0, 1)[..., None]*segment[None]
    return np.linalg.norm(points[:, None]-closest, axis=-1).min(-1)


def _polygon_inside(points, polygon):
    hull = ConvexHull(polygon)
    return (points @ hull.equations[:, :2].T+hull.equations[:, 2] <= 1e-8).all(-1)



@dataclass(frozen=True)
class NeedleOcclusionConfig:
    # Exact public CAD replaces approximate capsule dimensions.
    pixel_margin: float = 1.5
    boundary_guard_pixels: int = 2
    minimum_visible_predicted_samples: int = 32
    minimum_observed_boundary_points: int = 32


NEEDLE_CONFIG=NeedleOcclusionConfig()


def _occluded_at(points, unknown):
    index=np.floor(points).astype(int)
    inside=(index[:,0]>=0)&(index[:,0]<unknown.shape[1])&(index[:,1]>=0)&(index[:,1]<unknown.shape[0])
    result=np.zeros(len(points),bool)
    result[inside]=unknown[index[inside,1],index[inside,0]]
    return result


def _rasterize_triangles(shape, pixels, triangles):
    """Union of exact projected mesh triangles at pixel centres."""
    result=np.zeros(shape,bool)
    for tri in triangles:
        p=pixels[tri]
        lo=np.maximum(np.floor(p.min(0)).astype(int),0)
        hi=np.minimum(np.ceil(p.max(0)).astype(int),np.array(shape[::-1])-1)
        if (lo>hi).any():continue
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        xy=np.stack((xx+.5,yy+.5),-1)
        a=p[1]-p[0];b=p[2]-p[0]
        det=a[0]*b[1]-a[1]*b[0]
        if abs(det)<1e-12:continue
        d=xy-p[0]
        u=(d[...,0]*b[1]-d[...,1]*b[0])/det
        v=(a[0]*d[...,1]-a[1]*d[...,0])/det
        result[lo[1]:hi[1]+1,lo[0]:hi[0]+1]|=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
    return result


def needle_occlusion_masks(shape,intrinsic,transforms,finger_tip_m,
                           joint_position_rad,finger_joint_position_m,hand_yaw_rad,cad):
    from cad_frustum_clip import project_mesh_mask
    if cad is None:raise ValueError('frozen declared robot CAD required')
    meshes=cad.world_meshes(joint_position_rad,finger_joint_position_m,finger_tip_m,hand_yaw_rad)
    masks=[];details=[]
    for view in range(2):
        unknown=np.zeros(shape,bool);rows=[]
        for mesh in meshes:
            world=mesh['vertices_m']
            optical=(transforms[view,:3,:3].T@(world-transforms[view,:3,3]).T).T
            mask,clipping=project_mesh_mask(shape,optical,intrinsic[view],mesh['triangles'],_rasterize_triangles)
            unknown|=mask
            rows.append(dict(path=mesh['path'],finger_index=mesh['finger_index'],
                projected_bbox_px=clipping['projected_bbox_px'],projected_pixels=int(mask.sum()),clipping=clipping))
        if unknown.any():unknown=ndimage.distance_transform_edt(~unknown)<=NEEDLE_CONFIG.pixel_margin
        masks.append(unknown);details.append(dict(meshes=rows,unknown_pixels=int(unknown.sum())))
    return masks,dict(prior=asdict(NEEDLE_CONFIG),cad_sha256=cad.sha256,views=details,
        scope='Four declared robot meshes, positive-depth/viewport clipped from current public joints; union is unknown, never a cube/background label')


def _point_distance(points, observed):
    return np.linalg.norm(points[:,None]-observed[None],axis=-1).min(-1)


def _sample_visible_points(points,count):
    return points[np.linspace(0,len(points)-1,count).round().astype(int)]



def _segment_distance(points,segments):
    vector=segments[:,1]-segments[:,0]
    delta=points[:,None]-segments[None,:,0]
    alpha=np.clip((delta*vector[None]).sum(-1)/np.maximum((vector*vector).sum(-1),1e-12)[None],0,1)
    closest=segments[None,:,0]+alpha[...,None]*vector[None]
    return np.linalg.norm(points[:,None]-closest,axis=-1).min(-1)


def _visible_cell_edges(mask,unknown):
    # Pixel centres are (x+.5,y+.5); an observed foreground/background
    # transition is their shared cell edge, not the foreground centre.
    available=~mask&~unknown
    seed=np.zeros_like(mask);seed[0]=available[0];seed[-1]=available[-1]
    seed[:,0]=available[:,0];seed[:,-1]=available[:,-1]
    exterior=ndimage.binary_propagation(seed,mask=available)
    guard=ndimage.binary_dilation(unknown,iterations=NEEDLE_CONFIG.boundary_guard_pixels)
    ys,xs=np.nonzero(mask&~guard);centre=np.stack((xs+.5,ys+.5),-1)
    segments=[]
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        nx=xs+dx;ny=ys+dy
        inside=(nx>=0)&(nx<mask.shape[1])&(ny>=0)&(ny<mask.shape[0])
        keep=inside.copy();keep[inside]=exterior[ny[inside],nx[inside]]&~guard[ny[inside],nx[inside]]
        midpoint=centre[keep]+np.array([dx,dy])*.5
        tangent=np.array([-dy,dx])*.5
        segments.extend(np.stack((midpoint-tangent,midpoint+tangent),1))
    return np.asarray(segments,float).reshape(-1,2,2)

def _known_convexity(mask,unknown):
    ys,xs=np.nonzero(mask)
    if len(xs)<3:return 0.
    boundary=mask&~ndimage.binary_erosion(mask);by,bx=np.nonzero(boundary)
    if len(bx)<3:return 0.
    points=np.stack((bx+.5,by+.5),-1)
    try:polygon=points[ConvexHull(points).vertices]
    except QhullError:return 0.
    gx,gy=np.meshgrid(np.arange(xs.min(),xs.max()+1)+.5,np.arange(ys.min(),ys.max()+1)+.5)
    inside=_polygon_inside(np.stack((gx.ravel(),gy.ravel()),-1),polygon).reshape(gx.shape)
    known=~unknown[ys.min():ys.max()+1,xs.min():xs.max()+1]
    return min(1.,len(xs)/max(1,int((inside&known).sum())))


def _locally_occlusion_connected(a,b,unknown):
    union=a|b;ys,xs=np.nonzero(union)
    if not len(xs):return False
    crop=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
    # Only the common image bounding rectangle is considered: a remote robot
    # shaft cannot join unrelated fragments via a path outside this rectangle.
    labels,_=ndimage.label((union|unknown)[crop])
    left=np.unique(labels[a[crop]]);right=np.unique(labels[b[crop]])
    return bool(np.intersect1d(left[left>0],right[right>0]).size)


def _gold_component(image,cfg,unknown):
    image=np.asarray(image)
    if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:raise ValueError('RGB must be uint8 [H,W,3]')
    red,green,blue=image.astype(float).transpose(2,0,1)
    strong=(red>green*1.06)&(green>blue*1.15)&(red-blue>20)&(red>55)
    weak=(red>green*.98)&(green>blue*1.08)&(red-blue>6)&(red>15)
    labels,count=ndimage.label(weak&~unknown)
    pieces=sorted([(labels==i) for i in range(1,count+1)],key=lambda m:int(m.sum()),reverse=True)
    groups=[]
    while pieces:
        mask=pieces.pop(0);fragment_sizes=[int(mask.sum())];changed=True
        while changed:
            changed=False
            for i,other in enumerate(pieces):
                union=mask|other;ys,xs=np.nonzero(union)
                height,width=ys.max()-ys.min()+1,xs.max()-xs.min()+1
                if max(height/width,width/height)>cfg.maximum_aspect:continue
                if not _locally_occlusion_connected(mask,other,unknown):continue
                if _known_convexity(union,unknown)<cfg.minimum_convexity:continue
                # Unknown pixels remain unknown. Only actually observed gold
                # fragments are added; no inpainting or silhouette filling.
                mask=union;fragment_sizes.append(int(other.sum()));pieces.pop(i)
                changed=True;break
        groups.append((mask,fragment_sizes))
    candidates=[]
    for mask,fragment_sizes in groups:
        ys,xs=np.nonzero(mask)
        if len(xs)<cfg.minimum_pixels or (mask&strong).sum()<8:continue
        height,width=ys.max()-ys.min()+1,xs.max()-xs.min()+1
        if max(height/width,width/height)>cfg.maximum_aspect:continue
        if min(xs.min(),ys.min())<=1 or xs.max()>=image.shape[1]-2 or ys.max()>=image.shape[0]-2:continue
        segments=_visible_cell_edges(mask,unknown);points=segments.mean(1)
        if len(points)<NEEDLE_CONFIG.minimum_observed_boundary_points:continue
        all_boundary=mask&~ndimage.binary_erosion(mask);ay,ax=np.nonzero(all_boundary)
        all_points=np.stack((ax+.5,ay+.5),-1);polygon=all_points[ConvexHull(all_points).vertices]
        convexity=_known_convexity(mask,unknown)
        if convexity<cfg.minimum_convexity:continue
        candidates.append(dict(mask=mask,polygon=polygon,points=points,
            center=np.stack((xs+.5,ys+.5),-1).mean(0),pixels=len(xs),convexity=convexity,
            unknown=unknown,segments=segments,fragment_sizes=fragment_sizes))
    if not candidates:raise ValueError('gold body unresolved outside declared needle occlusion')
    candidates.sort(key=lambda row:row['pixels'],reverse=True)
    if len(candidates)>1 and candidates[1]['pixels']>.7*candidates[0]['pixels']:raise ValueError('ambiguous multiple cube-like gold components')
    return candidates[0]


def project_corners(position, rotation, intrinsic, camera_to_world, side_m):
    world = position[None]+(rotation @ (CORNERS*side_m/2).T).T
    optical = np.einsum('vji,vkj->vki', camera_to_world[:, :3, :3],
                         world[None]-camera_to_world[:, None, :3, 3])
    depth = optical[..., 2]
    homogeneous = np.einsum('vij,vkj->vki', intrinsic, optical)
    pixels = homogeneous[..., :2]/np.maximum(depth[..., None], 1e-12)
    return pixels, depth


def _triangulate_centers(components, intrinsic, transforms, cfg):
    centers = np.stack([row['center'] for row in components])
    rays = np.einsum('vij,vj->vi', np.linalg.inv(intrinsic), np.c_[centers, np.ones(2)])
    rays = np.einsum('vij,vj->vi', transforms[:, :3, :3], rays)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    angle = math.degrees(math.acos(np.clip(abs(rays[0]@rays[1]), 0, 1)))
    if angle<cfg.minimum_ray_angle_deg:
        raise ValueError('stereo rays near parallel')
    projectors = np.eye(3)[None]-rays[:, :, None]*rays[:, None, :]
    matrix = projectors.sum(0)
    condition = float(np.linalg.cond(matrix))
    if condition>cfg.maximum_ray_condition:
        raise ValueError('ill-conditioned stereo geometry')
    position = np.linalg.solve(matrix, np.einsum('vij,vj->i', projectors, transforms[:, :3, 3]))
    depths = np.einsum('vi,vi->v', position[None]-transforms[:, :3, 3], rays)
    if depths.min()<=0:
        raise ValueError('triangulated center behind camera')
    return position, dict(ray_angle_deg=angle, ray_condition=condition)


def _mask_iou(polygon, observed_mask, unknown):
    xmin, ymin = np.floor(polygon.min(0)-2).astype(int)
    xmax, ymax = np.ceil(polygon.max(0)+2).astype(int)
    ys, xs = np.nonzero(observed_mask)
    xmin, ymin = max(0, min(xmin, xs.min())), max(0, min(ymin, ys.min()))
    xmax = min(observed_mask.shape[1]-1, max(xmax, xs.max()))
    ymax = min(observed_mask.shape[0]-1, max(ymax, ys.max()))
    if xmax<=xmin or ymax<=ymin:
        return 0.
    gx, gy = np.meshgrid(np.arange(xmin, xmax+1)+.5, np.arange(ymin, ymax+1)+.5)
    inside = _polygon_inside(np.stack((gx.ravel(), gy.ravel()), -1), polygon).reshape(gx.shape)
    observed = observed_mask[ymin:ymax+1, xmin:xmax+1]
    known=~unknown[ymin:ymax+1,xmin:xmax+1]
    return float((inside&observed&known).sum()/max(1, ((inside|observed)&known).sum()))


def internal_crease_evidence(position, rotation, images, intrinsic, transforms, side_m, components, cfg):
    """Check visible face junctions against current RGB, without lighting/pose truth.

    A candidate needs nonoccluded, two-sided contrast at projected internal
    cube edges in both views. Flat or fully occluded views remain ambiguous.
    Pixel contrast is in declared uint8 units, not an orientation target.
    """
    pixels, _ = project_corners(position,rotation,intrinsic,transforms,side_m)
    eye = (transforms[:,:3,3]-position)@rotation
    pairs = [(i,j) for i in range(8) for j in range(i+1,8) if np.sum(CORNERS[i]!=CORNERS[j])==1]
    per_view = []
    for v in range(2):
        gray = np.asarray(images[v],float).mean(-1)
        known = ndimage.binary_erosion(components[v]['mask'],iterations=1)&~ndimage.binary_dilation(components[v]['unknown'],iterations=NEEDLE_CONFIG.boundary_guard_pixels)
        contrasts=[]
        for i,j in pairs:
            fixed=np.where(CORNERS[i]==CORNERS[j])[0]
            if not all(CORNERS[i,d]*eye[v,d]>side_m/2 for d in fixed):continue
            vector=pixels[v,j]-pixels[v,i];length=np.linalg.norm(vector)
            if length<6:continue
            normal=np.array([-vector[1],vector[0]])/length
            points=pixels[v,i]+np.linspace(.18,.82,17)[:,None]*vector
            left,right=points+1.5*normal,points-1.5*normal
            def sample(array,q,order):
                return ndimage.map_coordinates(array,(q[:,1]-.5,q[:,0]-.5),order=order,mode='constant')
            good=(sample(known.astype(float),points,0)>.5)&(sample(known.astype(float),left,0)>.5)&(sample(known.astype(float),right,0)>.5)
            contrast=np.abs(sample(gray,left,1)-sample(gray,right,1))
            contrasts.extend(contrast[good].tolist())
        a=np.asarray(contrasts)
        n=len(a);median=float(np.median(a)) if n else 0.
        fraction=float(np.mean(a>=cfg.minimum_crease_contrast_8bit)) if n else 0.
        per_view.append(dict(samples=n,median_contrast_8bit=median,support_fraction=fraction))
    accepted=all(v['samples']>=cfg.minimum_crease_samples_per_view and v['median_contrast_8bit']>=cfg.minimum_crease_contrast_8bit and v['support_fraction']>=cfg.minimum_crease_support_fraction for v in per_view)
    return dict(accepted=accepted,views=per_view)


def _rejected(reason, cfg, metrics=None):
    return dict(accepted=False, reason=str(reason), source='dual_rgb_robot_cad_grouped_silhouette_crease_known_cube_size',
                object_corners_px=np.zeros((2,8,2), np.float32),
                object_corners_visible=np.zeros((2,8), bool), metrics=metrics or {},
                thresholds=asdict(cfg), orientation_qualified=False)


def fit_cube_pose(images, intrinsic, camera_to_world, cube_side_m, *,
                  config=None, previous_rotation=None, finger_tip_m=None, joint_position_rad=None, finger_joint_position_m=None, hand_yaw_rad=None, cad=None, support_plane_z_m=None, support_center_xy_m=None, support_half_width_m=None):
    """Fit a symmetry-equivalent cube pose, or reject with all labels masked.

    Returned position/rotation are RGB-derived fit diagnostics, not allowed
    simulator-pose regression labels. Only the image-supported projected
    silhouette corners are exported as training labels.
    """
    cfg = config or PoseFitConfig()
    metrics = {}
    try:
        if not np.isfinite(cube_side_m) or cube_side_m<=0:
            raise ValueError('cube size must be a positive declared prior')
        k, transform = np.asarray(intrinsic, float), np.asarray(camera_to_world, float)
        if k.shape!=(2,3,3) or transform.shape!=(2,4,4):
            raise ValueError('expected exactly two same-frame camera calibrations')
        if not np.isfinite(k).all() or not np.isfinite(transform).all() or (k[:,(0,1),(0,1)]<=0).any():
            raise ValueError('invalid camera calibration')
        rotation = transform[:, :3, :3]
        if not np.allclose(rotation.transpose(0,2,1)@rotation, np.eye(3), atol=1e-5) or not np.allclose(np.linalg.det(rotation),1,atol=1e-5):
            raise ValueError('camera-to-world optical rotations must be proper orthonormal')
        arrays = [np.asarray(images[name]) for name in VIEW_ORDER]
        unknown,occlusion=needle_occlusion_masks(arrays[0].shape[:2],k,transform,finger_tip_m,joint_position_rad,finger_joint_position_m,hand_yaw_rad,cad)
        metrics['needle_occlusion']=occlusion
        components = [_gold_component(image,cfg,mask) for image,mask in zip(arrays,unknown)]
        metrics['component_pixels'] = [row['pixels'] for row in components]
        metrics['component_fragment_pixels'] = [row['fragment_sizes'] for row in components]
        metrics['component_convexity'] = [row['convexity'] for row in components]
        initial, triangulation = _triangulate_centers(components,k,transform,cfg)
        metrics.update(triangulation)
        observed = [_sample_visible_points(row['points'],cfg.boundary_samples) for row in components]
        constrained=support_plane_z_m is not None
        if constrained:
            plane=float(np.asarray(support_plane_z_m).reshape(-1)[0])
            center=np.asarray(support_center_xy_m,float).reshape(2)
            width=float(np.asarray(support_half_width_m).reshape(-1)[0])
            if not np.isfinite([plane,width,*center]).all() or width<=math.sqrt(3)*cube_side_m/2:
                raise ValueError('invalid declared support domain')
            radius=math.sqrt(3)*cube_side_m/2
            lower_xy=np.maximum(-3.,(center-width+radius-initial[:2])/cube_side_m)
            upper_xy=np.minimum(3.,(center+width-radius-initial[:2])/cube_side_m)
            if (lower_xy>=upper_xy).any():raise ValueError('empty fully-supported visual fitting domain')
        def decode(parameters):
            r=Rotation.from_rotvec(parameters[3:]).as_matrix()
            position=initial+parameters[:3]*cube_side_m
            if constrained:
                position[2]=plane+cube_side_m*.5*np.abs(r[2]).sum()+parameters[2]*cube_side_m
            return position,r
        def evaluate_parameters(parameters):
            position,r=decode(parameters)
            corners, depth = project_corners(position,r,k,transform,cube_side_m)
            if depth.min()<=cube_side_m*.1 or not np.isfinite(corners).all():
                return np.full(4*cfg.boundary_samples,1e4),np.ones(4*cfg.boundary_samples,bool),[0,0]
            distances = [];valid=[];predicted_counts=[]
            for view in range(2):
                hull = corners[view,ConvexHull(corners[view]).vertices]
                samples = _sample_polygon(hull,cfg.boundary_samples)
                keep=~_occluded_at(samples,unknown[view])
                distances.extend((_segment_distance(samples,components[view]['segments']),_edge_distance(observed[view],hull)))
                valid.extend((keep,np.ones(cfg.boundary_samples,bool)))
                predicted_counts.append(int(keep.sum()))
            return np.concatenate(distances),np.concatenate(valid),predicted_counts
        def residual(parameters):
            distances,valid,_=evaluate_parameters(parameters)
            return np.where(valid,distances,0.)
        rng = np.random.default_rng(cfg.seed)
        starts = [np.eye(3)]
        if previous_rotation is not None:
            starts.insert(0,np.asarray(previous_rotation))
        starts.extend(Rotation.random(max(0,cfg.starts-len(starts)),random_state=rng).as_matrix())
        fits = []
        for seed in starts:
            x = np.r_[np.zeros(3),Rotation.from_matrix(seed).as_rotvec()]
            if constrained:
                x[:2]=np.clip(x[:2],lower_xy+1e-9,upper_xy-1e-9)
                x[2]=np.clip((initial[2]-plane-cube_side_m*.5*np.abs(seed[2]).sum())/cube_side_m,1e-9,3.-1e-9)
                bounds=(np.r_[lower_xy,0.,[-2*math.pi]*3],np.r_[upper_xy,3.,[2*math.pi]*3])
            else:bounds=(np.r_[[-3.]*3,[-2*math.pi]*3],np.r_[[3.]*3,[2*math.pi]*3])
            result = least_squares(residual,x,bounds=bounds,
                                   loss='soft_l1',f_scale=.75,max_nfev=cfg.max_nfev,
                                   ftol=1e-7,xtol=1e-7,gtol=1e-6)
            error,visible_error,predicted_counts = evaluate_parameters(result.x)
            error=error[visible_error]
            decoded_position,decoded_rotation=decode(result.x)
            fits.append(dict(position=decoded_position,
                             rotation=decoded_rotation,
                             rms=float(np.sqrt(np.mean(error**2))),p95=float(np.quantile(error,.95)),predicted_visible_samples=predicted_counts))
        fits.sort(key=lambda row:row['rms'])
        silhouette_best=fits[0]['rms']
        near=[row for row in fits if row['rms']<=silhouette_best+cfg.equivalent_fit_slack_px]
        for row in near:
            row['crease']=internal_crease_evidence(row['position'],row['rotation'],arrays,k,transform,cube_side_m,components,cfg)
        qualified=[row for row in near if row['crease']['accepted']]
        metrics['rgb_candidate_counts']=dict(all=len(fits),silhouette_equivalent=len(near),crease_qualified=len(qualified))
        metrics['rgb_candidate_evidence']=[dict(rms=row['rms'],p95=row['p95'],crease=row['crease']) for row in near]
        if not qualified:raise ValueError('internal RGB crease evidence insufficient to disambiguate rotation')
        best = qualified[0]
        metrics['internal_crease']=best['crease']
        metrics['declared_support_constraint']=dict(enabled=constrained,
            scope='Fully-supported domain, all rotations fit a declared bounding sphere inside the calibrated platform; height gap free in[0,3*edge]. No contact state or fixed height forced',
            minimum_corner_height_m=None if not constrained else float(best['position'][2]-cube_side_m*.5*np.abs(best['rotation'][2]).sum()-plane))
        metrics.update(boundary_rms_px=best['rms'],boundary_p95_px=best['p95'],starts=len(fits),
                       predicted_visible_samples=best['predicted_visible_samples'],
                       observed_boundary_points=[len(row['points']) for row in components])
        if min(best['predicted_visible_samples'])<NEEDLE_CONFIG.minimum_visible_predicted_samples:
            raise ValueError('too little nonoccluded predicted silhouette support')
        ambiguity = max([quotient_rotation_distance(best['rotation'],row['rotation'])
                         for row in qualified if row['rms']<=best['rms']+cfg.equivalent_fit_slack_px],default=0.)
        metrics['orientation_ambiguity_deg'] = math.degrees(ambiguity)
        if best['rms']>cfg.maximum_boundary_rms_px or best['p95']>cfg.maximum_boundary_p95_px:
            raise ValueError('dual-view silhouette reprojection mismatch or occlusion')
        if math.degrees(ambiguity)>cfg.maximum_orientation_ambiguity_deg:
            raise ValueError('orientation ambiguous beyond the 24 cube symmetries')
        fitted_rotation = canonical_rotation(best['rotation'],previous_rotation)
        pixels, depth = project_corners(best['position'],fitted_rotation,k,transform,cube_side_m)
        if depth.min()<=cube_side_m*.1:
            raise ValueError('fitted corner behind camera')
        visible = np.zeros((2,8),bool)
        ious = []
        for view in range(2):
            hull = ConvexHull(pixels[view])
            polygon = pixels[view,hull.vertices]
            ious.append(_mask_iou(polygon,components[view]['mask'],unknown[view]))
            supported = (_segment_distance(pixels[view],components[view]['segments'])<=cfg.corner_support_px)&~_occluded_at(pixels[view],ndimage.binary_dilation(unknown[view],iterations=NEEDLE_CONFIG.boundary_guard_pixels))
            visible[view,hull.vertices] = supported[hull.vertices]
        metrics.update(mask_iou=ious,visible_corners=visible.sum(-1).tolist(),
                       minimum_corner_depth_m=float(depth.min()))
        if min(ious)<cfg.minimum_mask_iou:
            raise ValueError('fitted mask IoU too low')
        if (visible.sum(-1)<cfg.minimum_visible_corners).any():
            raise ValueError('too few directly supported silhouette corners')
        xyzw = Rotation.from_matrix(fitted_rotation).as_quat()
        q = np.r_[xyzw[3],xyzw[:3]]
        if q[0]<0:q=-q
        return dict(accepted=True,reason='accepted RGB silhouette weak fit',
                    source='dual_rgb_robot_cad_grouped_silhouette_crease_known_cube_size',position_m=best['position'],
                    rotation_matrix=fitted_rotation,quaternion_wxyz=q,
                    object_corners_px=pixels.astype(np.float32),object_corners_visible=visible,
                    metrics=metrics,thresholds=asdict(cfg),orientation_qualified=False)
    except (ValueError,QhullError,np.linalg.LinAlgError) as error:
        return _rejected(error,cfg,metrics)


def _json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

