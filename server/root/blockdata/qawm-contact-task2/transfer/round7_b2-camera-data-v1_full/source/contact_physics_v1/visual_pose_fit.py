"""Conservative RGB silhouette weak labels for a known-size gold cube.

Inputs are two RGB images, their same-frame optical calibration and declared
cube size. No simulator object pose, contact diagnostic, depth or adhesion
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


def _gold_component(image, cfg):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError('RGB must be uint8 [H,W,3]')
    red, green, blue = image.astype(float).transpose(2, 0, 1)
    seed = (red>green*1.06)&(green>blue*1.15)&(red-blue>20)&(red>55)
    # Grow only image-supported chromatic shadows, not a filled cube template.
    weak = (red>green*.98)&(green>blue*1.08)&(red-blue>6)&(red>15)
    labels, count = ndimage.label(weak)
    candidates = []
    for index in range(1, count+1):
        mask = labels == index
        ys, xs = np.nonzero(mask)
        if len(xs)<cfg.minimum_pixels or (mask&seed).sum()<8:
            continue
        height, width = ys.max()-ys.min()+1, xs.max()-xs.min()+1
        if max(height/width, width/height)>cfg.maximum_aspect:
            continue
        if min(xs.min(), ys.min())<=1 or xs.max()>=image.shape[1]-2 or ys.max()>=image.shape[0]-2:
            continue
        boundary = mask & ~ndimage.binary_erosion(mask)
        by, bx = np.nonzero(boundary)
        points = np.stack((bx+.5, by+.5), -1)
        hull = ConvexHull(points)
        polygon = points[hull.vertices]
        # Pixel-center hull excludes the half-pixel border. Rasterize its
        # inside to test concavity without systematically penalizing tiny cubes.
        full_points = np.stack((xs+.5, ys+.5), -1)
        raster_area = max(float(hull.volume), 1.)
        convexity = min(1., len(xs)/(raster_area+.5*hull.area+1))
        if convexity<cfg.minimum_convexity:
            continue
        candidates.append(dict(mask=mask, polygon=polygon, points=points,
                               center=full_points.mean(0), pixels=len(xs), convexity=convexity))
    if not candidates:
        raise ValueError('gold cube unresolved, cropped, nonconvex or occluded')
    candidates.sort(key=lambda row:row['pixels'], reverse=True)
    if len(candidates)>1 and candidates[1]['pixels']>.7*candidates[0]['pixels']:
        raise ValueError('ambiguous multiple cube-like gold components')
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


def _mask_iou(polygon, observed_mask):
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
    return float((inside&observed).sum()/max(1, (inside|observed).sum()))


def _rejected(reason, cfg, metrics=None):
    return dict(accepted=False, reason=str(reason), source='dual_rgb_silhouette_known_cube_size',
                object_corners_px=np.zeros((2,8,2), np.float32),
                object_corners_visible=np.zeros((2,8), bool), metrics=metrics or {},
                thresholds=asdict(cfg), orientation_qualified=False)


def fit_cube_pose(images, intrinsic, camera_to_world, cube_side_m, *,
                  config=None, previous_rotation=None):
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
        components = [_gold_component(image,cfg) for image in arrays]
        metrics['component_pixels'] = [row['pixels'] for row in components]
        metrics['component_convexity'] = [row['convexity'] for row in components]
        initial, triangulation = _triangulate_centers(components,k,transform,cfg)
        metrics.update(triangulation)
        observed = [_sample_polygon(row['polygon'],cfg.boundary_samples) for row in components]
        def residual(parameters):
            r = Rotation.from_rotvec(parameters[3:]).as_matrix()
            position = initial+parameters[:3]*cube_side_m
            corners, depth = project_corners(position,r,k,transform,cube_side_m)
            if depth.min()<=cube_side_m*.1 or not np.isfinite(corners).all():
                return np.full(4*cfg.boundary_samples,1e4)
            distances = []
            for view in range(2):
                hull = corners[view,ConvexHull(corners[view]).vertices]
                samples = _sample_polygon(hull,cfg.boundary_samples)
                distances.extend((_edge_distance(samples,components[view]['polygon']),
                                  _edge_distance(observed[view],hull)))
            return np.concatenate(distances)
        rng = np.random.default_rng(cfg.seed)
        starts = [np.eye(3)]
        if previous_rotation is not None:
            starts.insert(0,np.asarray(previous_rotation))
        starts.extend(Rotation.random(max(0,cfg.starts-len(starts)),random_state=rng).as_matrix())
        fits = []
        for seed in starts:
            x = np.r_[np.zeros(3),Rotation.from_matrix(seed).as_rotvec()]
            result = least_squares(residual,x,bounds=(np.r_[[-3.]*3,[-2*math.pi]*3],
                                                     np.r_[[3.]*3,[2*math.pi]*3]),
                                   loss='soft_l1',f_scale=.75,max_nfev=cfg.max_nfev,
                                   ftol=1e-7,xtol=1e-7,gtol=1e-6)
            error = residual(result.x)
            fits.append(dict(position=initial+result.x[:3]*cube_side_m,
                             rotation=Rotation.from_rotvec(result.x[3:]).as_matrix(),
                             rms=float(np.sqrt(np.mean(error**2))),p95=float(np.quantile(error,.95))))
        fits.sort(key=lambda row:row['rms'])
        best = fits[0]
        metrics.update(boundary_rms_px=best['rms'],boundary_p95_px=best['p95'],starts=len(fits))
        ambiguity = max([quotient_rotation_distance(best['rotation'],row['rotation'])
                         for row in fits if row['rms']<=best['rms']+cfg.equivalent_fit_slack_px],default=0.)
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
            ious.append(_mask_iou(polygon,components[view]['mask']))
            supported = _edge_distance(pixels[view],components[view]['polygon'])<=cfg.corner_support_px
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
                    source='dual_rgb_silhouette_known_cube_size',position_m=best['position'],
                    rotation_matrix=fitted_rotation,quaternion_wxyz=q,
                    object_corners_px=pixels.astype(np.float32),object_corners_visible=visible,
                    metrics=metrics,thresholds=asdict(cfg),orientation_qualified=False)
    except (ValueError,QhullError,np.linalg.LinAlgError) as error:
        return _rejected(error,cfg,metrics)


def _json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def fit_public_sequence(rgb, intrinsic, camera_to_world, cube_side_m, *, config=None):
    """Return only corner/mask arrays as training labels plus fit QA reports.

    Arrays must come from synchronized public observations. This function does
    not accept a scene or simulator object and cannot inspect diagnostics. It
    does not rewrite a dataset, its split/checksum, or qualification metadata.
    """
    rgb=np.asarray(rgb);intrinsic=np.asarray(intrinsic);camera_to_world=np.asarray(camera_to_world)
    if rgb.ndim!=5 or rgb.shape[1:3]!=(2,3) or rgb.dtype!=np.uint8:
        raise ValueError('expected public RGB uint8 [T,2,3,H,W]')
    length=len(rgb)
    if intrinsic.shape!=(length,2,3,3) or camera_to_world.shape!=(length,2,4,4):
        raise ValueError('calibration must be synchronized to every RGB frame')
    corners=np.zeros((length,2,8,2),np.float32)
    visible=np.zeros((length,2,8),bool)
    reports=[];previous=None
    for frame in range(length):
        images=dict(zip(VIEW_ORDER,rgb[frame].transpose(0,2,3,1)))
        result=fit_cube_pose(images,intrinsic[frame],camera_to_world[frame],cube_side_m,
                             config=config,previous_rotation=previous)
        corners[frame]=result['object_corners_px'];visible[frame]=result['object_corners_visible']
        reports.append(dict(frame=frame,accepted=result['accepted'],reason=result['reason'],metrics=result['metrics']))
        if result['accepted']:previous=result['rotation_matrix']
    return dict(labels=dict(object_corners_px=corners,object_corners_visible=visible),
                reports=reports,source='rgb_visible_annotation',
                method='dual-view silhouette fitting with declared cube size and 24 rotation symmetries',
                orientation_qualified=False)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-shard',type=Path,required=True)
    parser.add_argument('--frame',type=int,default=0)
    parser.add_argument('--cube-side-um',type=float,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--starts',type=int,default=16)
    args=parser.parse_args()
    import torch
    raw=torch.load(args.public_shard,map_location='cpu',weights_only=True)
    if set(raw)-{'observations','actions','rewards','labels'}:
        raise ValueError('Only a public training shard is accepted; diagnostics are forbidden')
    obs=raw['observations'];i=args.frame
    if i<0 or i>=len(obs['rgb']):raise ValueError('frame outside public shard')
    rgb=obs['rgb'][i].numpy().transpose(0,2,3,1)
    images=dict(zip(VIEW_ORDER,rgb))
    result=fit_cube_pose(images,obs['intrinsic'][i].numpy(),obs['camera_to_world'][i].numpy(),
                         args.cube_side_um*1e-6,config=PoseFitConfig(starts=args.starts))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,default=_json_value,indent=2),encoding='utf-8')
    print(json.dumps({'accepted':result['accepted'],'reason':result['reason'],'metrics':result['metrics']}))


if __name__=='__main__':main()
