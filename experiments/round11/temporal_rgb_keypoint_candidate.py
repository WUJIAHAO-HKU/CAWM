"""Measured two-view RGB tracking for the observation geometry branch.

The neural encoder, visibility, recurrent state, graph, physics and planner are
unchanged. An accepted image track supplies a current measured 2-D coordinate;
it does not propagate a physical pose or set any geometry/confidence flag.
All original stereo checks run on these measured coordinates afterwards.
This candidate is for development qualification, not a formal-model admission.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TrackingSettings:
    minimum_features: int = 4
    maximum_features: int = 60
    maximum_forward_backward_px: float = .75
    maximum_affine_residual_px: float = 1.
    minimum_inlier_fraction: float = .75
    minimum_patch_correlation: float = .85
    maximum_neural_difference_px: float = 8.
    minimum_scale: float = .8
    maximum_scale: float = 1.25


class DualRGBTracking:
    def __init__(self, cube_edge_m, settings=TrackingSettings()):
        self.cube_edge_m=float(cube_edge_m)
        self.settings=settings
        self.anchor=None
        self.records=[]

    @staticmethod
    def gray(rgb):
        import cv2
        rgb=rgb.detach().cpu().numpy()
        assert rgb.dtype==np.uint8 and rgb.shape==(1,2,3,512,512)
        return [cv2.cvtColor(np.ascontiguousarray(rgb[0,v].transpose(1,2,0)),cv2.COLOR_RGB2GRAY) for v in range(2)]

    def reset(self):
        self.anchor=None
        self.records=[]

    def refine(self,rgb,pixel,intrinsic,camera_to_world,visibility_gate_passed=True):
        import cv2
        import torch
        from pixel_geometry import triangulate_pixels
        settings=self.settings
        images=self.gray(rgb)
        measured=pixel.detach().cpu().numpy()[0,:,0].copy()
        raw_point,_,raw_diag=triangulate_pixels(pixel,intrinsic,camera_to_world,return_diagnostics=True)
        raw_valid=bool(raw_diag['valid'][0,0])
        audit=dict(raw_stereo_valid=raw_valid,views=[],both_current_RGB_tracks_accepted=False,
                   confidence_or_geometry_flags_overridden=False)
        tracked=[]
        if self.anchor is not None and visibility_gate_passed:
            for v,anchor in enumerate(self.anchor):
                row=dict(view=v,accepted=False)
                audit['views'].append(row)
                old=anchor['features']
                if old is None or len(old)<settings.minimum_features:
                    row['reason']='insufficient_template_features';continue
                new,status,_=cv2.calcOpticalFlowPyrLK(anchor['image'],images[v],old,None,
                    winSize=(21,21),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.005))
                if new is None:row['reason']='forward_flow_missing';continue
                back,back_status,_=cv2.calcOpticalFlowPyrLK(images[v],anchor['image'],new,None,
                    winSize=(21,21),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.005))
                if back is None:row['reason']='backward_flow_missing';continue
                fb=np.linalg.norm(back[:,0]-old[:,0],axis=1)
                good=(status[:,0]>0)&(back_status[:,0]>0)&np.isfinite(new[:,0]).all(1)&(fb<=settings.maximum_forward_backward_px)
                row.update(features=len(old),bidirectional_features=int(good.sum()))
                if good.sum()<settings.minimum_features:row['reason']='insufficient_bidirectional_features';continue
                transform,inliers=cv2.estimateAffinePartial2D(old[good,0],new[good,0],method=cv2.RANSAC,
                    ransacReprojThreshold=settings.maximum_affine_residual_px,maxIters=2000,confidence=.99,refineIters=10)
                if transform is None:row['reason']='affine_fit_missing';continue
                inlier=inliers[:,0]>0
                scale=float(np.linalg.norm(transform[0,:2]))
                inlier_fraction=float(inlier.mean())
                point=transform[:,:2]@anchor['center']+transform[:,2]
                difference=float(np.linalg.norm(point-measured[v]))
                row.update(inliers=int(inlier.sum()),inlier_fraction=inlier_fraction,
                           affine_scale=scale,neural_difference_px=difference)
                if (inlier.sum()<settings.minimum_features or inlier_fraction<settings.minimum_inlier_fraction
                    or not settings.minimum_scale<=scale<=settings.maximum_scale
                    or difference>settings.maximum_neural_difference_px
                    or not np.isfinite(point).all() or (point<0).any() or (point>=512).any()):
                    row['reason']='motion_or_neural_ROI_check_failed';continue
                # Compare the central object patch with the current image at
                # locations predicted by the measured 2-D affine transform.
                radius=max(3,min(24,int(anchor['radius']*.45)))
                yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1].astype(np.float32)
                gx=xx+float(anchor['center'][0]);gy=yy+float(anchor['center'][1])
                tx=(transform[0,0]*gx+transform[0,1]*gy+transform[0,2]).astype(np.float32)
                ty=(transform[1,0]*gx+transform[1,1]*gy+transform[1,2]).astype(np.float32)
                first=cv2.remap(anchor['image'],gx,gy,cv2.INTER_LINEAR).astype(np.float64)
                second=cv2.remap(images[v],tx,ty,cv2.INTER_LINEAR).astype(np.float64)
                first-=first.mean();second-=second.mean()
                denominator=float(np.linalg.norm(first)*np.linalg.norm(second))
                correlation=float((first*second).sum()/denominator) if denominator>1e-8 else -1.
                row['patch_correlation']=correlation
                if correlation<settings.minimum_patch_correlation:
                    row['reason']='current_RGB_appearance_check_failed';continue
                row.update(accepted=True,reason='current_bidirectional_RGB_measurement',pixel=point.tolist())
                tracked.append((v,point))
        result=pixel.clone()
        # Each camera supplies its own measured coordinate. A rejected wrist
        # image track does not discard a valid global image track; it uses the
        # current wrist neural measurement instead. Both cameras still enter
        # the original stereo solver and its unchanged geometric gates.
        for v,point in tracked:result[0,v,0]=torch.as_tensor(point,device=pixel.device,dtype=pixel.dtype)
        audit['both_current_RGB_tracks_accepted']=len(tracked)==2
        audit['current_RGB_tracks_accepted']=len(tracked)
        # Reacquisition requires the unchanged actual neural stereo geometry.
        # A failed/invisible view cannot create a new 3-D tracking anchor.
        if (self.anchor is None or len(tracked)!=2) and raw_valid and visibility_gate_passed:
            point=raw_point[0,0].detach().cpu().double().numpy()
            K=intrinsic[0].detach().cpu().double().numpy()
            c2w=camera_to_world[0].detach().cpu().double().numpy()
            if self.anchor is None:self.anchor=[None,None]
            for v in range(2):
                if any(view==v for view,_ in tracked):continue
                depth=float((c2w[v,:3,:3].T@(point-c2w[v,:3,3]))[2])
                radius=max(8.,min(100.,.8*float(K[v,0,0])*self.cube_edge_m/max(depth,1e-9)))
                center=measured[v]
                mask=np.zeros_like(images[v]);cx,cy=center
                x0=max(0,int(cx-radius));x1=min(512,int(cx+radius+1))
                y0=max(0,int(cy-radius));y1=min(512,int(cy+radius+1))
                mask[y0:y1,x0:x1]=255
                features=cv2.goodFeaturesToTrack(images[v],settings.maximum_features,.01,2,mask=mask,blockSize=3)
                self.anchor[v]=dict(image=images[v],center=center.copy(),radius=radius,features=features)
            audit['new_neural_stereo_anchor']=True
        audit['tracked_stereo_valid']=bool(triangulate_pixels(result,intrinsic,camera_to_world,return_diagnostics=True)[2]['valid'][0,0])
        self.records.append(audit)
        return result,audit


def install(model):
    """Attach the measured geometry branch; all NN and downstream code remain."""
    import sys
    import types
    tracker=DualRGBTracking(2*model.cfg.cube_half_side_m)
    original=model._observe_rgb.__func__
    module=sys.modules[original.__module__]
    decoder=module._keypoint_pixels

    def observe(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        if previous is None:tracker.reset()
        encoder=self.vision.encode
        visibility=[False]
        def observed_encode(rgb):
            encoded=encoder(rgb)
            visibility[0]=bool((self.visibility_head(encoded[0]).sigmoid()[:,:,0]>=self.cfg.geometry_confidence_gate).all())
            return encoded
        # Observation calls are sequential. This scoped decoder is restored
        # before imagined rollout; no future image or pose is available here.
        def measured_decode(heatmap,image_size):
            pixels,confidence=decoder(heatmap,image_size)
            pixels,_=tracker.refine(observation.rgb,pixels,observation.intrinsic,observation.camera_to_world,visibility[0])
            return pixels,confidence
        before=module._keypoint_pixels
        module._keypoint_pixels=measured_decode
        self.vision.encode=observed_encode
        try:return original(self,observation,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        finally:
            module._keypoint_pixels=before
            self.vision.encode=encoder
    model._observe_rgb=types.MethodType(observe,model)
    return tracker
