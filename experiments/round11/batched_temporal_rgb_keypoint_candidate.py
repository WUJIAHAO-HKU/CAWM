"""Independent dual-RGB trackers per row of a causal observation batch.

The original B1 feature/LK/affine/NCC/stereo rules are reused unchanged.
Tracking state is reset at each new history and never crosses candidate
rollouts, selected windows, models or neighboring batch rows.
"""
import hashlib,sys,types
from pathlib import Path
import torch
from temporal_rgb_keypoint_candidate import DualRGBTracking

class BatchedTracking:
    def __init__(self,side_m):
        self.side_m=side_m;self.trackers=[];self.records=[]
        self.source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def reset(self,batch):
        self.trackers=[DualRGBTracking(self.side_m) for _ in range(batch)];self.records=[]
    def invalidate_rows(self,mask):
        indices=mask.detach().reshape(-1).nonzero(as_tuple=False).flatten().cpu().tolist()
        if mask.numel()!=len(self.trackers):raise RuntimeError('Tracker rejection mask and batch differ')
        for i in indices:self.trackers[i].anchor=None
    @property
    def anchor(self):
        if len(self.trackers)!=1:raise RuntimeError('Use row-specific tracking state for batched observations')
        return self.trackers[0].anchor
    @anchor.setter
    def anchor(self,value):
        if value is not None:raise ValueError('Only explicit invalidation is supported')
        if len(self.trackers)!=1:raise RuntimeError('Batched rejection requires invalidate_rows')
        self.trackers[0].anchor=None
    def refine(self,observation,pixels,visible):
        B=len(pixels)
        if len(self.trackers)!=B:raise RuntimeError('New batch shape needs a new causal history')
        outputs=[];audits=[]
        for row,tracker in enumerate(self.trackers):
            value,audit=tracker.refine(observation.rgb[row:row+1],pixels[row:row+1],
                observation.intrinsic[row:row+1],observation.camera_to_world[row:row+1],
                bool(visible[row]))
            outputs.append(value);audits.append(audit)
        self.records.append(audits[0] if B==1 else dict(batch=B,independent_rows=True,rows=audits))
        return torch.cat(outputs,0)

def install(model):
    if getattr(model,'_batched_temporal_RGB_installed',False):raise RuntimeError('Use a fresh observer')
    tracker=BatchedTracking(2*model.cfg.cube_half_side_m)
    original=model._observe_rgb;module=sys.modules['full_model'];decoder=module._keypoint_pixels
    def observe(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        B=len(observation.rgb)
        if previous is None:tracker.reset(B)
        elif len(tracker.trackers)!=B:raise RuntimeError('Tracker rows differ from the live belief')
        encoder=self.vision.encode;visibility=[None]
        def observed_encode(rgb):
            result=encoder(rgb)
            visibility[0]=(self.visibility_head(result[0]).sigmoid()[:,:,0]>=self.cfg.geometry_confidence_gate).all(1)
            return result
        def measured_decode(heatmap,image_size):
            pixels,confidence=decoder(heatmap,image_size)
            if visibility[0] is None:raise RuntimeError('Current neural RGB features must precede tracking')
            return tracker.refine(observation,pixels,visibility[0]),confidence
        before=module._keypoint_pixels;module._keypoint_pixels=measured_decode;self.vision.encode=observed_encode
        try:return original(observation,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        finally:module._keypoint_pixels=before;self.vision.encode=encoder
    model._observe_rgb=types.MethodType(observe,model);model._batched_temporal_RGB_installed=True
    return tracker
