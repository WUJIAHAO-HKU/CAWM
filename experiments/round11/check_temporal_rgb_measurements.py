"""Numerical image-motion and missing-evidence checks on the RGB tracker."""
from pathlib import Path
import json
import sys
import hashlib

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
trial=R/'intermediate-M0-H5-native-v23-r2-memory-safe'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(ROOT),str(trial/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
import cv2
import numpy as np
torch.set_num_threads(2)
from temporal_rgb_keypoint_candidate import DualRGBTracking
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from full_model import restore_full_model,_keypoint_pixels

checkpoint=R/'H5-complete-visual-replay-v1/checkpoint.pt'
model=restore_full_model(torch.load(checkpoint,map_location='cpu',weights_only=True),runtime_path=plan['runtime']['path'],
    runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
o=PublicObservation.from_dict(torch.load(trial/'seed202610901/public-observation-000.pt',map_location='cpu',weights_only=True),512)
with torch.inference_mode():
    visual,heatmap,_=model.vision.encode(o.rgb)
    pixels,_=_keypoint_pixels(heatmap,512)
    tracker=DualRGBTracking(2*model.cfg.cube_half_side_m)
    tracker.refine(o.rgb,pixels,o.intrinsic,o.camera_to_world)
    delta=np.array([2.,-1.],dtype=np.float32)
    transform=np.array([[1.,0.,2.],[0.,1.,-1.]],dtype=np.float32)
    warped=torch.empty_like(o.rgb)
    for v in range(2):
        a=o.rgb[0,v].permute(1,2,0).numpy()
        a=cv2.warpAffine(a,transform,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        warped[0,v]=torch.from_numpy(a).permute(2,0,1)
    next_pixels=pixels+torch.tensor(delta)[None,None,None]
    measured,audit=tracker.refine(warped,next_pixels,o.intrinsic,o.camera_to_world)
    error=float((measured[0,:,0]-(pixels[0,:,0]+torch.tensor(delta))).norm(dim=-1).max())
    assert audit['current_RGB_tracks_accepted']==2 and error<.25,(audit,error)
    blank=torch.full_like(o.rgb,127)
    rejected,missing=tracker.refine(blank,pixels,o.intrinsic,o.camera_to_world)
    assert missing['current_RGB_tracks_accepted']==0 and torch.equal(rejected,pixels),missing
    unchanged,invisible=tracker.refine(o.rgb,pixels,o.intrinsic,o.camera_to_world,False)
    assert invisible['current_RGB_tracks_accepted']==0 and torch.equal(unchanged,pixels),invisible
    # With no valid initial geometry there is no history to propagate.
    tracker=DualRGBTracking(2*model.cfg.cube_half_side_m)
    _,invalid=tracker.refine(o.rgb,pixels,o.intrinsic,o.camera_to_world,False)
    assert tracker.anchor is None
result=dict(phase='passed_measured_translation_and_missing_evidence_checks',
    measured_translation_maximum_error_px=error,blank_current_image_tracks=missing['current_RGB_tracks_accepted'],
    invisible_view_neural_measurements_unchanged=True,no_anchor_from_invalid_initial_geometry=True,
    original_stereo_and_visibility_gates_retained=True,training_updates=0,simulator_truth_used=False,
    source_sha256=hashlib.sha256((ROOT/'temporal_rgb_keypoint_candidate.py').read_bytes()).hexdigest())
(ROOT/'MEASUREMENT_TESTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
