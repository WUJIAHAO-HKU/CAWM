"""Read-only current-image measurement replay; no physics/action/training."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
trial=R/'intermediate-M0-H5-native-v23-r2-memory-safe'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(ROOT),str(trial/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(2)
from full_model import restore_full_model,_keypoint_pixels
from pixel_geometry import triangulate_pixels
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from temporal_rgb_keypoint_candidate import DualRGBTracking

checkpoint=R/'H5-complete-visual-replay-v1/checkpoint.pt'
payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert payload['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
tracker=DualRGBTracking(2*model.cfg.cube_half_side_m)
rows=[]
for path in sorted((trial/'seed202610901').glob('public-observation-*.pt')):
    raw=torch.load(path,map_location='cpu',weights_only=True)
    o=PublicObservation.from_dict(raw,512)
    with torch.inference_mode():
        visual,heatmap,_=model.vision.encode(o.rgb)
        pixel,_=_keypoint_pixels(heatmap,512)
        visible=model.visibility_head(visual).sigmoid()
        output,audit=tracker.refine(o.rgb,pixel,o.intrinsic,o.camera_to_world,bool((visible[:,:,0]>=.5).all()))
        point,_,diag=triangulate_pixels(output,o.intrinsic,o.camera_to_world,return_diagnostics=True)
        row=dict(frame=int(path.stem.rsplit('-',1)[-1]),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            tracking=audit,refined_pixels=output.tolist(),original_pixels=pixel.tolist(),
            object_fresh_valid=bool(diag['valid'][0,0] and (visible[:,:,0]>=.5).all()),
            reprojection_px=diag['per_view_reprojection_px'][:,:,0].tolist(),
            estimated_object_position_m=point[:,0].tolist())
        rows.append(row)
        result=dict(phase='replaying_measured_current_RGB',rows=rows,optimizer_updates=0,
            current_RGB_only=True,simulator_pose_or_contact_used=False,original_geometry_gates_retained=True,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256((ROOT/'temporal_rgb_keypoint_candidate.py').read_bytes()).hexdigest(),
            formal_admitted=False,full_architecture_parameters=sum(p.numel() for p in model.parameters()))
        (ROOT/'RESULT.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(frame=row['frame'],accepted=row['object_fresh_valid'],tracking=audit)),flush=True)
result.update(phase='complete',frames=len(rows),fresh_valid_frames=sum(r['object_fresh_valid'] for r in rows),
    active_current_RGB_tracks=sum(r['tracking']['both_current_RGB_tracks_accepted'] for r in rows))
(ROOT/'RESULT.json').write_text(json.dumps(result,indent=2))
