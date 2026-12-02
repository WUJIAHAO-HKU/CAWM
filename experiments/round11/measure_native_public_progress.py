"""Measure the actually completed public RGB/robot prefix, CPU only.

No simulator object/contact truth, future frames, optimizer or controller is
used. Distances are visual estimates used to assess development progress.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
trial=ROOT.parent/'intermediate-M0-H5-complete-native-v24-temporal-RGB'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(trial/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(2)
from full_model import restore_full_model,_keypoint_pixels
from pixel_geometry import triangulate_pixels
from temporal_rgb_keypoint_candidate import DualRGBTracking
from pixel_likelihood_goal_plane_candidate import install as pixel_goal
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
model=restore_full_model(torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True),
    runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
pixel_goal(model)
import goal_plane
tracker=DualRGBTracking(2*model.cfg.cube_half_side_m)
prefix=trial/'seed202610902'
status=json.loads((prefix/'status.json').read_text());completed=status['executed_controls']
calls=[json.loads(line) for line in (prefix/'public-policy-calls.jsonl').read_text().splitlines()][:completed]
rows=[]
for index in range(completed+1):
    path=prefix/('public-observation-%03d.pt'%index)
    o=PublicObservation.from_dict(torch.load(path,map_location='cpu',weights_only=True),512)
    with torch.inference_mode():
        visual,heatmap,_=model.vision.encode(o.rgb)
        pixels,_=_keypoint_pixels(heatmap,512)
        visibility=model.visibility_head(visual).sigmoid()
        pixels,audit=tracker.refine(o.rgb,pixels,o.intrinsic,o.camera_to_world,bool((visibility[:,:,0]>=.5).all()))
        xyz,_,diag=triangulate_pixels(pixels,o.intrinsic,o.camera_to_world,return_diagnostics=True)
        marker,valid,_,_=goal_plane.goal_plane_measurement(pixels[:,:,1],visibility[:,:,1],o.intrinsic,o.camera_to_world,o.support_plane_z_m)
        tips=o.finger_tip_m[0]
        obj=xyz[0,0]
        center=tips.mean(0)
        gap=center-obj
        record=dict(index=index,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            object_visual_stereo_valid=bool(diag['valid'][0,0] and (visibility[:,:,0]>=.5).all()),
            object_position_visual_m=obj.tolist(),declared_robot_finger_tip_m=tips.tolist(),
            finger_center_minus_visual_object_um=(gap*1e6).tolist(),
            finger_center_to_visual_object_um=float(gap.norm()*1e6),
            declared_tip_separation_um=float((tips[1]-tips[0]).norm()*1e6),
            camera_current_RGB_tracks=audit['current_RGB_tracks_accepted'])
        if bool(valid[0,0]):
            goal=marker[0]+obj.new_tensor([0,0,model.cfg.cube_half_side_m-goal_plane.MARKER_LAYER_OFFSET_M])
            record['object_to_visual_goal_xy_um']=float((obj[:2]-goal[:2]).norm()*1e6)
        if index<completed:
            call=calls[index]
            record['actual_executed_action']=call['action']
            iteration=call['record']['planner']['iterations'][-1]
            record['predicted_candidate_score_range']=[min(iteration['scores']),max(iteration['scores'])]
            record['feasible_candidate_count']=iteration['feasible_count']
        rows.append(record)
result=dict(phase='completed_public_prefix_measured',completed_controls=completed,rows=rows,
    checkpoint=plan['checkpoint'],native_plan_sha256=hashlib.sha256((trial/'plan.json').read_bytes()).hexdigest(),
    model_used_only_for_offline_current_RGB_measurement=True,training_updates=0,simulator_truth_loaded=False,
    scope='Development visual progress estimates, not successful grasp/place or formal SR')
(ROOT/'RESULT.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
