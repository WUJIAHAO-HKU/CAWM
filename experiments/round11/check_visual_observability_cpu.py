"""Validate camera motion against public robot/camera records, without truth."""
from pathlib import Path
import hashlib,json,sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
trial=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(ROOT),str(trial/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import numpy as np
import torch
torch.set_num_threads(2)
from full_model import restore_full_model
from visual_observability_mppi import future_cameras,project_corners
payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
rows=[];prior=None;reference_point=None
for path in sorted((trial/'seed202610902').glob('public-observation-*.pt')):
    o=torch.load(path,map_location='cpu',weights_only=True)
    q=o['joint_position_rad'].numpy();fj=o['finger_joint_position_m'].numpy();yaw=o['hand_yaw_rad'].numpy()
    rot=torch.as_tensor(np.stack([model.physics.cad.finger_rotations(q[i],fj[i],float(yaw[i,0])) for i in range(len(q))]),dtype=torch.float64)
    state=SimpleNamespace(hand_position_m=o['hand_position_m'].double(),finger_rotation_m=rot)
    if prior is not None:
        old,old_camera=prior
        predicted=future_cameras(old,state,old_camera)
        error=(predicted[:,1,:3,3]-o['camera_to_world'][:,1,:3,3].double()).norm(dim=-1)
        matrix_error=(predicted[:,1,:3,:3]-o['camera_to_world'][:,1,:3,:3].double()).abs().max()
        rows.append(dict(frame=int(path.stem.rsplit('-',1)[-1]),translation_error_m=float(error.max()),rotation_matrix_max_error=float(matrix_error)))
    prior=state,o['camera_to_world'].double()
# Deterministic analytic projection cases are geometry checks, not task data.
camera=torch.eye(4,dtype=torch.float64)[None,None].repeat(1,2,1,1)
K=torch.tensor([[256.,0,256],[0,256.,256],[0,0,1]],dtype=torch.float64)[None,None].repeat(1,2,1,1)
cube=SimpleNamespace(object_position_m=torch.tensor([[0.,0.,1.]],dtype=torch.float64),object_quaternion_wxyz=torch.tensor([[1.,0,0,0]],dtype=torch.float64))
pixel,depth=project_corners(cube,K,camera,.01)
assert bool((depth>0).all() and (pixel>8).all() and (pixel<504).all())
cube.object_position_m[:]=torch.tensor([[2.,0.,1.]],dtype=torch.float64)
pixel,depth=project_corners(cube,K,camera,.01)
assert bool((pixel[...,0]>504).all())
max_position=max(r['translation_error_m'] for r in rows)
max_rotation=max(r['rotation_matrix_max_error'] for r in rows)
passed=max_position<1e-7 and max_rotation<1e-4
out=dict(phase='qualified_public_rigid_camera_motion' if passed else 'camera_prediction_not_qualified',
    compared_adjacent_public_frames=len(rows),maximum_camera_translation_error_m=max_position,
    maximum_camera_rotation_matrix_error=max_rotation,rows=rows,analytic_projection_checks_passed=True,
    simulator_object_state_used=False,optimizer_updates=0,task_success_claimed=False,
    source_sha256=hashlib.sha256((ROOT/'visual_observability_mppi.py').read_bytes()).hexdigest())
(ROOT/'CAMERA_MOTION_PROOF.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
if not passed:raise SystemExit(2)
