"""Synthetic public-measurement checks; not label-quality evaluation."""
import json
from pathlib import Path
import torch
from visual_comotion_v2 import label

n=8
K=torch.tensor([[300.,0,148.5],[0,300.,148.5],[0,0,1.]]).repeat(n,2,1,1)
T=torch.eye(4).repeat(n,2,1,1);T[:,1,0,3]=20e-6
point=torch.zeros(n,3);point[:,2]=100e-6
motion=torch.arange(n)*2e-6
rows=[]
for mode in ('rigid_comotion','static_object','different_motion','insufficient_visible','parallel_cameras'):
    p=point.clone();hand=point.clone();hand[:,2]+=50e-6;hand[:,0]=motion
    if mode in ('rigid_comotion','insufficient_visible','parallel_cameras'):p[:,0]=motion
    if mode=='different_motion':p[:,0]=-motion
    tips=hand[:,None].repeat(1,2,1);tips[:,0,1]-=30e-6;tips[:,1,1]+=30e-6
    camera=T.clone()
    if mode=='parallel_cameras':camera[:,1]=camera[:,0]
    raw=dict(observations=dict(intrinsic=K,camera_to_world=camera,finger_tip_m=tips,hand_yaw_rad=torch.zeros(n,1)))
    reports=[dict(accepted=(i<3 if mode=='insufficient_visible' else True),position_m=p[i].tolist(),metrics=dict(boundary_rms_px=.3)) for i in range(n)]
    result,details=label(raw,reports);positive=int(result['attachment_mask'].sum())
    assert (positive>0) if mode=='rigid_comotion' else positive==0
    rows.append(dict(case=mode,positive_windows=positive))
path=Path('/opt/qawm-contact/round11/visual-comotion-v2-synthetic-check.json')
path.write_text(json.dumps(dict(scope='Synthetic unit checks only; no independent label calibration or task success claim',cases=rows),indent=2))
print(json.dumps(rows))
