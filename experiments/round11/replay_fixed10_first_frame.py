"""Audit actual failed public RGB frames without simulator truth or SDK startup."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
CODE=r'''from pathlib import Path
import dataclasses,json,sys,torch,time,traceback
torch.set_num_threads(1)
D=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1')
sys.path.insert(0,str(D/'package'))
from diagnostic_policy import DiagnosticPolicy
def value(v):
 if torch.is_tensor(v):return v.detach().cpu().tolist()
 if isinstance(v,dict):return {k:value(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [value(x) for x in v]
 return v
job=D/'jobs'/JOB
plan=json.loads((job/'plan.json').read_text());plan['inference_backend']='tensor'
policy=DiagnosticPolicy(plan,device='cpu');rows=[]
for seed in [2026112101,2026112102]:
 p=job/('seed'+str(seed))/'public-observation-000.pt'
 if not p.exists():continue
 raw=torch.load(p,map_location='cpu',weights_only=True);o=policy.PublicObservation.from_dict(raw,policy.model.cfg.image_size)
 policy.reset(seed)
 with torch.no_grad():
  b=policy.model.observe(o,None,initial_velocity_is_known_zero=True)
  visual,heatmap,spatial=policy.model.vision.encode(o.rgb)
  import full_model
  pixel,_=full_model._keypoint_pixels(heatmap,512)
  point,ray,diag=full_model._triangulate(pixel,o.intrinsic,o.camera_to_world,return_diagnostics=True)
  visibility=policy.model.visibility_head(visual).sigmoid()
 row=dict(seed=seed,geometry_valid=b.geometry_valid,object_confidence=b.object_confidence,goal_confidence=b.goal_confidence,
  fresh_geometry_valid=b.fresh_geometry_valid,velocity_valid=b.velocity_valid,visibility_by_view=visibility,
  raw_neural_keypoint_px=pixel,raw_triangulation=diag,raw_triangulated_positions=point,
  estimated_object_m=b.physical.object_position_m,estimated_goal_m=b.goal_position_m,
  public_commanded_height_above_support_um=(o.commanded_position_m[:,2:3]-o.support_plane_z_m)*1e6,
  support_RGB=policy._support_RGB_geometry['records'][-1:],contact_RGB=policy._contact_RGB_observer['records'][-1:],
  temporal_RGB=policy._temporal_RGB_tracker.records[-1:],goal_audit=getattr(policy.model,'last_goal_observation_audit',None))
 rows.append(value(row))
result=dict(job=JOB,scope='Actual checkpoint/public failed-frame CPU replay; no truth, flags, weights or final resets modified',rows=rows,epoch=time.time())
(job/'FIRST_FRAME_RGB_AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''
if __name__=='__main__':
 job='M0-H1-U10'
 c=connection('219.223.181.7',25118)
 try:
  code=CODE.replace('JOB',repr(job))
  output=execute(c,"env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=55)
  v=json.loads(output.strip().splitlines()[-1]);(H/'FIXED10_M0_FIRST_FRAME_RGB_AUDIT.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 finally:c.close()
