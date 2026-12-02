"""Offline RGB posterior of frozen M0. Executed object poses never enter the observation."""
import sys,json,hashlib,traceback,types
from pathlib import Path
import numpy as np
import dataclasses
def portable(v):
 if dataclasses.is_dataclass(v):
  import importlib
  cls=next(c for c in type(v).__mro__ if dataclasses.is_dataclass(c) and getattr(importlib.import_module(c.__module__),c.__name__,None) is c)
  return {'_cls':[cls.__module__,cls.__name__],'fields':{f.name:portable(getattr(v,f.name)) for f in dataclasses.fields(cls) if f.init}}
 return v
D=Path(__file__).resolve().parent;prev=Path('/root/blockdata/qawm-video-v224')
sys.path.insert(0,str(prev))
from capture import SceneServo,commands
from boot import create
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
P=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
C=prev/'native-r1'
def run(b):
 import cv2,torch
 torch.set_num_threads(2)
 e=b.env;cmd,meta=commands()
 rows=[json.loads(l) for l in (C/'trace.jsonl').read_text().splitlines()]
 b.reset(2026112101);origin=np.array([*b.goal_center[:2],e.support_top_z_m])
 reset=b._reset_row(2026112101);expected=origin+np.array(meta['initial_center_um'])*1e-6
 reset['object_offset_xy_m']=(expected[:2]-e.source_position_m[:2]).tolist()
 e.reset(2026112101,**reset);servo=SceneServo(e);servo.drive(origin+cmd[0]*1e-6)
 plan=json.loads((P/'jobs/M0-frozen-current-v213-final_test-H10/plan.json').read_text())
 for k in ['model_source','framework','runtime','package']:sys.path.insert(0,plan[k]['path'])
 from variant_inference_factory_v2 import restore
 chk=Path(plan['checkpoint']['path']);digest=hashlib.sha256(chk.read_bytes()).hexdigest()
 assert digest==plan['checkpoint']['sha256']
 model,inv=restore(torch.load(chk,map_location='cpu',weights_only=True),
   runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],
   variant_helper_path=plan['ablation_helper']['path'],variant_helper_sha256=plan['ablation_helper']['sha256'],
   expected_variant='M0',device='cuda:0',backend='tensor',allow_observer_migration=plan.get('allow_observer_migration') is True)
 model.eval()
 # Use the package's orange-part tracker and visual support-plane geometry.
 from temporal_rgb_keypoint_candidate import install as install_tracker
 tracker=install_tracker(model)
 from pixel_likelihood_goal_plane_candidate import install as install_goal
 install_goal(model)
 from support_consistent_rgb_geometry_v1 import install as install_geom
 install_geom(model)
 from reprojection_acceptance_v1 import install as install_gate
 install_gate(json.loads(Path(plan['geometry_acceptance_contract']['path']).read_text())['max_object_reprojection_px'])
 from oriented_support_observer_v2 import install as install_oriented
 profile=json.loads(Path(plan['geometry_acceptance_contract']['path']).read_text())
 install_oriented(model,maximum_reprojection_px=profile['max_object_reprojection_px'])
 from contact_consistent_rgb_observer_candidate import install as install_contact
 tol=json.loads(Path(plan['measurement_pose_tolerance_contract']['path']).read_text())
 install_contact(model,tracker=tracker,negative_gap_tolerance_m=tol['estimated_pose_negative_gap_tolerance_m'])
 from support_factor import install as install_support
 install_support(model)
 sys.path.insert(0,str(P/'learned-budget-v215'))
 from qat_export import load_qat
 from types import SimpleNamespace
 pack=P/'learned-budget-v215'
 policy=SimpleNamespace(model=model,planner=SimpleNamespace(),_static_residual_cache={})
 exe,qat_receipt=load_qat(policy,pack/'contact178.pt',pack/'QAT_BINDING.json')
 (D/'qat_observer.json').write_text(json.dumps(qat_receipt,indent=2))
 # This diagnostic isolates the visual posterior. On stereo dropouts retain
 # its normal visual history update instead of invoking a physics-prior rollout.
 if '--snapshots' in sys.argv:
  import world_prior_observer
  def visual_posterior(self,base_observe,observation,previous=None,*,initial_velocity_is_known_zero=False):
   result=base_observe(observation,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
   result.world_prior_used=torch.zeros_like(result.velocity_valid)
   result.angular_velocity_valid=result.velocity_valid.clone() & (result.orientation_confidence>0)
   return result
  world_prior_observer.observe_with_world_prior=visual_posterior
 info_name='posterior_only_info.json' if '--snapshots' in sys.argv else 'model_info.json'
 (D/info_name).write_text(json.dumps(dict(checkpoint=str(chk),sha256=digest,inventory=inv,visual_posterior_only='--snapshots' in sys.argv,
  input='Actual corrected-take JPEG RGB and camera poses. FP32 posterior from the QAT master; visual update only, without extra imagination on dropout. Reconstructed robot telemetry and bounded displacement actions.',sample_Hz=10,qat_checkpoint=qat_receipt['checkpoint_sha256']),indent=2))
 belief=None;lastq=None;last_mount=None
 receipt=(D/('posterior_only.jsonl' if '--snapshots' in sys.argv else 'belief.jsonl')).open('w')
 for i,row in enumerate(rows):
  mounts=servo.drive(origin+cmd[i*10+9]*1e-6)
  if i%12!=11:continue
  assert np.max(np.abs((mounts-origin)*1e6-row['mount_um']))<.1
  e.step_count=(i+1)//12;e._last_render_step=e.step_count
  vs=['fixed_detail','wrist'];images={v:cv2.imread(str(C/'frames'/f'{i:04d}_{v}.jpg'))[...,::-1].copy() for v in vs}
  e._last_camera_to_world_cv=dict(zip(vs,map(np.array,row['T'])))
  e.render=lambda:images
  e.commanded_position_m=mounts.mean(0)+servo.translation
  e.commanded_aperture_m=np.linalg.norm(mounts[1]-mounts[0])-servo.spread
  action=np.zeros(5)
  if last_mount is not None:
   action[:3]=(mounts.mean(0)-last_mount.mean(0))/(.1*e.cfg.max_translation_speed_m_s)
   action[4]=(np.linalg.norm(mounts[1]-mounts[0])-np.linalg.norm(last_mount[1]-last_mount[0]))/(.1*e.cfg.max_aperture_speed_m_s)
  e.last_executed_action=np.clip(action,-1,1).astype('f');last_mount=mounts.copy()
  obs=b.adapter.observe(e)
  # The scripted scene writes zero instantaneous joint velocity on each kinematic update.
  obs=type(obs)(**{k:v.to('cuda:0') for k,v in obs.__dict__.items()})
  with torch.inference_mode():
   belief=model.observe(obs,belief,initial_velocity_is_known_zero=belief is None)
  def vec(v):return v.detach().cpu().numpy().tolist()
  out=dict(i=i,t=row['t'],hidden=vec(belief.hidden[0]),events=vec(belief.event_logits[0].sigmoid()),
           contact=vec(belief.physical.contact_probability[0]),position=vec(belief.physical.object_position_m[0]),goal=vec(belief.goal_position_m[0]),
           valid=vec(belief.geometry_valid[0]),velocity_valid=vec(belief.velocity_valid[0]))
  receipt.write(json.dumps(out)+'\n');receipt.flush()
  if (round(row['t']*10) % 5 == 0 or round(row['t']*10) in (167,187,209)):
   (D/'qat-snapshots').mkdir(exist_ok=True)
   target=D/'qat-snapshots'/f"b-{round(row['t']*10):03d}.pt";temp=target.with_suffix('.tmp')
   torch.save(portable(belief),temp);temp.replace(target)
  if (i+1)%240==0:print(i,out['valid'],flush=True)
 receipt.close()
if __name__=='__main__':
 out=D/('qat-work' if '--snapshots' in sys.argv else 'belief-work-portable');out.mkdir(exist_ok=True)
 b=None
 try:
  b=create(types.SimpleNamespace(root=R/'task2-baseline-sticky-v1'),out);run(b)
 except BaseException:
  traceback.print_exc();raise
 finally:
  if b is not None:b.close()
