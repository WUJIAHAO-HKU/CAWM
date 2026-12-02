"""Actual SDK-only camera replacement. Object truth is used only as renderer placement."""
import argparse,fcntl,faulthandler,hashlib,importlib.util,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--source-dataset',type=Path,required=True);a=p.parse_args()
 out=a.root/'output';out.mkdir(exist_ok=False);dataset=out/'dataset';dataset.mkdir();status=dict(schema='qawm-b2-rerender-status-v1',status='running',phase='waiting_shared_lease',owner_pid=os.getpid(),started_epoch=time.time(),actual_actions_executed=0,actual_integrated_steps=0,rendered_frames=0)
 def phase(v,**kw):status.update(phase=v,updated_epoch=time.time(),**kw);atomic(out/'STATUS.json',status)
 phase('waiting_shared_lease');stack=(out/'fatal-stack.log').open('a');faulthandler.enable(file=stack,all_threads=True)
 lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+');app=env=None
 try:
  fcntl.flock(lease,fcntl.LOCK_EX)
  if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('Other GPU job active; no process interrupted')
  phase('SDK_starting')
  from isaaclab.app import AppLauncher
  runtime=Path('/tmp/qawm-B2-rerender')/str(os.getpid());runtime.mkdir(parents=True);shutil.copyfile(a.project/'envs/isaac-glibc235/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/user.config.json',runtime/'user.config.json')
  kit='--allow-root --/log/file='+str(out/'isaac.kit.log')+' --portable-root '+str(runtime)+' --/app/userConfigPath='+str(runtime/'user.config.json')+' --/app/settings/persistent=false --/UJITSO/datastore/localCachePath='+str(runtime/'DerivedDataCache')+' --/UJITSO/datastore/allowHubDataStore=false'
  app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0','kit_args':kit})
  import numpy as np,torch
  from PIL import Image
  from dataclasses import fields
  source=a.root/'source/contact_physics_v1';sys.path.insert(0,str(a.project/'Mini'))
  spec=importlib.util.spec_from_file_location('contact_physics_v1',source/'__init__.py',submodule_search_locations=[str(source)]);module=importlib.util.module_from_spec(spec);sys.modules['contact_physics_v1']=module;spec.loader.exec_module(module)
  from contact_physics_v1.arm_config import ArmSceneConfig
  from contact_physics_v1.arm_environment import ArmBallEnv
  from contact_physics_v1.native_tip_proxy import apply_proxy
  from contact_physics_v1.visual_measurements import rgb_measurements
  v=json.loads((a.root/'scene-config.json').read_text());cfg=ArmSceneConfig(**{f.name:v[f.name] for f in fields(ArmSceneConfig) if f.name in v}).validate()
  sensor=json.loads((a.root/'sensor-contract.json').read_text());parent=json.loads(a.source_dataset.read_text());condition=sha(a.root/'sensor-contract.json')
  if sha(a.source_dataset)!=json.loads((a.root/'input-audit.json').read_text())['source_dataset_manifest_sha256']:raise ValueError('Original source manifest changed')
  phase('creating_identical_scene_new_camera');env=ArmBallEnv(cfg);apply_proxy(env,a.root/'declared-native-proxy.json',a.root/'private/runtime-proxy-audit.json',phase_callback=phase)
  env.reset(seed=202610905,hand_offset_m=np.zeros(3),aperture_m=53.2e-6,object_offset_xy_m=np.zeros(2))
  # No integration is permitted after construction and reset. IsaacLab forward()
  # updates articulation link kinematics and fabric with dt=0; it is not step().
  def forbidden(*args,**kwargs):raise RuntimeError('Dynamics/action called during static pose rerender')
  env.sim.step=forbidden;env.step=forbidden;env._physics_tick=forbidden
  if env.sim.physics_sim_view is None:raise RuntimeError('No kinematic refresh view')
  entries=[];lineage=[];total=0;hand_error_max=0.;object_error_max=0.;views=('fixed_detail','wrist')
  for e in parent['episodes']:
   phase('rerendering',episode_id=e['episode_id'],frame_index=0)
   oldpath=a.source_dataset.parent/e['shard']
   if sha(oldpath)!=e['sha256']:raise ValueError('Original public shard changed')
   old=torch.load(oldpath,map_location='cpu',weights_only=True);obs=old['observations'];T=len(obs['rgb']);private=torch.load(a.root/'private'/(e['episode_id']+'.pt'),map_location='cpu',weights_only=True)
   if private['source_shard_sha256']!=e['sha256'] or private['poses_m_wxyz'].shape!=(T,7):raise ValueError('Private renderer placement mapping changed')
   newobs={k:v.clone() for k,v in obs.items()};newlabels={'keypoints_xy_px':torch.zeros((T,2,2,2),dtype=torch.float32),'keypoints_visible':torch.zeros((T,2,2),dtype=torch.bool)}
   for i in range(T):
    q=env.robot.data.default_joint_pos.clone();qd=torch.zeros_like(q)
    q[0,env.arm_ids]=obs['joint_position_rad'][i].to(device=env.device);q[0,env.finger_ids]=obs['finger_joint_position_m'][i].to(device=env.device)*env.u
    qd[0,env.arm_ids]=obs['joint_velocity_rad_s'][i].to(device=env.device);qd[0,env.finger_ids]=obs['finger_joint_velocity_m_s'][i].to(device=env.device)*env.u
    env.robot.write_joint_state_to_sim(q,qd);env.robot.set_joint_position_target(q);env.robot.set_joint_velocity_target(qd)
    pose=private['poses_m_wxyz'][i];state=torch.zeros((1,13),device=env.device);state[0,:3]=pose[:3].to(env.device)*env.u;state[0,3:7]=pose[3:].to(env.device)
    env.ball.write_root_state_to_sim(state);env.robot.write_data_to_sim();env.ball.write_data_to_sim()
    env.sim.physics_sim_view.update_articulations_kinematic();env.sim.forward();env.robot.update(cfg.dt);env.ball.update(cfg.dt)
    hp=(env.robot.data.body_pos_w[0,env.hand_id]/env.u).detach().cpu();error=float((hp-obs['hand_position_m'][i]).abs().max());hand_error_max=max(hand_error_max,error)
    op=(env.ball.data.root_pos_w[0]/env.u).detach().cpu();object_error_max=max(object_error_max,float((op-pose[:3]).abs().max()))
    if error>2e-7:raise RuntimeError('Public q/FK hand inconsistent with original physical frame: '+str(error))
    if not torch.equal(env.robot.data.joint_pos[0,env.arm_ids].detach().cpu(),obs['joint_position_rad'][i]):raise RuntimeError('Written public joint q changed')
    for _ in range(3):images=env.render()
    pixels,visible,_=rgb_measurements(images);newlabels['keypoints_xy_px'][i]=torch.from_numpy(pixels);newlabels['keypoints_visible'][i]=torch.from_numpy(visible)
    for j,name in enumerate(views):
     rgb=images[name];K=env.cameras[name].data.intrinsic_matrices[0].detach().cpu();c2w=torch.from_numpy(env._last_camera_to_world_cv[name].copy())
     if rgb.shape!=(512,512,3) or rgb.dtype!=np.uint8:raise ValueError('New raw RGB schema violated')
     if not np.allclose(K.numpy(),sensor['wrist' if name=='wrist' else 'fixed_detail']['intrinsic'],atol=1e-4,rtol=0):raise ValueError('Frozen B2 optics changed')
     newobs['rgb'][i,j]=torch.from_numpy(rgb.transpose(2,0,1).copy());newobs['intrinsic'][i,j]=K;newobs['camera_to_world'][i,j]=c2w
     if i==0:
      preview=out/'first-frames';preview.mkdir(exist_ok=True);Image.fromarray(rgb).save(preview/(e['episode_id']+'-'+name+'.png'))
    if env.physics_ticks!=0:raise RuntimeError('Unexpected physics integration')
    total+=1;phase('rerendering',episode_id=e['episode_id'],frame_index=i,rendered_frames=total)
   payload={'observations':newobs,'actions':old['actions'].clone(),'rewards':old['rewards'].clone(),'labels':newlabels}
   for k in obs:
    if k not in ('rgb','intrinsic','camera_to_world') and not torch.equal(payload['observations'][k],obs[k]):raise ValueError('Allowed telemetry changed')
   if not torch.equal(payload['actions'],old['actions']) or not torch.equal(payload['rewards'],old['rewards']):raise ValueError('Old transitions changed')
   dest=dataset/e['shard'];tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest)
   ne=dict(e,sha256=sha(dest),physical_source_shard_sha256=e['sha256'],camera_condition_sha256=condition,rendered_from_same_frame_index=True)
   entries.append(ne);lineage.append(dict(episode_id=e['episode_id'],source_shard_sha256=e['sha256'],rerendered_shard_sha256=ne['sha256'],frames=T,actions=T-1,frame_mapping='identity',all_public_non_camera_tensors_exactly_equal=True,action_reward_tensor_bytes_exactly_equal=True))
   partial=dict(parent,episodes=entries,preassigned_splits=parent['preassigned_splits'],camera_condition_sha256=condition,physical_parent_full_condition_sha256=parent['full_native_condition_sha256'],physical_source_dataset_manifest_sha256=sha(a.source_dataset),prefix_for_label_precomputation_only=len(entries)<4,camera_replaced_from_static_pose_replay=True,simulated_new_actions=0,private_poses_for_rendering_only=True,truth_and_reset_pose_exported=False,source_annotation='B2 raw RGB rerender; new RGB-only annotations; original physical transitions/QA retained')
   prefix=out/('prefix-'+e['episode_id']);prefix.mkdir();os.link(dest,prefix/dest.name);pm=dict(partial,episodes=[ne],prefix_for_label_precomputation_only=True);atomic(prefix/'manifest.json',pm)
   atomic(dataset/'manifest.in-progress.json',partial)
  if total!=101 or sum(e['frame_count']-1 for e in entries)!=97:raise ValueError('Full original frame cohort incomplete')
  partial['prefix_for_label_precomputation_only']=False;atomic(dataset/'manifest.json',partial)
  quality_path=a.source_dataset.parent/'transition-quality-mask.json';quality=json.loads(quality_path.read_text());quality['source_dataset_manifest_sha256']=sha(dataset/'manifest.json');quality['camera_condition_sha256']=condition;quality['physical_parent_quality_manifest_sha256']=sha(quality_path)
  for qe,ne in zip(quality['episodes'],entries):qe['source_shard_sha256']=ne['sha256']
  atomic(dataset/'transition-quality-mask.json',quality)
  atomic(out/'lineage.json',dict(schema='qawm-static-B2-rerender-lineage-v1',camera_condition_sha256=condition,physical_parent_full_condition_sha256=parent['full_native_condition_sha256'],episodes=lineage,frames=total,actions_preserved=97,new_actions=0,integrated_steps=0,max_public_q_FK_hand_error_m=hand_error_max,max_object_placement_readback_error_m=object_error_max,private_render_inputs_exported=False))
  status.update(status='complete');phase('complete',dataset_manifest_sha256=sha(dataset/'manifest.json'))
 except BaseException as error:
  status.update(status='error',error=repr(error),traceback=traceback.format_exc());phase('failed');raise
 finally:
  if env is not None:env.sim._disable_app_control_on_stop_handle=True
  if app is not None:
   try:app.app.close()
   except Exception:pass
  fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
if __name__=='__main__':main()
