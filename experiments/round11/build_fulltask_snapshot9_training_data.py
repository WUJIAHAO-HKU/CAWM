"""Current/past RGB supervision for a fixed nine-episode full-task snapshot.

No simulator pose/contact, teacher action phase, or endpoint diagnostics enter
labels. Original scalar environment rewards remain training feedback only.
"""
from pathlib import Path
import gzip,hashlib,json,os,shutil,sys,time,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,torch,cv2
from scipy import ndimage
from scipy.spatial.transform import Rotation
torch.set_num_threads(1);cv2.setNumThreads(1)
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/'label-source'),'/opt/qawm-contact/source-v4-kernel5',
 '/opt/qawm-contact/round11/integrated-release-v7-margin2','/opt/qawm-contact/round7/online-rgb-support-cadclip-v5']
from rgb_teacher_reference import RGBGeometry,project_corners
from rgb_marker_reference import reference as marker_reference
from robot_geometry import DeclaredNeedleCAD
import rgb_event_reference as events_ref
from cad_needle_physics import CADNeedleCubePhysics
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
def status(**v):save(D/'DATA_PREPARATION_STATUS.json',dict(v,epoch=time.time(),pid=os.getpid()))
def project(point,K,T):
 optical=np.einsum('vji,vj->vi',T[:,:3,:3],np.asarray(point)[None]-T[:,:3,3])
 uv=np.einsum('vij,vj->vi',K,optical)
 return uv[:,:2]/uv[:,2:],optical[:,2]

try:
 snapshot=json.loads((D/'SNAPSHOT9.json').read_text());entries=[];fits=[];event_entries=[];quality=[];summaries=[]
 for name in ['dataset','labels','events']:(D/name).mkdir(exist_ok=True)
 cad=DeclaredNeedleCAD(D/'label-source/declared-robot-colliders.json')
 physics=CADNeedleCubePhysics(NativeCubeModelConfig(),D/'label-source/declared-robot-colliders.json')
 for row in snapshot['episodes']:
  eid=row['episode_id'];status(phase='preparing_full_episode',episode=eid,completed_episodes=len(entries))
  compressed=Path(row['public_shard']);assert sha(compressed)==row['compressed_sha256']
  original=D/'dataset'/('original-'+eid+'.pt')
  if not original.exists():
   with gzip.open(compressed,'rb') as inp,original.open('wb') as out:shutil.copyfileobj(inp,out,1024*1024)
  assert sha(original)==row['raw_sha256']
  raw=torch.load(original,map_location='cpu',weights_only=True);obs=raw['observations'];N=len(obs['rgb']);T=N-1
  assert N==row['original_RGB_frames'] and T==row['actual_actions'] and len(raw['rewards'])==T
  assert all(len(v)==N for v in obs.values())
  fit=dict(com_projection_px=torch.zeros(N,2,2),com_projection_visible=torch.zeros(N,2,dtype=torch.bool),
   object_corners_px=torch.zeros(N,2,8,2),object_corners_visible=torch.zeros(N,2,8,dtype=torch.bool),
   fit_valid=torch.zeros(N,dtype=torch.bool),marker_projection_px=torch.zeros(N,2,2),marker_reference_valid=torch.zeros(N,2,dtype=torch.bool))
  keypoints=torch.zeros(N,2,2,2);visible=torch.zeros(N,2,2,dtype=torch.bool)
  geometry=RGBGeometry(50e-6);reports=[];positions=[];measurements=[];estimates=[];marker_world=None
  for t in range(N):
   current={k:v[t:t+1].numpy() for k,v in obs.items()};K=current['intrinsic'][0].astype(float);C=current['camera_to_world'][0].astype(float)
   images=current['rgb'][0].transpose(0,2,3,1)
   if marker_world is None:
    marker,mvalid,mreport=marker_reference(images,K,C,float(current['support_plane_z_m'][0,0]))
    if mreport.get('valid'):marker_world=np.r_[mreport['centre_xy_m'],float(current['support_plane_z_m'][0,0])+.15e-6]
   else:
    marker,mdepth=project(marker_world,K,C);mvalid=[]
    for view in [0,1]:
     r,g,b=images[view].astype(float).transpose(2,0,1)
     cyan=(g>r*1.25)&(b>r*1.25)&(g>70)&(b>70)&(np.abs(g-b)<100)
     mvalid.append(bool(cyan.sum()>=12 and mdepth[view]>0 and (marker[view]>1).all() and (marker[view]<511).all()))
    mvalid=np.asarray(mvalid)
   fit['marker_projection_px'][t]=torch.tensor(marker,dtype=torch.float32);fit['marker_reference_valid'][t]=torch.tensor(mvalid)
   keypoints[t,:,1]=torch.tensor(marker,dtype=torch.float32);visible[t,:,1]=torch.tensor(mvalid)
   report=dict(frame=t,accepted=False,reason='unresolved_current_RGB',object_corners_visible=np.zeros((2,8),bool).tolist())
   p=None;measured=False
   try:
    p,_,receipt=geometry.observe(current,carry=False,allow_support_plane_fallback=False)
    measured=bool(receipt.get('measured'))
    if measured:
     pixel,depth=project(p,K,C);corner,cdepth=project_corners(p,geometry.rotation,K,C,50e-6)
     cmask=np.zeros((2,8),bool)
     # Label only fitted corners supported by the current RGB silhouette.
     from rgb_teacher_reference import _saturated_gold_component
     for view in [0,1]:
      component=_saturated_gold_component(images[view]);boundary=component['mask']&~ndimage.binary_erosion(component['mask'])
      distance=ndimage.distance_transform_edt(~boundary)
      for j,uv in enumerate(corner[view]):
       xy=np.rint(uv-.5).astype(int)
       if cdepth[view,j]>0 and (xy>=1).all() and (xy<511).all() and distance[xy[1],xy[0]]<=2.5:cmask[view,j]=True
     view_valid=(depth>0)&(pixel>1).all(-1)&(pixel<511).all(-1)
     fit['com_projection_px'][t]=torch.tensor(pixel,dtype=torch.float32);fit['com_projection_visible'][t]=torch.tensor(view_valid)
     fit['object_corners_px'][t]=torch.tensor(corner,dtype=torch.float32);fit['object_corners_visible'][t]=torch.tensor(cmask)
     fit['fit_valid'][t]=bool(view_valid.any());keypoints[t,:,0]=torch.tensor(pixel,dtype=torch.float32);visible[t,:,0]=torch.tensor(view_valid)
     quat=Rotation.from_matrix(geometry.rotation).as_quat();quat=np.roll(quat,1)
     report.update(accepted=True,reason='current_RGB_box_fit_with_past_rotation_initialization',position_m=p.tolist(),
      quaternion_wxyz=quat.tolist(),object_corners_px=corner.tolist(),object_corners_visible=cmask.tolist(),
      metrics=dict(boundary_rms_px=receipt['box_RMS_px']),weak_reference_not_pose_truth=True)
   except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:report['reason']=str(error)
   positions.append(p.copy() if measured and p is not None else None);measurements.append(measured);reports.append(report)
   estimates.append(events_ref.current_estimate({k:v[t] for k,v in obs.items()},report,cad,physics))
  raw['labels']=dict(keypoints_xy_px=keypoints,keypoints_visible=visible)
  shard=D/'dataset'/('episode-'+eid+'.pt');torch.save(raw,shard);digest=sha(shard)
  entry=dict(episode_id=eid,split='train',reset_group='fulltask600-'+eid,shard=shard.name,sha256=digest,
   frame_count=N,raw_action_count=T,source_original_raw_sha256=row['raw_sha256'],source_compressed_sha256=row['compressed_sha256'])
  entries.append(entry)
  labels=D/'labels'/('episode-'+eid+'-labels.pt');torch.save(fit,labels)
  save(D/'labels'/('episode-'+eid+'-RGB-fit-report.json'),reports)
  fits.append(dict(episode_id=eid,split='train',shard=labels.name,sha256=sha(labels),source_shard_sha256=digest,frames=N,accepted=int(fit['fit_valid'].sum())))
  finite=all(bool(torch.isfinite(v).all()) for v in obs.values()) and bool(torch.isfinite(raw['actions']).all()) and bool(torch.isfinite(raw['rewards']).all())
  allowed=[finite]*T;quality.append(dict(episode_id=eid,source_shard_sha256=digest,transition_allowed=allowed))
  target=torch.zeros(T,3,3);mask=torch.zeros(T,3,3,dtype=torch.bool);confidence=torch.zeros_like(target)
  attachment_target=torch.zeros_like(target);attachment_mask=torch.zeros_like(target)
  for i,(previous,current) in enumerate(zip(estimates,estimates[1:])):
   if current is not None:
    for edge in range(3):
     if not current['valid'][edge]:continue
     gap=current['gap'][edge];far=gap>current['margin']
     if far:
      for event in (0,1):mask[i,edge,event]=True;confidence[i,edge,event]=float(np.clip((gap-current['margin'])/(gap+current['margin']),.05,1.))
     if previous is None or not previous['valid'][edge] or not far:continue
     if previous['gap'][edge]>previous['margin']:mask[i,edge,2]=True;confidence[i,edge,2]=.5
     else:
      outward=float((current['relative_center'][edge]-previous['relative_center'][edge])@current['normal'][edge]);noise=3*(current['sigma']+previous['sigma'])
      if outward>noise:target[i,edge,2]=1;mask[i,edge,2]=True;confidence[i,edge,2]=float(np.clip((outward-noise)/(outward+noise),.05,1.))
   # A causal visual co-motion bag does not assign either finger a contact truth label.
   end=i+1;start=end-3
   if start>=0 and all(measurements[start:end+1]):
    points=np.asarray(positions[start:end+1]);robot=obs['commanded_position_m'][start:end+1].numpy()
    dp=points[-1]-points[0];dr=robot[-1]-robot[0];relative=points-robot
    lifted=points[-1,2]-float(obs['support_plane_z_m'][end,0])-25e-6>10e-6
    if lifted and np.linalg.norm(dp)>8e-6 and np.linalg.norm(dr)>8e-6 and np.linalg.norm(dp-dr)<6e-6 and np.linalg.norm(relative-relative[0],axis=-1).max()<6e-6:
     attachment_target[i,0,0]=1;attachment_mask[i,0,0]=1
  ep=D/'events'/('episode-'+eid+'-events.pt')
  torch.save(dict(event_target=target,event_mask=mask,event_confidence=confidence,attachment_target=attachment_target,attachment_mask=attachment_mask),ep)
  event_entries.append(dict(episode_id=eid,split='train',shard=ep.name,sha256=sha(ep),source_shard_sha256=digest))
  summaries.append(dict(episode=eid,actions=T,frames=N,RGB_fit_valid=int(fit['fit_valid'].sum()),visible_corners=int(fit['object_corners_visible'].sum()),
   resolved_events=int(mask.sum()),visible_separation_positives=int((target.bool()&mask).sum()),RGB_attachment_positive_windows=int(attachment_mask.sum())))
  status(phase='prepared_full_episode',episodes=summaries)
 dm=D/'dataset/manifest.json';save(dm,dict(schema='qawm-native-rgb-episodes-v1',information_condition='public_rgb_robot_calibrated_geometry',truth_and_reset_pose_exported=False,
  full_native_condition_sha256=snapshot['full_native_condition_sha256'],episodes=entries))
 lm=D/'labels/manifest.json';save(lm,dict(schema='qawm-full-task-fast-RGB-weak-supervision-v1',source_dataset_manifest_sha256=sha(dm),
  ground_truth_used=False,future_frames_used=False,past_frames_used_for_rotation_initialization=True,past_RGB_static_marker_reference=True,
  position_semantics='rgb_fitted_physical_center',full_native_condition_sha256=snapshot['full_native_condition_sha256'],
  fitter_sha256=sha(D/'label-source/rgb_teacher_reference.py'),orientation_qualified=False,episodes=fits))
 qm=D/'dataset/transition-quality-mask.json';save(qm,dict(source_dataset_manifest_sha256=sha(dm),input_to_model=False,
  rule='Finite public observations/actions/rewards with exactT+1 alignment; source geometry diagnostics are advisory, not fabricated QA passes',episodes=quality))
 em=D/'events/manifest.json';save(em,dict(schema='qawm-RGB-observable-events-v1',source_dataset_manifest_sha256=sha(dm),source_fit_manifest_sha256=sha(lm),
  ground_truth_used=False,future_frames_used=False,input_to_model=False,edge_order=['LO','RO','OS'],event_order=['contact','slip','visible_separation'],
  contact_near_interface_unknown=True,attachment_semantics='Causal RGB-estimated free-space co-motion with robot; any-finger bag, no edge assignment or adhesion truth',episodes=event_entries))
 ready=dict(phase='dataset_ready',episodes=summaries,training_episode_count=len(entries),observations=sum(r['frames'] for r in summaries),
  actions=sum(r['actions'] for r in summaries),manifests={name:dict(path=str(p),sha256=sha(p)) for name,p in [('dataset',dm),('labels',lm),('quality',qm),('events',em)]},epoch=time.time())
 save(D/'DATA_READY.json',ready);status(**ready)
except BaseException as error:status(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
