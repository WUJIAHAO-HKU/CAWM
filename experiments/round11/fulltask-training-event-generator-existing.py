"""Conservative RGB/CAD observable-event targets; never simulator-contact labels.

Subpixel contact is unknown. Automatic contact/slip positives are intentionally
not fabricated from a fitted pose's proximity. Positive visible separation is
an image-supported opening of a resolved gap, not physical detachment truth.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
from dataclasses import fields
import numpy as np,torch
from scipy.spatial.transform import Rotation
from cad_needle_physics import CADNeedleCubePhysics,NeedlePhysicalState
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig

EDGE_NAMES=('LO','RO','OS');EVENT_NAMES=('contact','slip','visible_separation')
FIT_SHA='cc8132d8cbffbdc41d12b3f5208b53a117e0309c6a13a9d3f9a2568df468bdcc'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def current_estimate(observation,report,cad,physics):
    if not report.get('accepted',False):return None
    p=np.asarray(report['position_m'],float);q=np.asarray(report['quaternion_wxyz'],float)
    corners=np.asarray(report['object_corners_visible'],bool)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or not corners.any(1).all():return None
    camera=observation['camera_to_world'].double().numpy();K=observation['intrinsic'].double().numpy()
    optical=np.einsum('vji,vj->vi',camera[:,:3,:3],p[None]-camera[:,:3,3])
    if np.any(optical[:,2]<=0):return None
    ray=p[None]-camera[:,:3,3];ray=ray/np.linalg.norm(ray,axis=1,keepdims=True)
    parallax=max(np.linalg.norm(np.cross(ray[0],ray[1])),.05)
    sigma_px=max(1.,float(report['metrics']['boundary_rms_px']))
    sigma_position=max(1e-9,float(np.max(optical[:,2]/np.minimum(K[:,0,0],K[:,1,1])))*sigma_px/parallax)
    # Conservative declared8-degree ambiguity envelope, not true3D covariance.
    orientation_margin=2*physics.cfg.cube_half_side_m*math.sqrt(3)*math.sin(math.radians(8)/2)
    margin=3*sigma_position+orientation_margin
    rotation=cad.finger_rotations(observation['joint_position_rad'].double().numpy(),
        observation['finger_joint_position_m'].double().numpy(),float(observation['hand_yaw_rad'].item()))
    t=lambda value:torch.as_tensor(np.asarray(value),dtype=torch.float64)
    values={f.name:None for f in fields(NeedlePhysicalState)}
    values.update(object_position_m=t(p[None]),object_quaternion_wxyz=t(q[None]),
        finger_tip_m=observation['finger_tip_m'].double()[None],finger_rotation_m=t(rotation[None]))
    state=NeedlePhysicalState(**values);g,n,_=physics._finger_contact(state)
    R=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    signs=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],[1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
    vertices=p+signs*physics.cfg.cube_half_side_m@R.T
    support_xy=observation['support_center_xy_m'].double().numpy();half=float(observation['support_half_width_m'].item())
    inside=np.all(np.abs(vertices[:,:2]-support_xy[None])+margin<half)
    outside=np.all(np.any(np.abs(vertices[:,:2]-support_xy[None])-margin>half,axis=1))
    floor=float(observation['support_plane_z_m'].item()) if inside else float(observation['tabletop_plane_z_m'].item())
    os_valid=bool(inside or outside);gap=np.r_[g[0].numpy(),vertices[:,2].min()-floor]
    normal=np.r_[n[0].numpy(),[[0.,0.,1.]]]
    refs=np.r_[observation['finger_tip_m'].double().numpy(),[[support_xy[0],support_xy[1],floor]]]
    return dict(gap=gap,normal=normal,relative_center=p[None]-refs,
        sigma=sigma_position,margin=margin,valid=np.array([True,True,os_valid]))

def generate(dataset_manifest,fit_manifest,quality_mask,output,cad_path):
    dataset_manifest=Path(dataset_manifest);fit_manifest=Path(fit_manifest);quality_mask=Path(quality_mask);output=Path(output)
    data=json.loads(dataset_manifest.read_text());fits=json.loads(fit_manifest.read_text());quality=json.loads(quality_mask.read_text())
    source_sha=sha(dataset_manifest)
    if fits['source_dataset_manifest_sha256']!=source_sha or quality['source_dataset_manifest_sha256']!=source_sha or fits['fitter_sha256']!=FIT_SHA:raise ValueError('Wrong public/fit/Boolean-mask lineage')
    from robot_geometry import DeclaredNeedleCAD
    cad=DeclaredNeedleCAD(cad_path);physics=CADNeedleCubePhysics(NativeCubeModelConfig(),cad_path)
    fit_entries={x['episode_id']:x for x in fits['episodes']};masks={x['episode_id']:x for x in quality['episodes']}
    output.mkdir(parents=True,exist_ok=False);entries=[];overall=torch.zeros(3,3,3,dtype=torch.int64)
    for e in data['episodes']:
        p=dataset_manifest.parent/e['shard'];f=fit_entries[e['episode_id']]
        if sha(p)!=e['sha256'] or f['source_shard_sha256']!=e['sha256']:raise ValueError('Public shard checksum mismatch')
        report_path=fit_manifest.parent/f['report']
        if sha(report_path)!=f['report_sha256']:raise ValueError('Fit report changed')
        reports=json.loads(report_path.read_text());raw=torch.load(p,map_location='cpu',weights_only=True);obs=raw['observations'];T=len(obs['rgb'])
        if len(reports)!=T or len(raw['actions'])!=T-1:raise ValueError('Actual frame/transition alignment differs')
        allowed=masks[e['episode_id']]['transition_allowed']
        if len(allowed)!=T-1:raise ValueError('QA length mismatch')
        estimates=[current_estimate({k:v[i] for k,v in obs.items()},reports[i],cad,physics) for i in range(T)]
        target=torch.zeros(T-1,3,3);mask=torch.zeros(T-1,3,3,dtype=torch.bool);confidence=torch.zeros_like(target)
        for i,(previous,current) in enumerate(zip(estimates,estimates[1:])):
            if not allowed[i] or current is None:continue
            for edge in range(3):
                if not current['valid'][edge]:continue
                gap=current['gap'][edge];far=gap>current['margin']
                if far:
                    # Resolved noncontact implies no contact-slip on that edge.
                    for event in (0,1):mask[i,edge,event]=True;confidence[i,edge,event]=float(np.clip((gap-current['margin'])/(gap+current['margin']),.05,1.))
                if previous is None or not previous['valid'][edge] or not far:continue
                previous_far=previous['gap'][edge]>previous['margin']
                if previous_far:
                    mask[i,edge,2]=True;confidence[i,edge,2]=.5
                else:
                    delta=current['relative_center'][edge]-previous['relative_center'][edge]
                    outward=float(delta@current['normal'][edge]);noise=3*(current['sigma']+previous['sigma'])
                    if outward>noise:
                        target[i,edge,2]=1;mask[i,edge,2]=True;confidence[i,edge,2]=float(np.clip((outward-noise)/(outward+noise),.05,1.))
        counts=torch.stack(((mask&(target>.5)).sum(0),(mask&(target<=.5)).sum(0),(~mask).sum(0)),-1);overall+=counts
        name='episode-'+e['episode_id']+'-events.pt';torch.save(dict(event_target=target,event_mask=mask,event_confidence=confidence),output/name)
        entries.append(dict(episode_id=e['episode_id'],split=e['split'],shard=name,sha256=sha(output/name),source_shard_sha256=e['sha256'],observations=T,transitions=T-1,
            counts_positive_negative_unknown=counts.tolist(),weighted_support=(confidence*mask).sum(0).tolist()))
    manifest=dict(schema='qawm-RGB-observable-events-v1',source_dataset_manifest_sha256=source_sha,source_fit_manifest_sha256=sha(fit_manifest),quality_mask_sha256=sha(quality_mask),
        declared_robot_CAD_sha256=sha(cad_path),source_generator_sha256=sha(Path(__file__)),edge_order=EDGE_NAMES,event_order=EVENT_NAMES,episodes=entries,
        ground_truth_used=False,future_frames_used=False,input_to_model=False,
        temporal_semantics='event[t]targetfromobs[t]->obs[t+1],causalatlabeltimet+1;nevertargetinputtoimaginationt',
        contact_or_slip_positives_fabricated=False,contact_slip_positive_support='Noautomaticpositivesfromsubpixelproximity; near-interfacecontact/slipunknown',
        visible_separation_semantics='Image-supportednear/unresolvedtoresolvedgapwithoutwardrelativemotion,nottruephysicaldetachment',
        uncertainty_margin='Conservativedeclared8-degreeorientationambiguity+3pixel-derivedpositionmargin;notcalibratedtrue3Duncertainty',
        counts_positive_negative_unknown=overall.tolist(),two_class_supervision_ready=((overall[:,:,0]>0)&(overall[:,:,1]>0)).tolist())
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset-manifest',type=Path,required=True);p.add_argument('--fit-manifest',type=Path,required=True);p.add_argument('--quality-mask',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cad',type=Path,default=Path('/opt/qawm-contact/round5/online-rgb-support-v4/declared-robot-colliders.json'));a=p.parse_args()
    result=generate(a.dataset_manifest,a.fit_manifest,a.quality_mask,a.output,a.cad);print(json.dumps({k:result[k] for k in ('counts_positive_negative_unknown','two_class_supervision_ready')},indent=2))
